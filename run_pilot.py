"""
Stage 0 pilot runner.

    # transcribe a 50-call sample from one day, and score with the default config:
    python run_pilot.py --date 2026-06-06 --n 50 --score --emit-goldset

Outputs (under OUT_DIR):
    transcripts/<call_uuid>.txt      diarized transcript
    transcripts/<call_uuid>.json     transcript + call metadata
    ratings/<call_uuid>.json         model rating (if --score)
    goldset_template.json            fill the "gold" blocks by hand -> feed to run_eval.py

Transcription is idempotent: existing transcripts are reused on re-run.
"""
import argparse
import json
import logging
import os

import config
import ingest
import audio as audio_mod
import asr
import scorer
import correct

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("pilot")

META_COLS = ["call_uuid", "start_time", "call_status", "agent_name", "agent_number",
             "customer", "campaign_id", "total_call_duration", "talk_time",
             "call_direction", "call_recording"]


def _empty_gold(rubric: dict) -> dict:
    return {
        "stages": {s["id"]: {"present": None} for s in rubric["stages"]},
        "questions": {q["id"]: None for q in rubric["mandatory_questions"]},
        "compliance_pass": None,
        "scores": {**{d["id"]: None for d in rubric["score_dimensions"]}, "overall": None},
        "lead_class": None,
        "meeting_booked": None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", help="YYYY-MM-DD (one day)")
    ap.add_argument("--start", help="YYYY-MM-DD HH:MM:SS")
    ap.add_argument("--end", help="YYYY-MM-DD HH:MM:SS")
    ap.add_argument("--n", type=int, default=50, help="sample size")
    ap.add_argument("--score", action="store_true", help="also run the default scorer")
    ap.add_argument("--emit-goldset", action="store_true", help="write goldset_template.json")
    ap.add_argument("--prompt", default="prompts/scoring_v1.txt")
    args = ap.parse_args()

    if args.date:
        start, end = f"{args.date} 00:00:00", f"{args.date} 23:59:59"
    elif args.start and args.end:
        start, end = args.start, args.end
    else:
        ap.error("provide --date or both --start and --end")

    os.makedirs(config.TRANSCRIPT_DIR, exist_ok=True)
    os.makedirs(config.RATING_DIR, exist_ok=True)

    df = ingest.fetch_all_calllogs(start, end)
    sample = ingest.select_sample(df, n=args.n)
    if sample.empty:
        log.warning("no eligible calls in window; nothing to do.")
        return
    log.info("Pilot sample: %d calls", len(sample))

    asr.load_models()
    rubric = scorer.load_rubric()
    prompt_tmpl = open(args.prompt, encoding="utf-8").read() if args.score else None
    gold_items = []

    for i, row in sample.iterrows():
        uuid = str(row["call_uuid"])
        t_txt = os.path.join(config.TRANSCRIPT_DIR, f"{uuid}.txt")

        if os.path.exists(t_txt):
            transcript = open(t_txt, encoding="utf-8").read()
            log.info("[%d/%d] %s (cached transcript)", i + 1, len(sample), uuid)
        else:
            try:
                wav, dur = audio_mod.fetch_waveform(str(row["call_recording"]))
                segments, transcript = asr.transcribe_and_diarize(wav)
                # --- content gate: skip dead calls (metadata talk_time is unreliable) ---
                real_segs = [s for s in segments if s.get("text", "").strip()
                            and s["text"].strip().lower() != "[inaudible]"]
                word_count = sum(len(s["text"].split()) for s in real_segs)
                if len(real_segs) < config.MIN_SEGMENTS or word_count < config.MIN_WORDS:
                    log.info("       SKIP dead call %s (%d segs, %d words)", uuid, len(real_segs), word_count)
                    continue
            except Exception as e:
                log.error("transcription failed for %s: %s", uuid, e)
                continue
            open(t_txt, "w", encoding="utf-8").write(transcript)
            meta = {c: (row[c] if c in row else None) for c in META_COLS}
            json.dump({"metadata": {k: _safe(v) for k, v in meta.items()},
                       "segments": segments, "transcript": transcript},
                      open(os.path.join(config.TRANSCRIPT_DIR, f"{uuid}.json"), "w",
                           encoding="utf-8"), ensure_ascii=False, indent=2)
            log.info("[%d/%d] %s (%.0fs, %d segs)", i + 1, len(sample), uuid, dur, len(segments))
        
        # --- optional LLM cleanup before scoring / gold set ---
        corrected = None
        if config.CORRECT_TRANSCRIPT:
            c_txt = os.path.join(config.TRANSCRIPT_DIR, f"{uuid}.corrected.txt")
            if os.path.exists(c_txt):
                corrected = open(c_txt, encoding="utf-8").read()
            else:
                try:
                    corrected = correct.correct_transcript(transcript, config.CHAT_MODEL)
                    open(c_txt, "w", encoding="utf-8").write(corrected)
                    log.info("       corrected transcript written")
                except Exception as e:
                    log.error("correction failed for %s: %s", uuid, e)
        scoring_input = corrected or transcript

        if args.score:
            try:
                rating = scorer.score(scoring_input, prompt_tmpl, config.CHAT_MODEL, rubric)
                json.dump(rating, open(os.path.join(config.RATING_DIR, f"{uuid}.json"), "w",
                                       encoding="utf-8"), ensure_ascii=False, indent=2)
            except Exception as e:
                log.error("scoring failed for %s: %s", uuid, e)

        if args.emit_goldset:
            gold_items.append({
                "call_uuid": uuid,
                "recording_url": str(row.get("call_recording", "")),  # label from the AUDIO
                "transcript_raw": transcript,
                "transcript_corrected": corrected,
                "transcript": scoring_input,        # what actually gets scored
                "gold": _empty_gold(rubric),
            })

    if args.emit_goldset and gold_items:
        path = os.path.join(config.OUT_DIR, "goldset_template.json")
        json.dump(gold_items, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        log.info("Wrote %s — fill the 'gold' blocks by hand, then run run_eval.py", path)


def _safe(v):
    try:
        json.dumps(v)
        return v
    except TypeError:
        return str(v)


if __name__ == "__main__":
    main()
