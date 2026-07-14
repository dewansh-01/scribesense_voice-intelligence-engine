# Stage 0 — evaluatable pilot

Goal: run the real pipeline on a sample of calls, score them against the playbook
rubric, and **measure how well the AI agrees with a human QA analyst** — with the
ability to try multiple prompts and LLMs. The output is your evidence for the
stakeholder approval meeting. No production infra, no database — file-based.

## ⚠️ Rotate keys first
Rotate the Knowlarity / HuggingFace / OpenAI keys that were in your notebooks.
Everything here reads from the environment (`.env.example`).

## What's here
| File | Role | Carries to Stage 1? |
|---|---|---|
| `ingest.py` | Your Knowlarity time-seek fetch + sample selector | ✅ |
| `audio.py`, `asr.py` | Download + Whisper(CT2) + pyannote, in memory | ✅ |
| `rubric.yaml` | **Versioned, editable** QA rubric (7 stages, questions, compliance) | ✅ |
| `prompts/scoring_v*.txt` | Scoring prompt variants to compare | ✅ (winner) |
| `scorer.py` | Rubric+prompt → LLM → canonical rating | ✅ |
| `run_pilot.py` | Fetch → transcribe → score → emit gold template | pilot driver |
| `metrics.py` | Agreement metrics (self-testable) | ✅ (regression) |
| `run_eval.py` | Prompt × model matrix over the gold set | ✅ (regression) |

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env      # fill in (rotated) keys
# Whisper model: point WHISPER_MODEL_PATH at your whisper-hinglish-ct2 folder
# (or convert once: ct2-transformers-converter --model Oriserve/Whisper-Hindi2Hinglish-Prime ...)
python metrics.py         # sanity check: prints "metrics self-test passed."
```

## The pilot, step by step
1. **Transcribe + score a sample, and emit a gold template**
   ```bash
   python run_pilot.py --date 2026-06-06 --n 50 --score --emit-goldset
   ```
   → `output/transcripts/`, `output/ratings/`, `output/goldset_template.json`

2. **Human-label the gold set.** Open `goldset_template.json`; for each call, read
   the transcript and fill the `gold` block (leave any field `null` to skip it).
   Save as `output/goldset_filled.json`. Start with ~30–50 calls; prioritise the
   fields stakeholders care about (compliance, lead class, overall score).

3. **Run the matrix** — compare prompts and models on agreement:
   ```bash
   python run_eval.py --goldset output/goldset_filled.json \
     --configs "prompts/scoring_v1.txt:gpt-4o-mini,prompts/scoring_v2.txt:gpt-4o-mini,prompts/scoring_v1.txt:gemini-2.5-flash"
   ```
   Prints a comparison (stage F1, question F1, overall-score MAE, compliance-recall,
   lead accuracy) and writes `output/eval_results.json`.

Pick the config with the best **compliance recall** and **lead accuracy** within
cost. Those numbers, plus a few sample rated calls, are what you present.

## Notes
- Testing another LLM = add `prompt:model` to `--configs`, with that model reachable
  through your `OPENAI_BASE_URL` gateway (LiteLLM / Azure OpenAI / OpenAI-compatible).
- The rubric is config: edit `rubric.yaml` and bump `version`; ratings are stamped
  with the version so you never mix rubrics.
- This is a pilot: run it, read real outputs, iterate the prompt/rubric. Only after
  sign-off do we wire the winner into Stage 1 (queue, Snowflake, daily schedule, reports).
```
