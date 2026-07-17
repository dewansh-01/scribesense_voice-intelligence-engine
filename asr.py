"""
Transcription + diarization with your fine-tuned Whisper (CT2) + pyannote.
Models load once. GPU work is single-threaded. Same logic that carries to Stage 1.
"""
import logging

import numpy as np
import torch

import config

log = logging.getLogger("asr")

_whisper = None
_diarizer = None


def load_models() -> None:
    global _whisper, _diarizer
    from faster_whisper import WhisperModel
    from pyannote.audio import Pipeline as PyannotePipeline

    log.info("Loading faster-whisper from %s", config.WHISPER_MODEL_PATH)
    _whisper = WhisperModel(config.WHISPER_MODEL_PATH, device=config.DEVICE,
                            compute_type=config.COMPUTE_TYPE)
    log.info("Loading pyannote %s", config.DIARIZATION_MODEL)
    _diarizer = PyannotePipeline.from_pretrained(config.DIARIZATION_MODEL,
                                                 use_auth_token=config.HF_TOKEN)
    if config.DEVICE.startswith("cuda"):
        _diarizer.to(torch.device("cuda:0"))
    log.info("Models ready.")


def _assign_speaker(start, end, diarization) -> str:
    best, ov = "SPEAKER_00", 0.0
    for turn, _, spk in diarization.itertracks(yield_label=True):
        o = min(end, turn.end) - max(start, turn.start)
        if o > ov:
            ov, best = o, spk
    return best


def transcribe_and_diarize(audio: np.ndarray) -> tuple[list[dict], str]:
    """Returns (segments[{start,end,speaker,text}], transcript_text)."""
    if _whisper is None:
        raise RuntimeError("call load_models() first")
    diar = _diarizer({"waveform": torch.from_numpy(audio).unsqueeze(0), "sample_rate": 16000},
                     **({"num_speakers": config.NUM_SPEAKERS} if config.NUM_SPEAKERS else {}))
    segs, _info = _whisper.transcribe(
        audio,
        language=config.WHISPER_LANGUAGE,
        beam_size=config.WHISPER_BEAM_SIZE,
        vad_filter=True,
        vad_parameters={"threshold": config.VAD_THRESHOLD,
                        "min_silence_duration_ms": config.VAD_MIN_SILENCE_MS},
        condition_on_previous_text=False,   # stops the runaway word-salad you saw
    )
    segments, lines = [], []
    for s in segs:
        txt = s.text.strip()
        if not txt:
            continue
        spk = _assign_speaker(s.start, s.end, diar)
        segments.append({"start": round(s.start, 2), "end": round(s.end, 2),
                         "speaker": spk, "text": txt})
        lines.append(f"[{s.start:.1f}s - {s.end:.1f}s] {spk}: {txt}")
    return segments, "\n".join(lines)
