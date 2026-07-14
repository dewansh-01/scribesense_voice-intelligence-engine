"""Download a recording and decode it to a 16 kHz mono waveform in memory."""
import io
import logging

import numpy as np
import requests
from tenacity import retry, stop_after_attempt, wait_exponential

import config

log = logging.getLogger("audio")

try:
    from faster_whisper import decode_audio
except ImportError:
    from faster_whisper.audio import decode_audio


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=20), reraise=True)
def _download(url: str) -> bytes:
    r = requests.get(url, timeout=config.DOWNLOAD_TIMEOUT)
    r.raise_for_status()
    if not r.content:
        raise ValueError("empty audio response")
    return r.content


def fetch_waveform(url: str) -> tuple[np.ndarray, float]:
    """Returns (float32 mono @16kHz, duration_seconds)."""
    raw = _download(url)
    audio = np.asarray(decode_audio(io.BytesIO(raw), sampling_rate=16000), dtype=np.float32)
    return audio, float(len(audio) / 16000.0)
