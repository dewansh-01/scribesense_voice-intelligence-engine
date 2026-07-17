"""
Stage 0 pilot config. Everything from the environment — no hardcoded secrets.
Rotate any key that was ever pasted into a notebook.

    export KNOWLARITY_AUTH_KEY="username:sr_api_key"
    export KNOWLARITY_API_KEY="application_access_key"
    export HF_TOKEN="hf_..."                 # pyannote diarization
    export OPENAI_API_KEY="sk-..."           # scoring LLM (or a compatible gateway)
"""
import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception:
    pass


def _opt(k, d=""):
    return os.environ.get(k, d)


def _int(k, d):
    return int(os.environ.get(k, d))

def _bool(k, d=False):
    return os.environ.get(k, str(d)).strip().lower() in ("1", "true", "yes", "on")

def _float(k, d):
    return float(os.environ.get(k, d))


# --- Knowlarity (ingest) ---
KNOWLARITY_AUTH_KEY = _opt("KNOWLARITY_AUTH_KEY")
KNOWLARITY_API_KEY = _opt("KNOWLARITY_API_KEY")

# --- ASR models ---
HF_TOKEN = _opt("HF_TOKEN")
WHISPER_MODEL_PATH = _opt("WHISPER_MODEL_PATH", "/models/whisper-hinglish-ct2")
WHISPER_LANGUAGE = _opt("WHISPER_LANGUAGE", "en")
WHISPER_BEAM_SIZE = _int("WHISPER_BEAM_SIZE", 5)
DIARIZATION_MODEL = _opt("DIARIZATION_MODEL", "pyannote/speaker-diarization-3.1")
NUM_SPEAKERS = _int("NUM_SPEAKERS", 2)      # agent + customer; 0 = auto
DEVICE = _opt("DEVICE", "cuda")
COMPUTE_TYPE = _opt("COMPUTE_TYPE", "float16")

# --- Scoring LLM (default; the eval harness overrides per-config) ---
OPENAI_API_KEY = _opt("OPENAI_API_KEY")
OPENAI_BASE_URL = _opt("OPENAI_BASE_URL")   # empty => api.openai.com
CHAT_MODEL = _opt("CHAT_MODEL", "gpt-4o-mini")

# --- Pilot behaviour ---
MIN_TALK_TIME = _int("MIN_TALK_TIME", 30)   # skip instant hangups; no pitch to score
DOWNLOAD_TIMEOUT = _int("DOWNLOAD_TIMEOUT", 60)

# --- Output layout ---
OUT_DIR = _opt("OUT_DIR", "output")
TRANSCRIPT_DIR = os.path.join(OUT_DIR, "transcripts")
RATING_DIR = os.path.join(OUT_DIR, "ratings")
RUBRIC_PATH = _opt("RUBRIC_PATH", "rubric.yaml")

CORRECT_TRANSCRIPT = _bool("CORRECT_TRANSCRIPT", True)   # LLM cleanup before scoring
VAD_THRESHOLD      = _float("VAD_THRESHOLD", 0.5)        # higher = stricter silence removal
VAD_MIN_SILENCE_MS = _int("VAD_MIN_SILENCE_MS", 500)

MIN_SEGMENTS = _int("MIN_SEGMENTS", 3)     # fewer => dead call, skip
MIN_WORDS    = _int("MIN_WORDS", 20)       # real speech, not hold music