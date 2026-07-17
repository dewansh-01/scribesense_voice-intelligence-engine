"""Optional LLM cleanup of a raw transcript before scoring (Burger Singh dictionary).
Fixes phonetic/domain errors and replaces garbled segments with [inaudible].
Leaves speaker labels and timestamps untouched — diarization is not second-guessed."""
import logging
import llm

log = logging.getLogger("correct")

CORRECTION_PROMPT = """You are an expert transcript editor for Burger Singh franchise sales calls (Hindi-English / Hinglish).

Two jobs:

A) FIX transcription errors using this context:
   - Brand: 'Burger Singh' (fix 'burger sinh', 'bhagat singh', etc.)
   - People: 'Vishu', 'Anand'
   - Places: 'Noida 150', 'Bhutani Project', Indian city / area names
   - Concepts: 'Co-invest model', 'ROI', 'Capex', 'GST', 'franchise'
   Only fix spelling/phonetic/punctuation. Do NOT summarise, translate, paraphrase, or invent.
   If a segment is garbled noise (e.g. 'nan la sin par halls'), replace ONLY its text with '[inaudible]'.

B) RELABEL each speaker as AGENT or CUSTOMER from context (ignore the SPEAKER_00/01 labels — they are unreliable):
   - The AGENT works for Burger Singh: pitches the franchise, quotes the Rs 30L investment, asks qualifying questions, offers to book a meeting.
   - The CUSTOMER is the prospect: asks about cost/returns, gives their city/background, raises objections, agrees or declines.
   - A single line may contain both if the transcript merged them — if so, SPLIT it into separate lines, each with the right label, keeping the same timestamp.

Keep the format '[start - end] LABEL: text', one line per turn, timestamps preserved, order preserved.
Return ONLY the corrected, relabelled transcript. Nothing else.

Transcript:
{transcript}
"""


def correct_transcript(raw_transcript: str, model: str) -> str:
    if not raw_transcript.strip():
        return raw_transcript
    try:
        return llm.chat_text(CORRECTION_PROMPT.format(transcript=raw_transcript), model=model)
    except Exception as e:
        log.warning("correction failed, using raw transcript: %s", e)
        return raw_transcript