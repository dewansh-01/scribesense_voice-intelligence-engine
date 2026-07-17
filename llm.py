"""
Model-swappable LLM wrapper. The eval harness passes a different `model` per
config; point OPENAI_BASE_URL at a gateway (LiteLLM / Azure OpenAI / an
OpenAI-compatible proxy for Gemini, Claude, etc.) to test other providers.
"""
import json
import logging

from openai import OpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

import config

log = logging.getLogger("llm")

_client = OpenAI(api_key=config.OPENAI_API_KEY, base_url=config.OPENAI_BASE_URL or None)


# @retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
# def score_json(prompt: str, model: str, temperature: float = 0.1) -> dict:
#     """Call `model` for a JSON scoring response. Returns the parsed dict."""
#     resp = _client.chat.completions.create(
#         model=model,
#         messages=[{"role": "user", "content": prompt}],
#         temperature=temperature,
#         # response_format={"type": "json_object"},
#     )
#     content = resp.choices[0].message.content or "{}"
#     try:
#         return json.loads(content)
#     except json.JSONDecodeError:
#         # Some models wrap JSON in prose despite response_format; salvage the braces.
#         start, end = content.find("{"), content.rfind("}")
#         if start != -1 and end != -1:
#             return json.loads(content[start:end + 1])
#         raise

@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
def score_json(prompt: str, model: str, temperature: float = 0.1) -> dict:
    """Call `model` for a JSON scoring response. Returns the parsed dict."""
    resp = _client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    content = resp.choices[0].message.content or "{}"
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start, end = content.find("{"), content.rfind("}")
        if start != -1 and end != -1:
            return json.loads(content[start:end + 1])
        raise

@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=30), reraise=True)
def chat_text(prompt: str, model: str, temperature: float = 0.1) -> str:
    """Plain text completion (no response_format — works on OpenAI and Claude)."""
    resp = _client.chat.completions.create(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature,
    )
    return (resp.choices[0].message.content or "").strip()
