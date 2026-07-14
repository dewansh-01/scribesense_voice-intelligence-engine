"""
The rubric-driven scorer.

load_rubric() -> dict from rubric.yaml
render_prompt(template, rubric, transcript) -> filled prompt
score(transcript, prompt_template, model) -> canonical rating dict

The canonical dict is the shape the eval harness and the gold set both use, so a
model prediction and a human label are directly comparable.
"""
import logging

import yaml

import config
import llm

log = logging.getLogger("scorer")


def load_rubric(path: str | None = None) -> dict:
    with open(path or config.RUBRIC_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


def rubric_to_text(rubric: dict) -> str:
    """Render the rubric into readable text to inject into the prompt."""
    lines = [f"Rubric version: {rubric['version']}", "", "STAGES:"]
    for s in rubric["stages"]:
        lines.append(f"  - {s['id']}: {s['name']} — {s['desc']}")
    lines.append("\nMANDATORY QUESTIONS:")
    for q in rubric["mandatory_questions"]:
        lines.append(f"  - {q['id']}: {q['text']}")
    c = rubric["compliance"]
    lines.append("\nCOMPLIANCE (violation => compliance_pass=false):")
    lines.append(f"  - Allowed investment figure: {c['allowed_investment_figure']}")
    lines.append(f"  - Forbidden topics: {', '.join(c['forbidden_topics'])}")
    lines.append(f"  - Approved claim ranges: {c['approved_claims']}")
    lines.append(f"  - Disallowed promises: {', '.join(c['disallowed_promises'])}")
    lines.append("\nSCORE DIMENSIONS (1-10): " +
                 ", ".join(d["id"] for d in rubric["score_dimensions"]) + ", overall")
    lines.append("LEAD CLASSES: " + ", ".join(rubric["lead_classes"]))
    return "\n".join(lines)


def render_prompt(template: str, rubric: dict, transcript: str) -> str:
    return template.format(rubric=rubric_to_text(rubric),
                           version=rubric["version"], transcript=transcript)


def _canonicalize(raw: dict, rubric: dict) -> dict:
    """Coerce a raw LLM dict into the canonical shape; fill missing keys safely."""
    stage_ids = [s["id"] for s in rubric["stages"]]
    q_ids = [q["id"] for q in rubric["mandatory_questions"]]
    dim_ids = [d["id"] for d in rubric["score_dimensions"]]

    def as_bool(v):
        if isinstance(v, bool):
            return v
        return str(v).strip().lower() in ("true", "yes", "1", "present")

    def as_int(v, lo=0, hi=10):
        try:
            return max(lo, min(hi, int(round(float(v)))))
        except (TypeError, ValueError):
            return None

    raw_stages = raw.get("stages", {}) or {}
    stages = {}
    for sid in stage_ids:
        st = raw_stages.get(sid, {}) or {}
        if isinstance(st, bool):
            st = {"present": st}
        stages[sid] = {"present": as_bool(st.get("present", False)),
                       "quality": as_int(st.get("quality"))}

    raw_q = raw.get("questions", {}) or {}
    questions = {qid: as_bool(raw_q.get(qid, False)) for qid in q_ids}

    raw_scores = raw.get("scores", {}) or {}
    scores = {did: as_int(raw_scores.get(did)) for did in dim_ids}
    scores["overall"] = as_int(raw_scores.get("overall"))

    return {
        "rubric_version": raw.get("rubric_version", rubric["version"]),
        "stages": stages,
        "questions": questions,
        "compliance_pass": as_bool(raw.get("compliance_pass", True)),
        "violations": raw.get("violations", []) or [],
        "scores": scores,
        "lead_class": str(raw.get("lead_class", "")).strip().lower() or None,
        "lead_reason": raw.get("lead_reason", ""),
        "investment_capacity": str(raw.get("investment_capacity", "")).strip().lower() or None,
        "meeting_booked": as_bool(raw.get("meeting_booked", False)),
        "objection": raw.get("objection", ""),
        "city": raw.get("city") or None,
        "summary": raw.get("summary", ""),
        "coaching_points": raw.get("coaching_points", []) or [],
    }


def score(transcript: str, prompt_template: str, model: str, rubric: dict) -> dict:
    prompt = render_prompt(prompt_template, rubric, transcript)
    raw = llm.score_json(prompt, model=model)
    return _canonicalize(raw, rubric)
