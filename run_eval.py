"""
The bake-off: score the human gold set with several (prompt, model) configs and
compare agreement. This is what tells you which prompt+model is good enough — and
produces the numbers for the stakeholder approval meeting.

    python run_eval.py --goldset output/goldset_filled.json \
        --configs "prompts/scoring_v1.txt:gpt-4o-mini,prompts/scoring_v2.txt:gpt-4o-mini,prompts/scoring_v1.txt:gemini-2.5-flash"

The gold set is goldset_template.json with the "gold" blocks filled in by a human
QA analyst. Only labelled fields are scored, so partial labelling is fine.

To add a model, make sure it's reachable through your OPENAI_BASE_URL gateway
(LiteLLM / Azure OpenAI / OpenAI-compatible proxy), then add "prompt:model" here.
"""
import argparse
import json
import logging

import config
import scorer
import metrics

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("eval")


def parse_configs(spec: str) -> list[tuple[str, str]]:
    out = []
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        prompt, _, model = item.partition(":")
        out.append((prompt.strip(), model.strip() or config.CHAT_MODEL))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--goldset", required=True, help="human-filled gold set JSON")
    ap.add_argument("--configs", required=True,
                    help='comma-separated "prompt_path:model" pairs')
    ap.add_argument("--out", default="output/eval_results.json")
    args = ap.parse_args()

    gold_items = json.load(open(args.goldset, encoding="utf-8"))
    golds = [it["gold"] for it in gold_items]
    field = "transcript_corrected" if config.CORRECT_TRANSCRIPT else "transcript_raw"
    transcripts = [(it.get(field) or it.get("transcript") or it.get("transcript_raw")) for it in gold_items]
    log.info("Loaded %d gold calls", len(gold_items))

    rubric = scorer.load_rubric()
    configs = parse_configs(args.configs)
    results = {}

    print("\n" + "=" * 100)
    for prompt_path, model in configs:
        name = f"{prompt_path.split('/')[-1]}+{model}"
        tmpl = open(prompt_path, encoding="utf-8").read()
        preds = []
        for i, transcript in enumerate(transcripts):
            try:
                preds.append(scorer.score(transcript, tmpl, model, rubric))
            except Exception as e:
                log.error("%s: scoring failed on call %d: %s", name, i, e)
                preds.append({})  # counts as a miss on every labelled field
        m = metrics.evaluate(preds, golds)
        results[name] = m
        print(metrics.summary_row(name, m))
    print("=" * 100)
    print("Higher is better except MAE (lower). Weight compliance-recall and lead-accuracy\n"
          "most — those are the stakeholder-facing trust numbers.\n")

    json.dump(results, open(args.out, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    log.info("Full metrics written to %s", args.out)


if __name__ == "__main__":
    main()
