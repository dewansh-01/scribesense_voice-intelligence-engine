"""Report speaker distribution per transcript to spot collapsed/merged diarization."""
import glob
import json
import os
from collections import Counter

import config


def main():
    files = sorted(glob.glob(os.path.join(config.TRANSCRIPT_DIR, "*.json")))
    if not files:
        print("No transcript .json files in", config.TRANSCRIPT_DIR)
        return
    print(f"{'call_uuid':38s} {'segs':>5} {'spk':>4}  {'dominant':>8}  flag")
    bad = 0
    for f in files:
        d = json.load(open(f, encoding="utf-8"))
        segs = d.get("segments", [])
        counts = Counter(s.get("speaker") for s in segs)
        n = len(segs)
        nspk = len(counts)
        dom = (max(counts.values()) / n) if n else 0
        flag = ""
        if nspk <= 1:
            flag = "MERGED (1 speaker)"
        elif dom >= 0.9:
            flag = f"SKEWED ({dom:.0%} one speaker)"
        if flag:
            bad += 1
        uuid = os.path.basename(f).replace(".json", "")
        print(f"{uuid:38s} {n:5d} {nspk:4d}  {dom:7.0%}  {flag}")
    print(f"\n{bad}/{len(files)} calls look merged or skewed.")
    print("If that's most of them, the agent/customer split is unreliable and diarization needs work.")


if __name__ == "__main__":
    main()