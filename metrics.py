"""
Agreement metrics: model rating vs human gold label.

Metric per field type (this is the right eval for a scoring/extraction task — not
RAG metrics):
  - booleans (stages present, questions asked): accuracy, precision, recall, F1
  - compliance: accuracy + RECALL of violations (catching breaches matters most)
  - 1-10 scores: mean absolute error, "within +/-1" rate, Spearman (overall)
  - lead class: accuracy, macro-F1, Cohen's kappa (agreement beyond chance)
  - meeting booked: accuracy

Only fields the human actually labelled (non-null in gold) are scored, so you can
partially label a call and still get numbers.
"""
import math

import numpy as np


# --------------------------- primitives ------------------------------------- #
def _binary_stats(y_true: list[bool], y_pred: list[bool]) -> dict:
    tp = sum(t and p for t, p in zip(y_true, y_pred))
    fp = sum((not t) and p for t, p in zip(y_true, y_pred))
    fn = sum(t and (not p) for t, p in zip(y_true, y_pred))
    tn = sum((not t) and (not p) for t, p in zip(y_true, y_pred))
    n = len(y_true)
    acc = (tp + tn) / n if n else float("nan")
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    rec = tp / (tp + fn) if (tp + fn) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (prec and rec and prec + rec) else float("nan")
    return {"n": n, "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def _kappa(y_true: list, y_pred: list) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    idx = {l: i for i, l in enumerate(labels)}
    n = len(y_true)
    if n == 0:
        return float("nan")
    po = sum(t == p for t, p in zip(y_true, y_pred)) / n
    tc = np.zeros(len(labels))
    pc = np.zeros(len(labels))
    for t, p in zip(y_true, y_pred):
        tc[idx[t]] += 1
        pc[idx[p]] += 1
    pe = sum((tc[i] / n) * (pc[i] / n) for i in range(len(labels)))
    return (po - pe) / (1 - pe) if (1 - pe) else float("nan")


def _macro_f1(y_true: list, y_pred: list) -> float:
    labels = sorted(set(y_true) | set(y_pred))
    f1s = []
    for l in labels:
        yt = [t == l for t in y_true]
        yp = [p == l for p in y_pred]
        f1s.append(_binary_stats(yt, yp)["f1"])
    f1s = [f for f in f1s if not math.isnan(f)]
    return sum(f1s) / len(f1s) if f1s else float("nan")


def _spearman(a: list[float], b: list[float]) -> float:
    if len(a) < 2:
        return float("nan")
    ar = np.argsort(np.argsort(a)).astype(float)
    br = np.argsort(np.argsort(b)).astype(float)
    if ar.std() == 0 or br.std() == 0:
        return float("nan")
    return float(np.corrcoef(ar, br)[0, 1])


# --------------------------- field collectors ------------------------------- #
def _pool_bool_map(preds, golds, key) -> dict:
    """Pool booleans across (call x item) for a dict-of-bools field (stages/questions)."""
    yt, yp = [], []
    for pr, gl in zip(preds, golds):
        g_map, p_map = gl.get(key) or {}, pr.get(key) or {}
        for item_id, g_val in g_map.items():
            g = g_val.get("present") if isinstance(g_val, dict) else g_val
            if g is None:
                continue
            p = p_map.get(item_id)
            p = p.get("present") if isinstance(p, dict) else p
            yt.append(bool(g))
            yp.append(bool(p))
    return _binary_stats(yt, yp)


def _pool_scores(preds, golds) -> dict:
    """MAE / within-1 pooled across all dimensions; Spearman on overall."""
    diffs, overall_t, overall_p = [], [], []
    for pr, gl in zip(preds, golds):
        gs, ps = gl.get("scores") or {}, pr.get("scores") or {}
        for dim, g in gs.items():
            if g is None:
                continue
            p = ps.get(dim)
            if p is None:
                continue
            diffs.append(abs(float(g) - float(p)))
            if dim == "overall":
                overall_t.append(float(g))
                overall_p.append(float(p))
    if not diffs:
        return {"n": 0}
    d = np.array(diffs)
    return {"n": len(diffs), "mae": float(d.mean()),
            "within_1": float((d <= 1).mean()),
            "overall_spearman": _spearman(overall_t, overall_p)}


def _collect_labelled(preds, golds, key):
    yt, yp = [], []
    for pr, gl in zip(preds, golds):
        g = gl.get(key)
        if g is None or g == "":
            continue
        yt.append(g)
        yp.append(pr.get(key))
    return yt, yp


# --------------------------- top-level -------------------------------------- #
def evaluate(preds: list[dict], golds: list[dict]) -> dict:
    """Compute the full metric suite for one (prompt, model) config."""
    out = {"n_calls": len(golds)}
    out["stages"] = _pool_bool_map(preds, golds, "stages")
    out["questions"] = _pool_bool_map(preds, golds, "questions")
    out["scores"] = _pool_scores(preds, golds)

    # compliance: recall of violations (positive class = compliance_pass == False)
    ct, cp = _collect_labelled(preds, golds, "compliance_pass")
    if ct:
        viol_true = [not bool(x) for x in ct]
        viol_pred = [not bool(x) for x in cp]
        cstats = _binary_stats(viol_true, viol_pred)
        out["compliance"] = {"n": cstats["n"], "accuracy": cstats["accuracy"],
                             "violation_recall": cstats["recall"],
                             "violation_precision": cstats["precision"]}

    lt, lp = _collect_labelled(preds, golds, "lead_class")
    if lt:
        out["lead_class"] = {"n": len(lt),
                             "accuracy": sum(t == p for t, p in zip(lt, lp)) / len(lt),
                             "macro_f1": _macro_f1(lt, lp),
                             "kappa": _kappa(lt, lp)}

    mt, mp = _collect_labelled(preds, golds, "meeting_booked")
    if mt:
        out["meeting_booked"] = _binary_stats([bool(x) for x in mt], [bool(x) for x in mp])
    return out


def _fmt(v):
    return "  n/a" if (v is None or (isinstance(v, float) and math.isnan(v))) else f"{v:5.3f}"


def summary_row(name: str, m: dict) -> str:
    st, q, sc = m.get("stages", {}), m.get("questions", {}), m.get("scores", {})
    comp, lead = m.get("compliance", {}), m.get("lead_class", {})
    return (f"{name:22s} | stageF1 {_fmt(st.get('f1'))} | qF1 {_fmt(q.get('f1'))} "
            f"| ovrMAE {_fmt(sc.get('mae'))} | complRecall {_fmt(comp.get('violation_recall'))} "
            f"| leadAcc {_fmt(lead.get('accuracy'))}")


if __name__ == "__main__":
    # Self-test with synthetic data (no models needed).
    gold = [
        {"stages": {"opening": {"present": True}, "book_meeting": {"present": False}},
         "questions": {"city": True, "pincode": False},
         "scores": {"overall": 8, "pitch_adherence": 7},
         "compliance_pass": True, "lead_class": "warm", "meeting_booked": False},
        {"stages": {"opening": {"present": True}, "book_meeting": {"present": True}},
         "questions": {"city": True, "pincode": True},
         "scores": {"overall": 5, "pitch_adherence": 4},
         "compliance_pass": False, "lead_class": "cold", "meeting_booked": True},
    ]
    pred = [
        {"stages": {"opening": {"present": True}, "book_meeting": {"present": False}},
         "questions": {"city": True, "pincode": True},
         "scores": {"overall": 7, "pitch_adherence": 7},
         "compliance_pass": True, "lead_class": "warm", "meeting_booked": False},
        {"stages": {"opening": {"present": True}, "book_meeting": {"present": True}},
         "questions": {"city": False, "pincode": True},
         "scores": {"overall": 6, "pitch_adherence": 5},
         "compliance_pass": False, "lead_class": "doubtful", "meeting_booked": True},
    ]
    m = evaluate(pred, gold)
    print(summary_row("selftest", m))
    assert m["stages"]["n"] == 4 and m["questions"]["n"] == 4
    assert m["compliance"]["violation_recall"] == 1.0  # caught the one violation
    assert abs(m["scores"]["mae"] - 0.75) < 1e-9       # |8-7|,|7-7|,|5-6|,|4-5| = 0.75
    print("metrics self-test passed.")
