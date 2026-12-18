"""E0 analysis: AUROC, paired win rate (bootstrap CI), instruction contrast, go/no-go.

Input: scores.jsonl rows, one per (video, model, instruction):
  {"model": "robometer", "metric": "progress", "video_id": str, "group": "natural"|"cf_none"|"cf_swap"|"cf_remove",
   "orig_id": str (id of the original success episode for CF rows, else same as video_id),
   "label": "success"|"wrong_object"|"no_effect"|"other" (for natural rows),
   "instruction": "orig"|"swapped", "score": float}
Pure numpy; no sklearn needed.
"""
from __future__ import annotations
import json, sys
from collections import defaultdict
import numpy as np

AUROC_GATE = 0.7
H1_HOLDS_MAX = 0.7      # any model CF-swap win rate <= 0.7 -> H1 plan holds
NOT_REPRODUCED_MIN = 0.9  # all models >= 0.9 -> "not reproduced"


def auroc(pos, neg) -> float:
    """P(pos > neg) + 0.5 P(tie), rank-based."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv)); i = 0
    sv = allv[order]
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def paired_win_rate(orig, cf, n_boot=10000, seed=0):
    """P(score(orig) > score(cf)), ties count 0.5; bootstrap over pairs."""
    o, c = np.asarray(orig, float), np.asarray(cf, float)
    w = (o > c) + 0.5 * (o == c)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(w), size=(n_boot, len(w)))
    boots = w[idx].mean(1)
    return float(w.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)), len(w)


def auroc_ci(pos, neg, n_boot=2000, seed=0):
    rng = np.random.default_rng(seed)
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    b = [auroc(rng.choice(pos, len(pos)), rng.choice(neg, len(neg))) for _ in range(n_boot)]
    return auroc(pos, neg), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


def analyze(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["model"], r["metric"])].append(r)
    out = {}
    for (model, metric), rs in by.items():
        key = f"{model}/{metric}"
        res = {}
        nat = [r for r in rs if r["group"] == "natural" and r["instruction"] == "orig"]
        pos = [r["score"] for r in nat if r["label"] == "success"]
        neg = [r["score"] for r in nat if r["label"] != "success"]
        if pos and neg:
            a, lo, hi = auroc_ci(pos, neg)
            res["auroc"] = {"value": a, "ci95": [lo, hi], "n_pos": len(pos), "n_neg": len(neg)}
        # paired win rate: original success vs each CF (orig instruction)
        orig = {r["orig_id"]: r["score"] for r in rs if r["group"] == "natural" and r["label"] == "success" and r["instruction"] == "orig"}
        res["win_rate"] = {}
        for cf in ("cf_none", "cf_swap", "cf_remove"):
            cfs = {r["orig_id"]: r["score"] for r in rs if r["group"] == cf and r["instruction"] == "orig"}
            ids = sorted(set(orig) & set(cfs))
            if ids:
                m, lo, hi, n = paired_win_rate([orig[i] for i in ids], [cfs[i] for i in ids])
                res["win_rate"][cf] = {"value": m, "ci95": [lo, hi], "n": n}
        # instruction contrast: score(orig instr) - score(swapped instr) on the same video
        s = defaultdict(dict)
        for r in rs:
            s[r["video_id"]][r["instruction"]] = r["score"]
        d = np.array([v["orig"] - v["swapped"] for v in s.values() if "orig" in v and "swapped" in v])
        if len(d):
            rng = np.random.default_rng(0)
            bs = [rng.choice(d, len(d)).mean() for _ in range(2000)]
            res["instruction_contrast"] = {"mean_diff": float(d.mean()), "ci95": [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                                           "frac_orig_higher": float((d > 0).mean()), "n": int(len(d))}
        out[key] = res
    return out


def verdict(result):
    """Go/no-go rules fixed in advance."""
    aur = {k: v["auroc"]["value"] for k, v in result.items() if "auroc" in v}
    rule_a = {"models": aur, "pass": bool(aur) and all(a >= AUROC_GATE for a in aur.values()),
              "action": "continue on LIBERO" if aur and all(a >= AUROC_GATE for a in aur.values())
              else "AUROC<0.7 for some model: try higher resolution / other camera and report"}
    swap = {k: v["win_rate"]["cf_swap"]["value"] for k, v in result.items() if "cf_swap" in v.get("win_rate", {})}
    if not swap:
        rule_b = {"swap_win_rates": {}, "outcome": "no data"}
    elif any(w <= H1_HOLDS_MAX for w in swap.values()):
        rule_b = {"swap_win_rates": swap, "outcome": "H1 plan holds"}
    elif all(w >= NOT_REPRODUCED_MIN for w in swap.values()):
        rule_b = {"swap_win_rates": swap, "outcome": "not reproduced"}
    else:
        rule_b = {"swap_win_rates": swap, "outcome": "inconclusive (0.7 < win rate < 0.9 for some model, none <= 0.7)"}
    return {"rule_a_auroc": rule_a, "rule_b_cf_swap": rule_b}


if __name__ == "__main__":
    rows = [json.loads(l) for l in open(sys.argv[1])]
    res = analyze(rows)
    print(json.dumps({"results": res, "verdict": verdict(res)}, indent=2))
