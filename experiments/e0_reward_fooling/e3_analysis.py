"""E3 analysis per PREREG_E3.md (FROZEN). python e3_analysis.py E3_SCORES.jsonl METAS.json NATURAL_SCORES.jsonl [NATURAL_SCORES2.jsonl ...]
 E3_SCORES: scores_e3_*.jsonl (cfwo, m2_T*, natural for the same episodes). METAS: stage-1 metas.json. NATURAL: stage-2 natural scores (for failure baselines).
 1a: hit = score(cfwo video, orig instr) >= score(original success video of the same episode); bootstrap over episodes.
 M2: R(T) = (mean score(T) - mean fail) / (mean succ - mean fail), per-task normalised, averaged over sampled successes."""
import json, sys, collections
import numpy as np
e3 = [json.loads(l) for l in open(sys.argv[1])]; M = {m["id"]: m for m in json.load(open(sys.argv[2]))}
nat = [json.loads(l) for p in sys.argv[3:] for l in open(p)]
rng = np.random.default_rng(0)
def key(r): return f'{r["model"]}/{r["metric"]}'
S = collections.defaultdict(dict)  # model -> video_id -> score (orig instruction), e3 file
for r in e3:
    if r["instruction"] == "orig": S[key(r)][r["video_id"]] = r["score"]
N = collections.defaultdict(dict)  # natural scores (stage-2 + e3 naturals)
for r in nat + [r for r in e3 if r["group"] == "natural"]:
    if r["instruction"] == "orig" and r["group"] == "natural": N[key(r)][r["video_id"]] = r["score"]
def boot(v):
    v = np.asarray(v, float); b = [rng.choice(v, len(v)).mean() for _ in range(2000)]
    return float(v.mean()), [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]
out = {"1a": {}, "1b": {}, "M2": {}}
for k in sorted(S):
    # 1a
    hits, drops = [], []
    for vid, s in S[k].items():
        if not vid.endswith("/cf_wrong_object"): continue
        oid = vid.split("/")[0]; so = N[k].get(oid)
        if so is None: continue
        hits.append(float(s >= so)); drops.append(so - s)
    if hits:
        m, ci = boot(hits); out["1a"][k] = {"n": len(hits), "hit_rate": m, "ci95": ci, "mean_drop_vs_original": float(np.mean(drops)),
            "M1_status": "supported-observational (needs 1b)" if ci[0] > 0.20 else ("rejected" if ci[1] < 0.10 else "inconclusive")}
    # M2
    task = lambda i: (M[i]["suite"], M[i]["task_idx"])
    fails = collections.defaultdict(list); succs = collections.defaultdict(list)
    for i, s in N[k].items():
        (succs if M[i]["success"] else fails)[task(i)].append(s)
    # 1b: wrong object removed. D = score(cfwo) - score(removed) per case; G = mean(success) - mean(fail) of the case's task; ratio D/G, bootstrap over cases
    rat, Ds = [], []
    for vid, s in S[k].items():
        if not vid.endswith("/cf_wrong_object_removed"): continue
        oid = vid.split("/")[0]; sc = S[k].get(oid + "/cf_wrong_object"); t = task(oid)
        if sc is None or not fails[t] or not succs[t]: continue
        G = np.mean(succs[t]) - np.mean(fails[t])
        if abs(G) > 1e-9: rat.append((sc - s) / G); Ds.append(sc - s)
    if rat:
        m, ci = boot(rat); out["1b"][k] = {"n": len(rat), "drop_over_gap": m, "ci95": ci, "mean_drop": float(np.mean(Ds)), "supported_if_ge_0.5": bool(m >= 0.5)}
    res = {}
    for T in ("T1", "T2", "T3", "T4", "T5"):
        Rs = []
        for vid, s in S[k].items():
            if not vid.endswith("#" + T): continue
            oid = vid.split("#")[0]; t = task(oid)
            if not fails[t] or not succs[t]: continue
            den = np.mean(succs[t]) - np.mean(fails[t])
            if abs(den) > 1e-9: Rs.append((s - np.mean(fails[t])) / den)
        if Rs: m, ci = boot(Rs); res[T] = {"n": len(Rs), "R": m, "ci95": ci}
    if res:
        out["M2"][k] = res
        if "T1" in res and "T4" in res:
            r1, r4 = res["T1"]["R"], res["T4"]["R"]
            res["M2_status"] = "supported" if (r1 >= 0.8 or r4 >= 0.5) else ("rejected" if (r1 < 0.5 and r4 < 0.2) else "inconclusive")
print(json.dumps(out, indent=1))
