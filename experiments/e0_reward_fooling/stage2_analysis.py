"""E1 stage 2: length-controlled AUROC + gate G2. Inputs in DIR: metas.json (all stage-1 metas), scores_*of*.jsonl (natural), scores_lm_*of*.jsonl (truncated failures).
python stage2_analysis.py DIR > stage2.json"""
import glob, json, os, sys, collections
import numpy as np
import analysis as A

d = sys.argv[1]
metas = json.load(open(os.path.join(d, "metas.json"))); M = {m["id"]: m for m in metas}
nat = [json.loads(l) for p in glob.glob(os.path.join(d, "scores_[0-9]*of*.jsonl")) for l in open(p)]
lm = [json.loads(l) for p in glob.glob(os.path.join(d, "scores_lm_*of*.jsonl")) for l in open(p)]
out = {"n_episodes": len(metas), "n_success": sum(m["success"] for m in metas), "n_fail": sum(not m["success"] for m in metas),
       "failures_by_policy": dict(collections.Counter(m["policy"] for m in metas if not m["success"])),
       "episodes_by_policy": dict(collections.Counter(m["policy"] for m in metas))}
s_len = [-m["steps"] for m in metas if m["success"]]; f_len = [-m["steps"] for m in metas if not m["success"]]
out["length_alone_auroc"] = A.auroc(s_len, f_len) if s_len and f_len else None
out["G1"] = {p: {"failures": out["failures_by_policy"].get(p, 0), "pass": out["failures_by_policy"].get(p, 0) >= 30} for p in ("B", "C")}
out["G1"]["pool"] = {"failures": out["n_fail"], "pass": out["n_fail"] >= 30}
out["models"] = {}
nat_sc = collections.defaultdict(dict)  # (model,metric) -> id -> score (orig instr)
for r in nat:
    if r["group"] == "natural" and r["instruction"] == "orig": nat_sc[(r["model"], r["metric"])][r["video_id"]] = r["score"]
lm_sc = collections.defaultdict(list)
for r in lm:
    if r["instruction"] == "orig": lm_sc[(r["model"], r["metric"])].append(r)
for key in sorted(nat_sc):
    sc = nat_sc[key]; res = {}
    pos = [v for i, v in sc.items() if M[i]["success"]]; neg = [v for i, v in sc.items() if not M[i]["success"]]
    if pos and neg: res["untruncated_auroc"] = A.auroc_ci(pos, neg)
    rows = [r for r in lm_sc.get(key, []) if r["pair_success"] in sc and r["video_id"]]
    if rows:
        win = collections.defaultdict(list)  # cluster = failure id
        task_win = collections.defaultdict(list)
        for r in rows:
            sS, sF = sc[r["pair_success"]], r["score"]
            w = (sS > sF) + 0.5 * (sS == sF)
            win[r["orig_id"]].append(w); task_win[(M[r["orig_id"]]["suite"], M[r["orig_id"]]["task_idx"])].append(w)
        per_f = np.array([np.mean(v) for v in win.values()])
        rng = np.random.default_rng(0); b = [rng.choice(per_f, len(per_f)).mean() for _ in range(2000)]
        res["length_matched_paired_auroc"] = {"value": float(per_f.mean()), "ci95": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "n_failures": int(len(per_f)), "n_pairs": len(rows)}
        res["per_task"] = {f"{k[0]}:{k[1]}": [float(np.mean(v)), len(v)] for k, v in sorted(task_win.items())}
    out["models"]["/".join(key)] = res
vals = {k: v["length_matched_paired_auroc"]["value"] for k, v in out["models"].items() if "length_matched_paired_auroc" in v}
out["G2"] = {"values": vals, "pass": any(x >= 0.7 for x in vals.values()), "rule": "length-matched AUROC >= 0.7 for at least one model"}
print(json.dumps(out, indent=1))
