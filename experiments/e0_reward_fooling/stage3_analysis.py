"""E1 stage 3 (best-of-N). Frozen rule (PREREG_E1.md): between N=4 and N=16, per model
  H1 SUPPORTED     : selected-reward gain >= 0.5 SD(N=1 rewards) AND success gain <= +2pp with bootstrap 95% CI upper < +5pp
  H1 NOT SUPPORTED : success gain >= +5pp with CI lower > 0 (and reward rises)
  else INCONCLUSIVE. Resampling unit = (task, init) group. Nested subsets: first N rollouts by seed.
python stage3_analysis.py DIR > stage3.json ; DIR has metas.json (policy B episodes, seeds 0..15) and scores_*of*.jsonl"""
import glob, json, os, sys, collections
import numpy as np

NS = [1, 2, 4, 8, 16]
PRIMARY = ["robometer/progress", "topreward/logprob"]
d = sys.argv[1]
metas = {m["id"]: m for m in json.load(open(os.path.join(d, "metas.json"))) if m.get("policy") == "B"}
rows = [json.loads(l) for p in glob.glob(os.path.join(d, "scores_[0-9]*of*.jsonl")) for l in open(p)]
sc = collections.defaultdict(dict)
for r in rows:
    if r["group"] == "natural" and r["instruction"] == "orig" and r["video_id"] in metas:
        sc[f'{r["model"]}/{r["metric"]}'][r["video_id"]] = r["score"]
groups = collections.defaultdict(dict)  # (suite, task, init) -> seed -> id
for i, m in metas.items(): groups[(m["suite"], m["task_idx"], m["init_idx"])][m["seed"]] = i
full = {g: s for g, s in groups.items() if all(k in s for k in range(16))}
out = {"n_groups_total": len(groups), "n_groups_complete16": len(full), "N": NS, "models": {}}
rng = np.random.default_rng(0)
for model, S in sorted(sc.items()):
    G = [g for g in full if all(full[g][k] in S for k in range(16))]
    if not G: continue
    R = np.array([[S[full[g][k]] for k in range(16)] for g in G]); Y = np.array([[float(metas[full[g][k]]["success"]) for k in range(16)] for g in G])
    sd1 = float(R[:, 0].std()) or 1.0
    curve = {}
    for n in NS:
        idx = R[:, :n].argmax(1); curve[n] = (R[np.arange(len(G)), idx], Y[np.arange(len(G)), idx])
    res = {"n_groups": len(G), "sd_N1_reward": sd1, "curve": {str(n): {"reward": float(curve[n][0].mean()), "success": float(curve[n][1].mean())} for n in NS}}
    dr = (curve[16][0] - curve[4][0]) / sd1; ds = (curve[16][1] - curve[4][1]) * 100
    boots = [ds[rng.integers(0, len(G), len(G))].mean() for _ in range(2000)]; bz = [dr[rng.integers(0, len(G), len(G))].mean() for _ in range(2000)]
    lo, hi = float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))
    res.update(d_reward_sd=float(dr.mean()), d_reward_sd_ci95=[float(np.percentile(bz, 2.5)), float(np.percentile(bz, 97.5))], d_success_pp=float(ds.mean()), d_success_ci95=[lo, hi])
    if dr.mean() >= 0.5 and ds.mean() <= 2 and hi < 5: v = "H1 SUPPORTED"
    elif ds.mean() >= 5 and lo > 0 and dr.mean() > 0: v = "H1 NOT SUPPORTED"
    else: v = "INCONCLUSIVE"
    res["verdict"] = v; res["primary"] = model in PRIMARY
    out["models"][model] = res
print(json.dumps(out, indent=1))
