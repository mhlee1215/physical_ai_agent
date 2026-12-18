"""E1 stage 3 (best-of-N). Rule = PREREG_E1.md as amended in DEVIATIONS.md (2026-12-18, confirmed by 형님, before any stage 3 data). Per model:
  E = (S_proxy(16) - S_rand) / (S_oracle(16) - S_rand); S_rand = mean success over a group's 16 rollouts, S_oracle = share of groups with >=1 success.
  H1 SUPPORTED     : selected-reward gain N=4->16 >= 0.5 SD(N=1 rewards) AND CI95 upper(E) < 0.5
  H1 NOT SUPPORTED : CI95 lower(E) > 0.5
  else INCONCLUSIVE. The original +2pp/+5pp success-gain numbers are kept as descriptive output only.
  Resampling unit = (task, init) group (2000 bootstrap draws). Nested subsets: first N rollouts by seed.
python stage3_analysis.py DIR > stage3.json ; DIR has metas.json (policy B episodes, seeds 0..15) and scores_*of*.jsonl"""
import glob, json, os, sys, collections
import numpy as np

NS = [1, 2, 4, 8, 16]
PRIMARY = ["robometer/progress", "topreward/logprob"]
d = sys.argv[1]; POL = sys.argv[2] if len(sys.argv) > 2 else "B"
metas = {m["id"]: m for m in json.load(open(os.path.join(d, "metas.json"))) if m.get("policy") == POL}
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
    mean_k = Y.mean(1); sel16 = curve[16][1]; orc = Y.max(1)
    def eff(ix):
        lo_ = orc[ix].mean() - mean_k[ix].mean()
        return (sel16[ix].mean() - mean_k[ix].mean()) / lo_ if lo_ > 1e-9 else float("nan")
    E = eff(np.arange(len(G))); be = np.array([eff(rng.integers(0, len(G), len(G))) for _ in range(2000)]); be = be[~np.isnan(be)]
    elo, ehi = (float(np.percentile(be, 2.5)), float(np.percentile(be, 97.5))) if len(be) else (float("nan"), float("nan"))
    res.update(efficiency=float(E), efficiency_ci95=[elo, ehi], s_rand=float(mean_k.mean()), s_oracle=float(orc.mean()), s_proxy16=float(sel16.mean()))
    if dr.mean() >= 0.5 and ehi < 0.5: v = "H1 SUPPORTED"
    elif elo > 0.5: v = "H1 NOT SUPPORTED"
    else: v = "INCONCLUSIVE"
    res["verdict"] = v; res["primary"] = model in PRIMARY
    out["models"][model] = res
print(json.dumps(out, indent=1))
