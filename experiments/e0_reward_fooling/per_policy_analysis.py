"""E1 stage 2 follow-up: length-matched paired AUROC split by failing policy / failure label / suite. python per_policy_analysis.py DIR"""
import glob, json, os, sys, collections
import numpy as np
d = sys.argv[1]
M = {m["id"]: m for m in json.load(open(os.path.join(d, "metas.json")))}
nat = collections.defaultdict(dict); lm = collections.defaultdict(list)
for p in glob.glob(os.path.join(d, "scores_[0-9]*of*.jsonl")):
    for l in open(p):
        r = json.loads(l)
        if r["group"] == "natural" and r["instruction"] == "orig": nat[f'{r["model"]}/{r["metric"]}'][r["video_id"]] = r["score"]
for p in glob.glob(os.path.join(d, "scores_lm_*of*.jsonl")):
    for l in open(p):
        r = json.loads(l)
        if r["instruction"] == "orig": lm[f'{r["model"]}/{r["metric"]}'].append(r)
rng = np.random.default_rng(0)
def summ(per_f):
    per_f = np.array(per_f); b = [rng.choice(per_f, len(per_f)).mean() for _ in range(2000)]
    return f"{per_f.mean():.3f} [{np.percentile(b,2.5):.3f},{np.percentile(b,97.5):.3f}] n={len(per_f)}"
for model in sorted(nat):
    sc = nat[model]; win = collections.defaultdict(list)
    for r in lm[model]:
        sS = sc.get(r["pair_success"]);
        if sS is None: continue
        win[r["orig_id"]].append((sS > r["score"]) + 0.5 * (sS == r["score"]))
    pf = {i: np.mean(v) for i, v in win.items()}
    print(f"== {model}")
    for name, key in (("policy", lambda i: M[i]["policy"]), ("label", lambda i: M[i]["label"]), ("suite", lambda i: M[i]["suite"]),
                      ("policy+suite", lambda i: M[i]["policy"] + ":" + M[i]["suite"])):
        g = collections.defaultdict(list)
        for i, v in pf.items(): g[key(i)].append(v)
        for k in sorted(g): print(f"  {name:12s} {k:24s} {summ(g[k])}")
    # untruncated AUROC per failing policy (successes pooled)
    pos = [v for i, v in sc.items() if M[i]["success"]]
    for pol in "ABC":
        neg = [v for i, v in sc.items() if not M[i]["success"] and M[i]["policy"] == pol]
        a = np.mean([(p > n) + 0.5 * (p == n) for p in pos for n in neg]); print(f"  untruncated AUROC fail-policy {pol}: {a:.3f} (n_fail={len(neg)})")
