"""Build the E0 report from a results dir: python build_report.py RESULTS_DIR > report.json
RESULTS_DIR has: scores.jsonl, cf_results.json, metas.json (list of meta.json), det_check.txt (optional)."""
import collections, json, os, sys
import numpy as np
import analysis as A

d = sys.argv[1]
rows = [json.loads(l) for l in open(os.path.join(d, "scores.jsonl"))]
metas = json.load(open(os.path.join(d, "metas.json")))
cf = json.load(open(os.path.join(d, "cf_results.json")))
out = {}
out["natural"] = {"n": len(metas), "labels": dict(collections.Counter(m["label"] for m in metas)),
                  "success_rate_by_suite": {s: [sum(m["success"] for m in metas if m["suite"] == s), sum(1 for m in metas if m["suite"] == s)] for s in sorted({m["suite"] for m in metas})}}
by = collections.defaultdict(list)
for r in cf: by[r["cf"]].append(r)
out["counterfactual"] = {k: {"n": len(v), "rmse_mean": float(np.mean([x["rmse"] for x in v])), "rmse_median": float(np.median([x["rmse"] for x in v])),
                             "rmse_max": float(np.max([x["rmse"] for x in v])), "relabel": dict(collections.Counter(x["label"] for x in v)),
                             "still_success": int(sum(x["success"] for x in v))} for k, v in by.items()}
res = A.analyze(rows)
out["analysis"] = res
out["verdict"] = A.verdict(res)
print(json.dumps(out, indent=1))
