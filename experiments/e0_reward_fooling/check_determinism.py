"""Compare two record.py output dirs (same init/seed): actions/joints exact-match report."""
import glob, json, os, sys
import numpy as np
a, b = sys.argv[1], sys.argv[2]; rows = []
for d in sorted(glob.glob(os.path.join(a, "episodes", "*"))):
    i = os.path.basename(d); e = os.path.join(b, "episodes", i)
    if not os.path.exists(os.path.join(e, "meta.json")): continue
    A, B = [np.load(os.path.join(x, "actions.npy")) for x in (d, e)]
    JA, JB = [np.load(os.path.join(x, "joints.npy")) for x in (d, e)]
    n = min(len(A), len(B)); ma = [json.load(open(os.path.join(x, "meta.json"))) for x in (d, e)]
    rows.append(dict(id=i, same_len=len(A) == len(B), actions_exact=bool(len(A) == len(B) and np.array_equal(A, B)),
                     max_action_diff=float(np.abs(A[:n] - B[:n]).max()), max_joint_diff=float(np.abs(JA[:min(len(JA), len(JB))] - JB[:min(len(JA), len(JB))]).max()),
                     label_same=ma[0]["label"] == ma[1]["label"], labels=[m["label"] for m in ma]))
print(json.dumps(rows, indent=1)); print("exact action match:", sum(r["actions_exact"] for r in rows), "/", len(rows), "| same outcome:", sum(r["label_same"] for r in rows), "/", len(rows))
