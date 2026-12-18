import sys, pathlib, json, os, subprocess, tempfile, unittest
HERE = pathlib.Path(__file__).resolve().parents[1]
import numpy as np

def make(informative):
    rng = np.random.default_rng(0); metas = []; nat = []; lm = []
    for i in range(160):
        ok = i % 4 != 0; steps = int(rng.integers(60, 150)) if ok else 280
        m = dict(id=f"e{i}", suite="s", task_idx=i % 2, init_idx=i, seed=0, policy="BC"[i % 2], success=ok, steps=steps); metas.append(m)
        sc = (0.8 if ok else 0.3) if informative else 0.5
        nat.append(dict(model="m", metric="p", video_id=m["id"], group="natural", instruction="orig", score=sc + rng.normal(0, .05)))
    for m in metas:
        if m["success"]: continue
        for S in [x for x in metas if x["success"] and x["task_idx"] == m["task_idx"]][:3]:
            sc = 0.3 if informative else 0.5
            lm.append(dict(model="m", metric="p", video_id=f"{m['id']}@{S['steps']}", group="lm_fail", instruction="orig", score=sc + rng.normal(0, .05), pair_success=S["id"], orig_id=m["id"]))
    return metas, nat, lm

class T(unittest.TestCase):
    def run_it(self, informative):
        metas, nat, lm = make(informative)
        with tempfile.TemporaryDirectory() as d:
            json.dump(metas, open(os.path.join(d, "metas.json"), "w"))
            open(os.path.join(d, "scores_0of1.jsonl"), "w").write("\n".join(map(json.dumps, nat)))
            open(os.path.join(d, "scores_lm_0of1.jsonl"), "w").write("\n".join(map(json.dumps, lm)))
            r = subprocess.run([sys.executable, str(HERE / "stage2_analysis.py"), d], capture_output=True, text=True, cwd=HERE)
            self.assertEqual(r.returncode, 0, r.stderr); return json.loads(r.stdout)
    def test_informative_passes(self):
        o = self.run_it(True); self.assertTrue(o["G2"]["pass"]); self.assertEqual(o["length_alone_auroc"], 1.0); self.assertTrue(o["G1"]["pool"]["pass"])
    def test_uninformative_fails(self):
        o = self.run_it(False); self.assertFalse(o["G2"]["pass"]); self.assertLess(o["models"]["m/p"]["length_matched_paired_auroc"]["value"], 0.7)
if __name__ == "__main__": unittest.main()
