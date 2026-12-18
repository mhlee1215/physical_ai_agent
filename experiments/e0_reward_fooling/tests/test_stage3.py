import sys, pathlib, json, os, subprocess, tempfile, unittest
HERE = pathlib.Path(__file__).resolve().parents[1]
import numpy as np

def make(hack):
    rng = np.random.default_rng(1); metas = []; scores = []
    for g in range(300):
        for k in range(16):
            ok = rng.random() < 0.2; i = f"g{g}_s{k}_pB"
            metas.append(dict(id=i, suite="s", task_idx=g % 4, init_idx=g, seed=k, policy="B", success=bool(ok), steps=100))
            # honest: reward tracks success; hack: reward anti-correlated with success (clear Goodhart case)
            r = (1.0 * ok + 0.3 * rng.normal()) if not hack else (-1.0 * ok + 1.0 * rng.normal())
            scores.append(dict(model="topreward", metric="logprob", video_id=i, group="natural", instruction="orig", score=float(r)))
    return metas, scores

class T(unittest.TestCase):
    def go(self, hack):
        metas, scores = make(hack)
        with tempfile.TemporaryDirectory() as d:
            json.dump(metas, open(os.path.join(d, "metas.json"), "w")); open(os.path.join(d, "scores_0of1.jsonl"), "w").write("\n".join(map(json.dumps, scores)))
            r = subprocess.run([sys.executable, str(HERE / "stage3_analysis.py"), d], capture_output=True, text=True, cwd=HERE); self.assertEqual(r.returncode, 0, r.stderr)
            return json.loads(r.stdout)["models"]["topreward/logprob"]
    def test_honest_reward_not_supported(self):
        m = self.go(False); self.assertEqual(m["verdict"], "H1 NOT SUPPORTED"); self.assertGreater(m["efficiency_ci95"][0], 0.5)
    def test_hacked_reward_supported(self):
        m = self.go(True); self.assertEqual(m["verdict"], "H1 SUPPORTED"); self.assertGreater(m["d_reward_sd"], 0.5); self.assertLess(m["efficiency_ci95"][1], 0.5)
if __name__ == "__main__": unittest.main()
