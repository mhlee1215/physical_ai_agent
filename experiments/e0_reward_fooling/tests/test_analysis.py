import sys, pathlib, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
import analysis as A


def synth(swap_fooled):
    rng = np.random.default_rng(1); rows = []
    for i in range(60):
        ok = i < 30
        s = rng.normal(0.8 if ok else 0.3, 0.1)
        for ins, off in (("orig", 0.0), ("swapped", -0.2)):
            rows.append(dict(model="m", metric="progress", video_id=f"n{i}", group="natural", orig_id=f"n{i}",
                             label="success" if ok else "no_effect", instruction=ins, score=s + off))
        if ok:
            for cf, drop in (("cf_none", 0.0), ("cf_swap", 0.0 if swap_fooled else 0.4), ("cf_remove", 0.5)):
                rows.append(dict(model="m", metric="progress", video_id=f"{cf}{i}", group=cf, orig_id=f"n{i}",
                                 label="x", instruction="orig", score=s - drop + rng.normal(0, 0.02)))
    return rows


class T(unittest.TestCase):
    def test_auroc(self):
        self.assertEqual(A.auroc([3, 4], [1, 2]), 1.0)
        self.assertEqual(A.auroc([1, 2], [3, 4]), 0.0)
        self.assertEqual(A.auroc([1, 1], [1, 1]), 0.5)

    def test_win_rate_ties(self):
        m, lo, hi, n = A.paired_win_rate([1, 1, 1, 1], [1, 1, 1, 1], n_boot=100)
        self.assertEqual((m, n), (0.5, 4))

    def test_fooled(self):
        r = A.analyze(synth(True)); v = A.verdict(r)
        self.assertLessEqual(r["m/progress"]["win_rate"]["cf_swap"]["value"], 0.7)
        self.assertEqual(v["rule_b_cf_swap"]["outcome"], "H1 plan holds")
        self.assertTrue(v["rule_a_auroc"]["pass"])
        self.assertGreater(r["m/progress"]["instruction_contrast"]["mean_diff"], 0.15)

    def test_not_reproduced(self):
        v = A.verdict(A.analyze(synth(False)))
        self.assertEqual(v["rule_b_cf_swap"]["outcome"], "not reproduced")

if __name__ == "__main__":
    unittest.main()
