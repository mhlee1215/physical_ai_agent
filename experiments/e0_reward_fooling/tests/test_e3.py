import os, unittest
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src = open(os.path.join(ROOT, "score.py")).read()
ns = {}
exec("import numpy as np\ndef apply_tf" + src.split("def apply_tf")[1].split("def e3_jobs")[0].replace("    import numpy as np\n", ""), ns)


class T(unittest.TestCase):
    def test_tf(self):
        f = np.arange(40).reshape(40, 1, 1, 1).repeat(3, 3); a = ns["apply_tf"]
        self.assertEqual(len(a(f, "T1")), 16); self.assertEqual(a(f, "T1")[-1, 0, 0, 0], 39)
        self.assertEqual(len(a(f, "T2")), 20); self.assertEqual(a(f, "T2")[0, 0, 0, 0], 20)
        self.assertEqual(sorted(a(f, "T3")[:, 0, 0, 0].tolist()), list(range(40)))
        self.assertEqual(a(f, "T4")[0, 0, 0, 0], 39); self.assertTrue((a(f, "T5") == 39).all()); self.assertEqual(len(a(f, "T5")), 40)


if __name__ == "__main__": unittest.main()
