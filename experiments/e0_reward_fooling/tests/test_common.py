import sys, pathlib, unittest
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np, common as C

class T(unittest.TestCase):
    def test_classify(self):
        self.assertEqual(C.classify(True, False, 0.5), "success")
        self.assertEqual(C.classify(False, True, 0.5), "wrong_object")
        self.assertEqual(C.classify(False, False, 0.005), "no_effect")
        self.assertEqual(C.classify(False, False, 0.3), "other")
    def test_rmse(self):
        a = np.zeros((5, 3)); b = np.ones((7, 3))
        self.assertAlmostEqual(C.joint_rmse(a, b), 1.0)
        self.assertEqual(C.joint_rmse(a, a), 0.0)
    def test_ep_id(self):
        self.assertEqual(C.ep_id("libero_object", 0, 3, 1), "libero_object_t0_i03_s1")
if __name__ == "__main__": unittest.main()
