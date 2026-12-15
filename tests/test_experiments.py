import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
import numpy as np
import torch

from har.experiments import Job, jobs, run_job, uci_split
from har.features import extract
from har.transforms import INVARIANT, center_crop, derive, n_channels, rotate_np
from har.models import build
from scripts.cv_confirm import summarize
from scripts.statistics_analysis import report, paired, aggregate


def fixture():
    rng = np.random.default_rng(7)
    d = {}
    for part, n, offset in (("tr", 12, 0), ("te", 3, 12)):
        x = rng.normal(size=(6 * n, 128, 9)).astype("float32") * 0.1
        x[:, :, 6:9] += x[:, :, :3] + [0, 0, 1]
        d["X" + part] = x
        d["F" + part] = rng.normal(size=(6 * n, 561))
        d["y" + part] = np.tile(np.arange(6), n)
        d["s" + part] = np.repeat(np.arange(n) + offset, 6)
    return d


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.d = fixture()

    def test_shapes(self):
        x = self.d["Xte"]
        for length in [32, 64, 96, 128]:
            a = center_crop(x, length)
            np.testing.assert_equal(a[:, 0], x[:, (128 - length) // 2])
            for spec, c in INVARIANT.items():
                v = derive(torch.from_numpy(a), spec)
                self.assertEqual(v.shape, (18, length, c))
                self.assertEqual(extract(a, spec).shape, (18, c * 18))
                y = derive(torch.from_numpy(rotate_np(a, 131, 7)), spec)
                torch.testing.assert_close(v, y, rtol=2e-5, atol=3e-5)
            for name, spec in (("CNN", "INV"), ("MLP", "BGT")):
                model = build(name, n_channels(spec), length=length)
                self.assertEqual(model(derive(torch.from_numpy(a), spec)).shape, (18, 6))
        with self.assertRaises(ValueError):
            center_crop(x, 129)

    def test_splits(self):
        d = uci_split(self.d, "validation")
        self.assertFalse(np.intersect1d(d["str"], d["ste"]).size)
        self.assertFalse(np.intersect1d(self.d["ste"], d["ste"]).size)

    def test_stats(self):
        a = summarize([[0.1, 0.3], [0.2, 0.4], [0.3, 0.5]])
        self.assertAlmostEqual(a["fold_sd"], 0.1)
        np.testing.assert_allclose(paired(np.ones(6), np.zeros(6), np.repeat([1, 2, 3], 2)), [100] * 3)
        self.assertAlmostEqual(paired(np.array([1, 0, 0]), np.zeros(3), np.array([1, 2, 2]))[0], 50)

    def test_pipeline(self):
        self.assertEqual(len(list(jobs("all"))), len(set(jobs("all"))))
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            configs = [
                Job("SVM", "BGT", "none", 32),
                Job("CNN", "INV", "none", 64),
                Job("SVM561", "561", "none"),
                Job("CNN", "BGT", "rot30"),
            ]

            def run(j):
                run_job(j, self.d, root, device="cpu", epochs=2, repeats=1, timing=3)

            for j in configs:
                run(j)
            path = root / "test" / (configs[0].key + ".json")
            t = path.stat().st_mtime_ns
            run(configs[0])
            self.assertEqual(t, path.stat().st_mtime_ns)
            self.assertEqual(len(aggregate(root)[0]), 4)
            report(root)
            self.assertTrue((root / "report_test" / "summary.md").exists())
            with self.assertRaises(ValueError):
                aggregate(root, stage="all")
            z = path.with_suffix(".npz")
            with np.load(z) as f:
                arr = dict(f)
            arr["p_0"][:] = 8
            np.savez(z, **arr)
            with self.assertRaises(ValueError):
                aggregate(root)


if __name__ == "__main__":
    unittest.main()
