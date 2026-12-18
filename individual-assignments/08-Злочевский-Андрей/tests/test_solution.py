"""Инварианты исследования; в окружении со sklearn также сравниваем backends."""
import importlib.util
import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from solution import (load_data, split_indices, compare_protocols, run_study,
                      numerical_example, toy_geometry, METHODS)


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = run_study("reference")

    def test_stratified_split(self):
        X, y = load_data()
        tr, te = split_indices(y)
        self.assertEqual((len(tr), len(te)), (133, 45))
        self.assertFalse(np.intersect1d(tr, te).size)
        self.assertTrue(np.array_equal(te, split_indices(y)[1]))
        self.assertEqual(np.bincount(y[te]).tolist(), [15, 18, 12])

    def test_numeric_mechanism(self):
        example = numerical_example("reference")
        self.assertAlmostEqual(example["clean_mean"], 2)
        self.assertAlmostEqual(example["leaky_mean"], 26.5)
        self.assertAlmostEqual(example["clean_scale"], np.sqrt(2 / 3))
        np.testing.assert_allclose(example["clean_train_z"], [-np.sqrt(1.5), 0, np.sqrt(1.5)])
        self.assertNotEqual(example["clean_train_z"], example["leaky_train_z"])

    def test_neighbor_flip(self):
        rows = toy_geometry("reference")
        self.assertEqual([r["predicted_class"] for r in rows], [0, 0, 0, 1])
        self.assertEqual(rows[0]["distances"], rows[2]["distances"])

    def test_manual_pipeline_equivalence(self):
        self.assertEqual(self.result["main_metrics"][METHODS[1]],
                         self.result["main_metrics"][METHODS[2]])
        self.assertEqual(self.result["n_samples_seen"], [178, 133, 133])

    def test_holdout_independence(self):
        for row in self.result["stress"]:
            self.assertEqual(row["changed_clean"], 0)
            self.assertEqual(row["train_shift_clean"], 0)
        self.assertGreater(self.result["stress"][-1]["train_shift_leaky"], 0)
        self.assertGreater(self.result["stress"][-1]["changed_leaky"], 0)

    def test_repeated_splits(self):
        self.assertEqual(len(self.result["repeats"]), 30)
        for row in self.result["repeats"]:
            self.assertEqual(row["metrics"][METHODS[1]], row["metrics"][METHODS[2]])
        gap = self.result["gap_pp"]
        self.assertEqual(gap["positive"] + gap["zero"] + gap["negative"], 30)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn недоступен")
    def test_sklearn_against_reference(self):
        X, y = load_data()
        tr, te = split_indices(y)
        correct = compare_protocols(X, y, tr, te, "sklearn")
        reference = compare_protocols(X, y, tr, te, "reference")
        for actual, expected in zip(correct["scalers"], reference["scalers"]):
            np.testing.assert_allclose(actual.mean_, expected.mean_)
            np.testing.assert_allclose(actual.scale_, expected.scale_)
        for actual, expected in zip(correct["predictions"], reference["predictions"]):
            np.testing.assert_array_equal(actual, expected)
        actual = run_study("sklearn")
        for row_a, row_b in zip(actual["repeats"], self.result["repeats"]):
            for method in METHODS:
                np.testing.assert_allclose(list(row_a["metrics"][method].values()),
                                           list(row_b["metrics"][method].values()))
        for row_a, row_b in zip(actual["stress"], self.result["stress"]):
            np.testing.assert_allclose([row_a["scale_leaky"], row_a["scale_clean"]],
                                       [row_b["scale_leaky"], row_b["scale_clean"]])
            self.assertEqual(row_a["changed_leaky"], row_b["changed_leaky"])
            self.assertEqual(row_a["changed_clean"], 0)


if __name__ == "__main__":
    unittest.main()
