import contextlib
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

from vietbinoculars.data import DATA, check_alignment, integrity, read
from vietbinoculars.metrics import CUTS, auc, classify, paired
from vietbinoculars.replay import replay


class Metrics(unittest.TestCase):
    def test_roc(self):
        self.assertEqual(auc([0, 1], [0.9, 0.1]), 1)
        self.assertEqual(auc([0, 1], [0.5, 0.5]), 0.5)
        self.assertEqual(auc([0, 1], [0.1, 0.9]), 0)
        with self.assertRaises(ValueError):
            auc([0, 1], [math.nan, 0.8])

    def test_confusion(self):
        self.assertEqual(classify([0, 0], [0, 0])["macro_f1"], 1)
        self.assertAlmostEqual(classify([0, 1], [0, 0])["macro_f1"], 1 / 3)
        self.assertEqual(paired([0, 1], [0, 1], [0, 1])["p_value"], 1)
        self.assertEqual(paired([0] * 4, [0] * 4, [1] * 4)["chi2"], 2.25)

    def test_alignment(self):
        rows = [dict(pair=i, source_id="x", label=0) for i in (0, 1)]
        with self.assertRaises(ValueError):
            check_alignment(rows, rows[::-1])


class Study(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        integrity()
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.out = Path(tmp.name)
        with contextlib.redirect_stdout(io.StringIO()):
            replay(cls.out)

    def rows(self, filename):
        return read(self.out / (filename + ".csv"))

    def rounded(self, filename, fields):
        return [
            tuple(round(float(r[k]), 3) for k in fields.split())
            for r in self.rows(filename)
        ]

    def test_lengths(self):
        data = self.rows("table1_lengths")
        self.assertEqual(sum(int(r["n"]) for r in data), 136868)
        self.assertEqual(
            [round(float(r["mean"]), 1) for r in data],
            [466, 575.8, 487.8, 627.4, 499.8, 592, 478, 575.3, 478, 531.8],
        )

    def test_calibration(self):
        cuts = [float(r["roc_threshold"]) for r in self.rows("calibration")]
        self.assertEqual(cuts[:2], [CUTS["youden"], CUTS["closest"]])
        self.assertEqual(round(cuts[2], 4), CUTS["low_fpr"])
        self.assertEqual(
            [int(r["tp"]) for r in self.rows("table2_in_domain")],
            [38937, 39232, 18696, 18162, 18284, 9232],
        )
        rows = self.rows("strict_finite_only")
        self.assertEqual([int(r["ties"]) for r in rows[:6]], [2, 5, 0, 0, 1, 0])
        self.assertEqual(int(rows[3]["n"]), 38257)

    def test_transfer(self):
        data = self.rows("table3_out_of_domain")
        self.assertEqual(
            [(int(r["tp"]), int(r["fp"])) for r in data],
            [
                (7207, 161),
                (7211, 229),
                (6298, 3),
                (369, 1),
                (369, 1),
                (330, 0),
                (369, 0),
                (369, 0),
                (248, 0),
            ],
        )
        self.assertTrue(all(float(r["chi2"]) > 10.828 for r in data))
        self.assertAlmostEqual(float(data[0]["ci_low"]), 0.9859, places=4)
        self.assertEqual(
            self.rounded("table7_ablation", "pho falcon qwen"),
            [(0.999, 0.784, 0.969), (1, 0.789, 1), (1, 0.761, 0.994)],
        )

    def test_decoding(self):
        self.assertEqual(len(self.rows("decoding_grid")), 96)
        self.assertEqual(
            self.rounded(
                "table4_decoding", "reference auc_mean auc_min f1_mean f1_min"
            ),
            [
                (1, 0.837, 0.145, 0.587, 0),
                (0.761, 0.576, 0.319, 0.001, 0),
                (0.952, 0.837, 0.135, 0.626, 0.005),
                (0.851, 0.865, 0.521, 0.220, 0),
                (1, 0.997, 0.951, 0.962, 0.570),
                (0.789, 0.811, 0.660, 0.001, 0),
            ],
        )

    def test_rewriting(self):
        rows = self.rows("table5_rewriting")
        self.assertEqual([int(r["pairs"]) for r in rows], [369] * 16 + [367] * 8)
        self.assertEqual(
            [round(float(r["auc"]), 3) for r in rows],
            [
                1,
                0.929,
                0.876,
                0.919,
                0.761,
                0.683,
                0.686,
                0.679,
                0.952,
                0.907,
                0.906,
                0.915,
                0.851,
                0.925,
                0.970,
                0.910,
                1,
                1,
                0.999,
                0.998,
                0.788,
                0.753,
                0.798,
                0.716,
            ],
        )

    def test_comparisons(self):
        values = self.rows("figure5_auc")
        self.assertEqual(sum(r["source"] == "reported" for r in values), 21)
        self.assertEqual(
            [
                round(float(r["auc"]), 3)
                for r in values
                if r["source"] == "archived scores"
            ],
            [0.867, 0.670, 0.880, 0.146, 0.508, 0.443],
        )
        texts = [
            json.loads(x)
            for x in (DATA / "capybara.jsonl").read_text(encoding="utf-8").splitlines()
        ]
        self.assertEqual(len({r["model"] for r in texts}), 21)
        self.assertEqual(
            [r["model"] for r in texts],
            [r["model"] for r in read(DATA / "capybara.csv")],
        )
        self.assertEqual(
            [int(r["detected"]) for r in self.rows("capybara_rates")],
            [1, 3, 3, 7, 15, 17, 9],
        )

    def test_rewriting_prompts(self):
        templates = read(DATA / "rewriting_prompts.csv")
        expected = [f"P{i}" for i in range(1, 7)] + [f"H{i}" for i in range(1, 4)]
        self.assertEqual([r["template"] for r in templates], expected)
        for row in templates:
            for lang in ("vietnamese", "english"):
                self.assertEqual(row[lang].count("{}"), 1)

    def test_latency(self):
        row = self.rows("runtime_summary")[0]
        self.assertEqual(int(row["n"]), 180)
        self.assertAlmostEqual(float(row["mean_ms"]), 61.50, places=2)
        self.assertAlmostEqual(float(row["tokens_per_second"]), 7793.58, places=2)
