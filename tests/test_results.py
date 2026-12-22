"""Check the research snapshot without loading any ML packages."""
import csv
import json
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / "results" / f"{name}.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.reader(f))


class SnapshotTests(unittest.TestCase):
    def test_dashboard_data(self):
        html = (ROOT / "docs/index.html").read_text(encoding="utf-8")
        data, _ = json.JSONDecoder().raw_decode(html.split("const data=", 1)[1])
        for name in ("models", "thresholds", "uncertainty", "ablation"):
            self.assertEqual(data[name], rows(name))

    def test_f1(self):
        for model, accuracy, precision, recall, f1, roc, pr in rows("models")[1:]:
            p, r = float(precision), float(recall)
            self.assertAlmostEqual(2*p*r/(p+r), float(f1), delta=0.0002, msg=model)

    def test_selected_model(self):
        best = max(rows("models")[1:], key=lambda row: float(row[4]))
        self.assertEqual(best[2:5], rows("thresholds")[1][2:5])
        self.assertEqual(best[-2:][::-1], rows("thresholds")[1][-2:])

    def test_graph_gain(self):
        scores = dict(rows("ablation")[1:])
        gain = float(scores["Base + Graph features"]) - float(scores["Base features only"])
        self.assertAlmostEqual(gain, 0.2893)

    def test_pipeline_syntax(self):
        src = ROOT / "research/pipeline.py"
        compile(src.read_bytes(), str(src), "exec")
