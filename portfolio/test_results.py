"""Data-free checks for published scores."""
import csv
import math
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parent


def rows(path):
    with (ROOT / "results" / path).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


class PublishedResultsTests(unittest.TestCase):
    def test_monthly_scores_pool_to_overall(self):
        months = {"Sep": 30, "Oct": 31, "Nov": 30}
        for path in ("graph/audit.csv", "graph/checkpoints.csv", "graph/leads.csv"):
            records = rows(path)
            self.assertTrue(records)
            for row in records:
                with self.subTest(path=path, model=row.get("model", row.get("method"))):
                    mse = sum(n * float(row[m + "_rmse"])**2 for m, n in months.items()) / 91
                    mae = sum(n * float(row[m + "_mae"]) for m, n in months.items()) / 91
                    self.assertAlmostEqual(math.sqrt(mse), float(row["overall_rmse"]))
                    self.assertAlmostEqual(mae, float(row["overall_mae"]))

    def test_reference_scores_and_coverage(self):
        comparison = rows("comparison.csv")
        leads = {"1", "3", "6", "12", "24"}
        self.assertEqual(len(comparison), 20)
        expected = {"Persistence", "Ridge", "Ensemble", "Neural"}
        self.assertEqual({(r["Lead (hours)"], r["Method"]) for r in comparison},
                         {(lead, model) for lead in leads for model in expected})
        audit = {r["model"]: r for r in rows("graph/audit.csv")}
        for metric in ("RMSE", "MAE"):
            baseline = next(r for r in comparison if r["Method"] == "Ensemble"
                            and r["Lead (hours)"] == "24")
            self.assertAlmostEqual(float(baseline["Overall " + metric]),
                                   float(audit["ensemble"]["overall_" + metric.lower()]))


if __name__ == "__main__":
    unittest.main()
