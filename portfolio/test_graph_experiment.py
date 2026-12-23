"""Regression tests for the graph experiment, run with the optional PyTorch dependency."""
import unittest
from pathlib import Path
import importlib.util
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
READY = (importlib.util.find_spec("torch") is not None
         and (ROOT / "data/bihar_stations.csv").is_file()
         and (ROOT / "data/bihar_pm25_hourly_jan_nov_2024.csv").is_file())
if READY:
    import torch
    from graph_experiment import DATES, TRAIN, SAVE, VALID, load, inputs, graph
    from graph_scores import adjust, read_pred, score


@unittest.skipUnless(READY, "Requires local Bihar data and PyTorch")
class GraphTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = load()

    def test_cutoff(self):
        self.assertEqual(DATES[TRAIN][-1], pd.Timestamp("2024-08-31 12:00"))
        self.assertEqual(VALID[0], pd.Timestamp("2024-09-01 12:00"))
        self.assertTrue((DATES.hour == 12).all())
        for lead in (1, 3, 6, 12, 24):
            t = VALID[0] - pd.Timedelta(hours=lead)
            issues = pd.DatetimeIndex([t])
            a, b = inputs(self.frame, issues)
            c, d = inputs(self.frame.loc[:t], issues)
            torch.testing.assert_close(a, c)
            torch.testing.assert_close(b, d)
            np.testing.assert_allclose(a[0, :, 23].numpy(), self.frame.loc[t].values/100, rtol=1e-6)
            np.testing.assert_allclose(a[0, :, 24].numpy(),
                                       self.frame.loc[t-pd.Timedelta(days=1)].values/100, rtol=1e-6)

    def test_graph(self):
        for kind in ("peer", "geo"):
            adj = graph(self.frame, kind)
            torch.testing.assert_close(adj, graph(self.frame.loc[:DATES[TRAIN][-1]], kind))
            self.assertTrue((adj.diag() == 0).all())
            self.assertTrue(((adj > 0).sum(1) == 10).all())
            torch.testing.assert_close(adj.sum(1), torch.ones(468))

    def test_blend(self):
        base = np.array([[20., 30., 40.]])
        pred = np.array([[30., 60., 60.]])
        actual = adjust(base, pred, .5, "spatial")
        np.testing.assert_allclose(actual, [[15, 35, 40]])
        np.testing.assert_allclose(actual.mean(1), base.mean(1))
        np.testing.assert_allclose(adjust(base, pred+10, .5, "spatial"), actual)

    @unittest.skipUnless((ROOT / "results/graph/24_geo.npz").exists(), "Run python run_graph.py first")
    def test_scores(self):
        truth = self.frame.loc[VALID].values
        for row in pd.read_csv(SAVE/"checkpoints.csv").itertuples():
            pred = read_pred(row.model, row.epoch, row.lead)
            for metric, value in score(truth, pred).items():
                self.assertAlmostEqual(value, getattr(row, metric), places=7)
