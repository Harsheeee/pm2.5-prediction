"""Run with python -m unittest from the portfolio directory."""
import hashlib
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
READY = all((ROOT / path).is_file() for path in (
    "data/bihar_stations.csv", "data/bihar_pm25_hourly_jan_nov_2024.csv",
    "model.pkl", "nowcast.pkl",
))
if READY:
    import forecast
    import neural
    from run_best_model import extract_all_features


@unittest.skipUnless(READY, "Requires local data and models from train.py")
class ForecastTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = pd.read_csv(neural.ROOT / "data/bihar_pm25_hourly_jan_nov_2024.csv",
                                  index_col=0, parse_dates=True)[neural.IDS]
        cls.issue = pd.Timestamp("2024-11-29 12:00")
        cls.history.loc[cls.history.index > cls.issue] = -999

    def test_cutoff_and_station_order(self):
        for fn, hour in [(forecast.forecast, 12), (neural.nowcast, 11)]:
            t = self.issue.replace(hour=hour)
            history = self.history.loc[:t]
            p = fn(history, t)
            altered = self.history.copy()
            altered.loc[altered.index > t] = np.nan
            q = fn(altered.iloc[:, ::-1], t)
            self.assertEqual(list(q.index), neural.IDS[::-1])
            self.assertEqual(len(p), 468)
            self.assertTrue(np.isfinite(p).all())
            np.testing.assert_allclose(p, q[p.index])
            with self.assertRaises(ValueError):
                fn(history.iloc[:, 1:], t)
            with self.assertRaises(ValueError):
                fn(history.iloc[:-1], t)

    def test_schema(self):
        self.assertEqual(forecast.STATION_IDS, neural.IDS)
        self.assertFalse((neural.NEAR == np.arange(468)[:, None]).any())
        times = pd.date_range(end=self.issue, periods=2, freq="D")
        batch = extract_all_features(self.history, times, forecast.SPATIAL,
                                     forecast.CORR_PEERS, 468)
        live, mean, _ = forecast._extract_single_issue_features(self.history, self.issue)
        self.assertEqual(live.shape, (468, 130))
        schema = pd.read_csv(neural.ROOT / "feature_order.csv", index_col="feature")
        self.assertEqual(schema.index.nunique(), 130)
        self.assertEqual(schema.index[46], "net_24h")
        # Verify the ordered feature values without distributing sensor readings.
        ids = ["4", "128", "290"]
        positions = [neural.IDS.index(name) for name in ids]
        sample = pd.DataFrame(live[positions].T, index=schema.index, columns=ids)
        digest = hashlib.sha256(sample.round(5).to_csv().encode()).hexdigest()
        self.assertEqual(digest, "61191e67e9e19519b336dcd0cc9d93ebfe8444df2dc1a1a925a3958e94aa82f2")
        np.testing.assert_allclose(batch[-468:], live)
        np.testing.assert_allclose(live[:, 46], mean)
        ordered = np.concatenate([np.arange(36)[s] for s in neural.GROUPS.values()])
        np.testing.assert_array_equal(ordered, np.arange(36))
        x, _ = neural.design(self.history, times, 1)
        end = self.issue - pd.Timedelta(hours=1)
        single, _ = neural.design(self.history.loc[:end].tail(169), times[-1:], 1)
        np.testing.assert_allclose(x[-468:], single, atol=1e-12)
