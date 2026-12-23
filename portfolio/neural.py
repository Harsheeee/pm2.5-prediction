"""Shared station-level residual network for Bihar noon forecasts."""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.neural_network import MLPRegressor
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
STATIONS = pd.read_csv(ROOT / "data/bihar_stations.csv", dtype={"sensor_id": str})
IDS = STATIONS.sensor_id.tolist()
XY = STATIONS[["longitude", "latitude"]].values * [100.3, 110.6]
DIST = cdist(XY, XY)
np.fill_diagonal(DIST, np.inf)
NEAR = DIST.argsort()[:, :10]


def features(hours):
    """Input shape (issues, 24, stations), oldest to newest."""
    now = hours[:, -1]
    avg = hours.mean(1)
    recent = hours[:, -4:].mean(1)
    local = now[:, NEAR].mean(2)
    base = 0.4 * now + 0.6 * local
    cols = [now, recent, avg, hours.std(1), hours.min(1), hours.max(1),
            local, avg[:, NEAR].mean(2), now[:, NEAR].std(2)]
    for block in np.split(hours, 6, axis=1):
        cols.append(block.mean(1))
    for radius in (15, 60, 180, 1000):
        weights = np.exp(-DIST / radius)
        weights /= weights.sum(1, keepdims=True)
        for field in (now, recent, avg, hours[:, :6].mean(1)):
            cols.append(field @ weights.T)
    return np.stack(cols, axis=-1).reshape(-1, len(cols)) / 100, base


GROUPS = {"station": slice(0, 6), "neighbors": slice(6, 9),
          "four_hour_blocks": slice(9, 15), "regional": slice(15, 31),
          "prior_week": slice(31, 36)}
OUT = ROOT / "results"


def design(frame, targets, lead):
    issue = targets - pd.Timedelta(hours=lead)
    pos = frame.index.get_indexer(issue)
    assert (pos >= 23).all() and (targets.hour == 12).all()
    hours = frame.values[pos[:, None] + np.arange(-23, 1)]
    x, base = features(hours)
    # Repeat earliest available same-hour observation at the left boundary.
    days = np.minimum(np.arange(1, 8), pos[:, None] // 24)
    past = frame.values[pos[:, None] - days * 24]
    weekly = past.mean(1)
    history = np.stack([past[:, 0], past[:, :3].mean(1), weekly,
                        past.std(1), weekly[:, NEAR].mean(2)], axis=2)
    return np.c_[x, history.reshape(-1, 5) / 100], base


def fit(x, base, train_y, omit=None):
    if omit:
        x = np.delete(x, GROUPS[omit], axis=1)
    n = train_y.size
    residual = (train_y - base[:len(train_y)]).ravel() / 100
    net = MLPRegressor(hidden_layer_sizes=(48, 24), batch_size=1024,
                       learning_rate_init=0.002, random_state=42)
    for _ in range(5):
        net.partial_fit(x[:n], residual)
    return net, x


def predict(net, x, base):
    return (base + 100 * net.predict(x).reshape(base.shape)).clip(1, 500)


def scores(error):
    return np.mean(error**2)**0.5, np.abs(error).mean()


def run():
    frame = pd.read_csv(ROOT / "data/bihar_pm25_hourly_jan_nov_2024.csv",
                        index_col=0, parse_dates=True)
    assert len(set(IDS)) == 468 and sorted(frame.columns) == sorted(IDS)
    frame = frame[IDS]
    assert frame.index.equals(pd.date_range("2024-01-01", "2024-11-30 23:00", freq="h"))
    assert np.isfinite(frame.values).all()
    targets = pd.date_range("2024-01-03 12:00", "2024-11-30 12:00", freq="D")
    train = targets < pd.Timestamp("2024-09-01")
    dates = targets[~train]
    assert train.sum() == 242 and len(dates) == 91
    y = frame.loc[targets].values
    truth = y[~train]
    with np.load(OUT / "frozen.npz") as saved:
        np.testing.assert_array_equal(saved["station_ids"].astype(str), IDS)
        np.testing.assert_array_equal(saved["Y_val"], truth)
        np.testing.assert_array_equal(saved["Y_va_t"], frame.loc[dates - pd.Timedelta(days=1)])
        old = saved["P_final"]
    rows = []
    for lead in (24, 1, 3, 6, 12):
        x, base = design(frame, targets, lead)
        for omit in ([None, *GROUPS] if lead in (1, 24) else [None]):
            net, inputs = fit(x, base, y[train], omit)
            pred = predict(net, inputs, base)
            if lead == 1 and not omit:
                # Separate from the validation model and never used for scoring.
                refit, _ = fit(x, base, y)
                joblib.dump(refit, ROOT / "nowcast.pkl")

            error = pred[~train] - truth
            row = dict(lead=lead, removed=omit or "none",
                       train_rmse=scores(pred[train] - y[train])[0])
            for name, e in [("overall", error), ("Sep", error[dates.month == 9]),
                            ("Oct", error[dates.month == 10]), ("Nov", error[dates.month == 11])]:
                row[name+"_rmse"], row[name+"_mae"] = scores(e)
            rows.append(row)
            print(lead, omit, row["overall_rmse"], flush=True)
            if lead == 24 and not omit:
                candidate = pred[~train]
                np.savez_compressed(OUT / "mlp.npz", prediction=candidate,
                                    dates=dates.strftime("%Y-%m-%d").to_numpy(dtype=str), ids=IDS)
    table = pd.DataFrame(rows)
    table["delta_vs_full"] = table.overall_rmse - table.groupby("lead").overall_rmse.transform("first")
    table.to_csv(OUT / "neural.csv", index=False)
    # Paired circular block bootstrap keeps all stations on a day together.
    starts = np.random.default_rng(42).integers(len(dates), size=(5000, 13, 1))
    idx = ((starts + np.arange(7)) % len(dates)).reshape(5000, -1)
    def rmse_samples(p):
        return np.sqrt(((p - truth)**2).mean(1)[idx].mean(1))
    delta = rmse_samples(candidate) - rmse_samples(old)
    print("MLP minus original RMSE, 95% bootstrap interval", np.quantile(delta, [.025, .975]))
    return table


def nowcast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """At 11 IST estimate noon PM2.5 on the same date."""
    if issue_time != issue_time.normalize() + pd.Timedelta(hours=11):
        raise ValueError("Expected 11:00 IST")
    if len(history.columns) != 468 or set(history.columns) != set(IDS):
        raise ValueError("Expected 468 unique station IDs")
    times = pd.date_range(end=issue_time, periods=169, freq="h")
    frame = history.reindex(index=times, columns=IDS)
    if not frame.index.equals(times) or not np.isfinite(frame.values).all():
        raise ValueError("Expected a complete week of finite hourly readings")
    x, base = design(frame, pd.DatetimeIndex([issue_time + pd.Timedelta(hours=1)]), 1)
    net = joblib.load(ROOT / "nowcast.pkl")
    values = predict(net, x, base)[0]
    return pd.Series(values, index=IDS, name="pm25_nowcast").reindex(history.columns)


if __name__ == "__main__":
    with threadpool_limits(1):
        run()
