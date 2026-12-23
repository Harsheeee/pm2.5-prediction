"""CPU benchmark for Bihar. All fits are independent of the deployed estimators."""
import argparse

import numpy as np
import pandas as pd
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from neural import ROOT, OUT, IDS, NEAR, scores

DATES = pd.date_range("2024-01-03 12:00", "2024-11-30 12:00", freq="D")
TRAIN = DATES < "2024-09-01"
VALID = DATES[~TRAIN]
SEEDS = (42, 43, 44)
SAVE = OUT / "graph"
GROUPS = {"hourly": slice(0, 24), "daily": slice(24, 31), "summary": slice(31, 37)}


def load():
    df = pd.read_csv(ROOT / "data/bihar_pm25_hourly_jan_nov_2024.csv",
                     index_col=0, parse_dates=True)
    assert len(set(IDS)) == 468 and sorted(df.columns) == sorted(IDS)
    assert df.index.equals(pd.date_range("2024-01-01", "2024-11-30 23:00", freq="h"))
    assert np.isfinite(df.values).all() and TRAIN.sum() == 242 and len(VALID) == 91
    return df[IDS]


def inputs(frame, issues):
    pos = frame.index.get_indexer(issues)
    if (pos < 23).any():
        raise ValueError("Each issue needs 24 hours of readings")
    h = frame.values[pos[:, None] + np.arange(-23, 1)].transpose(0, 2, 1)
    lag = np.minimum(np.arange(1, 8), pos[:, None] // 24)
    daily = frame.values[pos[:, None] - lag * 24].transpose(0, 2, 1)
    now = h[:, :, -1]
    anchor = .4 * now + .6 * now[:, NEAR].mean(2)
    stats = np.stack([now, h[:, :, -4:].mean(2), h.mean(2),
                      h.std(2), h.min(2), h.max(2)], axis=-1)
    return tuple(torch.tensor(a / 100, dtype=torch.float32)
                 for a in (np.concatenate([h, daily, stats], axis=-1), anchor))


def graph(frame, kind):
    if kind == "geo":
        edges = NEAR
    elif kind == "peer":
        # Fit only on Jan-Aug hourly innovations.
        corr = np.corrcoef(np.diff(frame.loc[:"2024-08-31 12:00"].values, axis=0).T)
        np.fill_diagonal(corr, -np.inf)
        edges = np.argsort(-corr)[:, :10]
    else:
        raise ValueError(kind)
    assert not (edges == np.arange(len(IDS))[:, None]).any()
    return torch.zeros(len(IDS), len(IDS)).scatter_(1, torch.from_numpy(edges.copy()), .1)


class TemporalGraph(nn.Module):
    def __init__(self, temporal, adjacency):
        super().__init__()
        self.register_buffer("adj", adjacency)
        self.temporal = temporal
        if temporal:
            # Strided convolutions ending exactly at issue, 24 -> 8 -> 4 -> 2 -> 1.
            self.conv = nn.Sequential(nn.Conv1d(1, 8, 3, stride=3), nn.ReLU(),
                                      nn.Conv1d(8, 8, 2, stride=2), nn.ReLU(),
                                      nn.Conv1d(8, 8, 2, stride=2), nn.ReLU(),
                                      nn.Conv1d(8, 8, 2, stride=2))
        self.encode = nn.Sequential(nn.Linear(21 if temporal else 37, 24), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(48 if adjacency is not None else 24, 24),
                                  nn.ReLU(), nn.Linear(24, 1))

    def forward(self, x):
        if self.temporal:
            z = self.conv(x[..., :24].reshape(-1, 1, 24)).reshape(*x.shape[:2], 8)
            x = torch.cat([z, x[..., 24:]], -1)
        state = self.encode(x)
        if self.adj is not None:
            state = torch.cat([state, self.adj @ state], -1)
        return self.head(state).squeeze(-1)


def fit(x, anchor, train_y, temporal, adj, seed, centered=False, epochs=8):
    torch.manual_seed(seed)
    net = TemporalGraph(temporal, adj)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    n = len(train_y)
    residual = torch.tensor(train_y / 100, dtype=x.dtype) - anchor[:n]
    for epoch in range(1, epochs + 1):
        net.train()
        for i in torch.randperm(n).split(8):
            opt.zero_grad()
            error = net(x[i]) - residual[i]
            if centered:
                error = error - error.mean(dim=1, keepdim=True)
            loss = error.square().mean()
            loss.backward()
            opt.step()
        if epoch in (2, 4, 8):
            net.eval()
            with torch.no_grad():
                pred = torch.cat([net(batch) for batch in x.split(12)])
                if centered:
                    pred = pred - pred.mean(dim=1, keepdim=True)
                yield epoch, ((pred + anchor) * 100).clamp(1, 500).numpy().astype(float)


def metrics(pred, y):
    assert pred.shape == y.shape and np.isfinite(pred).all()
    err = pred - y
    result = {"train_rmse": scores(err[TRAIN])[0]}
    for name, mask in [("overall", ~TRAIN), ("Sep", DATES.month == 9),
                       ("Oct", DATES.month == 10), ("Nov", DATES.month == 11)]:
        result[name+"_rmse"], result[name+"_mae"] = scores(err[mask])
    return result


def run(lead, models):
    df = load()
    y = df.loc[DATES].values
    x, anchor = inputs(df, DATES - pd.Timedelta(hours=lead))
    if lead == 24:
        with np.load(OUT / "frozen.npz") as old:
            np.testing.assert_array_equal(old["station_ids"].astype(str), IDS)
            np.testing.assert_array_equal(old["Y_val"], y[~TRAIN])
    adj = {kind: graph(df, kind) for kind in ("geo", "peer")}
    SAVE.mkdir(exist_ok=True)
    for name in models:
        config, _, omit = name.partition("-")
        centered = config.startswith("spatial_")
        config = config.removeprefix("spatial_")
        temporal = config.startswith("tcn")
        kind = config.removeprefix("tcn").removeprefix("_")
        if config == "dense":
            kind = ""
        elif not temporal and kind not in adj:
            raise ValueError(config)
        data = x.clone()
        if omit:
            data[:, :, GROUPS[omit]] = 0
        rows, outputs = [], {}
        for seed in SEEDS:
            for epoch, p in fit(data, anchor, y[TRAIN], temporal, adj[kind] if kind else None, seed, centered):
                rows.append(dict(lead=lead, model=name, seed=seed, epoch=epoch, **metrics(p, y)))
                outputs.setdefault(epoch, []).append(p)
        for epoch, preds in outputs.items():
            avg = np.mean(preds, axis=0)
            row = dict(lead=lead, model=name, seed="mean", epoch=epoch, **metrics(avg, y))
            print(lead, name, epoch, round(row["overall_rmse"], 4), round(row["overall_mae"], 4), flush=True)
            rows.append(row)
        pd.DataFrame(rows).to_csv(SAVE / f"{lead}_{name}.csv", index=False)
        np.savez_compressed(SAVE / f"{lead}_{name}.npz", **{
            f"epoch_{e}": np.mean(ps, axis=0)[~TRAIN] for e, ps in outputs.items()},
            ids=np.array(IDS), dates=VALID.strftime("%Y-%m-%d").to_numpy(dtype=str))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lead", type=int, choices=(1, 3, 6, 12, 24), default=24)
    parser.add_argument("models", nargs="*", default=["geo", "peer", "tcn", "tcn_geo", "tcn_peer"])
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        run(args.lead, args.models)
