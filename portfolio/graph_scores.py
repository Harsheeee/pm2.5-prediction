"""Score saved validation predictions. No fitting or deployment."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from graph_experiment import SAVE, VALID, load
from neural import OUT, ROOT, IDS, XY, scores


def adjust(base, candidate, weight, mode):
    delta = candidate - base
    if mode == "spatial":
        delta = delta - delta.mean(axis=1, keepdims=True)
    elif mode == "state":
        delta = delta.mean(axis=1, keepdims=True)
    elif mode != "raw":
        raise ValueError(mode)
    return (base + weight * delta).clip(1, 500)


def score(y, p):
    assert p.shape == y.shape == (91, 468) and np.isfinite(p).all()
    e = p - y
    result = {}
    for m, rows in [("overall", e), ("Sep", e[:30]), ("Oct", e[30:61]), ("Nov", e[61:])]:
        result[m+"_rmse"], result[m+"_mae"] = scores(rows)
    return result


def audit(y, p, ref):
    rng = np.random.default_rng(42)
    idx = (rng.integers(91, size=(5000, 13, 1)) + np.arange(7)).reshape(5000, 91) % 91
    errors = ((p - y)**2).mean(1)
    original = ((ref - y)**2).mean(1)
    diff = np.sqrt(errors[idx].mean(1)) - np.sqrt(original[idx].mean(1))
    lo, hi = np.quantile(diff, [.025, .975])
    return dict(delta=np.sqrt(errors.mean())-np.sqrt(original.mean()),
                lower=lo, upper=hi, days_won=int((errors < original).sum()))


def read_pred(name, epoch, lead=24):
    with np.load(SAVE / f"{lead}_{name}.npz") as a:
        np.testing.assert_array_equal(a["ids"], IDS)
        np.testing.assert_array_equal(a["dates"], VALID.strftime("%Y-%m-%d"))
        return a[f"epoch_{epoch}"]


def maps(y, predictions):
    grid = pd.read_csv(ROOT / "data/bihar_grid_005deg.csv")
    distance = cdist(grid[["longitude", "latitude"]].values * [100.3, 110.6], XY)
    exact = distance < 1e-10
    w = np.where(exact, 1, distance)**-2
    w[exact.any(1)] = exact[exact.any(1)]
    w /= w.sum(axis=1, keepdims=True)
    truth = y @ w.T
    rows = []
    for name, p in predictions.items():
        field = p @ w.T
        for d, a, b in zip(VALID, field, truth):
            rows.append((name, d, scores(a-b)[0], np.corrcoef(a, b)[0, 1]))
    df = pd.DataFrame(rows, columns=["method", "date", "map_rmse", "r"])
    df.to_csv(SAVE/"daily_maps.csv", index=False)
    print(df.groupby("method")[["map_rmse", "r"]].mean())


def main():
    y = load().loc[VALID].values
    with np.load(OUT / "frozen.npz") as a:
        np.testing.assert_array_equal(a["Y_val"], y)
        baseline = a["P_final"]
    base3 = np.load(SAVE / "ensemble3.npy")
    old = pd.read_csv(OUT/"comparison.csv")
    for lead, p in [(3, base3), (24, baseline)]:
        expected = old[(old["Lead (hours)"]==lead) & (old.Method=="Ensemble")]
        np.testing.assert_allclose(scores(y-p), expected[["Overall RMSE","Overall MAE"]].values[0])
    all_runs = pd.concat([pd.read_csv(f, dtype={"seed": str})
                          for f in sorted(SAVE.glob("[0-9]*_*.csv"))], ignore_index=True)
    avg = all_runs[all_runs.seed == "mean"]
    avg.to_csv(SAVE/"checkpoints.csv", index=False)
    rows = []
    predictions = {"ensemble": baseline}
    for r in avg[avg.lead==24].itertuples():
        p = read_pred(r.model, r.epoch)
        np.testing.assert_allclose(scores(y-p), [r.overall_rmse, r.overall_mae])
        predictions[f"{r.model}_{r.epoch}"] = p
    with np.load(OUT / "mlp.npz") as mlp:
        np.testing.assert_array_equal(mlp["ids"], IDS)
        np.testing.assert_array_equal(mlp["dates"], VALID.strftime("%Y-%m-%d"))
        predictions["mlp"] = mlp["prediction"]
    # Equal-weight combination probes whether the two models add complementary detail.
    predictions["geo8_mlp"] = (predictions["geo_8"] + predictions["mlp"]) / 2
    for name, p in predictions.items():
        for mode in ("raw", "spatial", "state"):
            for weight in (.1, .2, .3, .5, 1.):
                q = adjust(baseline, p, weight, mode)
                rows.append(dict(model=name, mode=mode, weight=weight, **score(y, q)))
    blends = pd.DataFrame(rows)
    blends.to_csv(SAVE/"blends.csv", index=False)
    best = blends[~blends.model.str.contains("-")].nsmallest(1, "overall_rmse").iloc[0]
    print("Best", best.to_dict())
    winners = {"ensemble": baseline}
    audit_rows = []
    for name in ["geo_8", "mlp", "tcn_geo_2", "geo8_mlp", best.model]:
        row = blends[blends.model==name].nsmallest(1, "overall_rmse").iloc[0]
        winners[name] = adjust(baseline, predictions[name], row.weight, row["mode"])
    winners["no_graph_summary"] = adjust(baseline, (predictions["geo-summary_8"] + predictions["mlp"]) / 2, .5, "spatial")
    winners["both_reduced"] = adjust(baseline, (predictions["geo-summary_8"] + np.load(SAVE/"mlp_reduced.npy")) / 2, .5, "spatial")
    np.savez_compressed(SAVE/"reduced24.npz", prediction=winners["both_reduced"], ids=np.array(IDS), dates=VALID.strftime("%Y-%m-%d").to_numpy(dtype=str))
    for name, p in winners.items():
        audit_rows.append(dict(model=name, **score(y, p), **audit(y, p, baseline)))
    g3 = read_pred("geo", 4, 3)
    audit_rows.append(dict(model="geo_4_3h", **score(y, g3), **audit(y, g3, base3)))
    pd.DataFrame(audit_rows).to_csv(SAVE/"audit.csv", index=False)
    maps(y, winners)


if __name__ == "__main__":
    main()
