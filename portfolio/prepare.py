"""Build missing validation inputs from local data for a fresh checkout."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def prepare():
    os.chdir(ROOT)
    files = ["bihar_stations.csv", "bihar_pm25_hourly_jan_nov_2024.csv", "bihar_grid_005deg.csv"]
    missing = [name for name in files if not (ROOT / "data" / name).is_file()]
    if missing:
        raise SystemExit("See data/README.md. Missing local inputs: " + ", ".join(missing))

    import neural
    import run_best_model

    reference = pd.read_csv(OUT / "comparison.csv")
    target = reference[reference["Lead (hours)"] == 24].set_index("Method")

    def check(method, observed, predicted):
        expected = target.loc[method, ["Overall RMSE", "Overall MAE"]].to_numpy(float)
        np.testing.assert_allclose(neural.scores(predicted - observed), expected, atol=1e-6)

    frozen = OUT / "frozen.npz"
    if not frozen.exists():
        run_best_model.main()
        generated = OUT / "best_model_val_predictions.npz"
        with np.load(generated) as archive:
            check("Ensemble", archive["Y_val"], archive["P_final"])
        generated.rename(frozen)

    if not (OUT / "mlp.npz").exists():
        from graph_experiment import DATES, TRAIN, VALID, load
        frame = load()
        x, prior = neural.design(frame, DATES, 24)
        model, inputs = neural.fit(x, prior, frame.loc[DATES[TRAIN]].values)
        pred = neural.predict(model, inputs, prior)[~TRAIN]
        check("Neural", frame.loc[VALID].values, pred)
        np.savez_compressed(OUT / "mlp.npz", prediction=pred, ids=neural.IDS,
                            dates=VALID.strftime("%Y-%m-%d").to_numpy(dtype=str))


if __name__ == "__main__":
    with threadpool_limits(1):
        prepare()
