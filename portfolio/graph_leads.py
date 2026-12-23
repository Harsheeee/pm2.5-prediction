"""Rebuild the original models' validation predictions and score a fixed spatial blend."""
import os
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

import neural
from graph_experiment import SAVE, OUT, ROOT, VALID, TRAIN, DATES, load
from graph_scores import read_pred, adjust, audit, score


def main():
    os.chdir(ROOT)
    import part3
    df = load()
    y = df.loc[VALID].values
    data = pd.read_csv(OUT / "comparison.csv")
    rows = []
    for lead in [24, 3, 1, 6, 12]:
        if lead == 24:
            with np.load(OUT / "frozen.npz") as f:
                base = f["P_final"]
        else:
            base = part3.main(prediction_lead=lead)
            np.save(SAVE / f"ensemble{lead}.npy", base)
        x, prior = neural.design(df, DATES, lead)
        model, x = neural.fit(x, prior, df.loc[DATES[TRAIN]].values)
        mlp = neural.predict(model, x, prior)[~TRAIN]
        for method, prediction in [("Ensemble", base), ("Neural", mlp)]:
            expected = data[(data["Lead (hours)"]==lead) & (data.Method==method)]
            np.testing.assert_allclose(neural.scores(prediction-y),
                                       expected[["Overall RMSE","Overall MAE"]].values[0])
        if lead == 24:
            np.testing.assert_allclose(mlp, np.load(OUT/"mlp.npz")["prediction"])
        graph = read_pred("geo", 8, lead)
        blend = adjust(base, (graph + mlp) / 2, .5, "spatial")
        np.savez_compressed(SAVE / f"hybrid{lead}.npz", mlp=mlp, prediction=blend,
                            dates=VALID.strftime("%Y-%m-%d").to_numpy(dtype=str), ids=neural.IDS)
        for name, pred in [("hybrid", blend), ("geo", graph),
                           ("without_graph", adjust(base, mlp, .25, "spatial")),
                           ("without_mlp", adjust(base, graph, .25, "spatial")),
                           ("raw_mix", adjust(base, (graph+mlp)/2, .5, "raw"))]:
            rows.append(dict(lead=lead, method=name, **score(y, pred), **audit(y, pred, base)))
        print("Fixed blend", lead, neural.scores(blend-y), flush=True)
    pd.DataFrame(rows).to_csv(SAVE/"leads.csv",index=False)


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
