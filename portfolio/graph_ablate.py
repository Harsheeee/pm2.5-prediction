"""Controlled changes to the neural inputs of the fixed 24-hour blend."""
import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

import neural
from graph_experiment import (OUT, SAVE, DATES, TRAIN, SEEDS, GROUPS, inputs,
                              graph, fit, load)
from graph_scores import adjust, audit, read_pred, score


def main():
    frame = load()
    y = frame.loc[DATES].values
    base = np.load(OUT/"frozen.npz")["P_final"]
    mlp = np.load(OUT/"mlp.npz")["prediction"]
    geo = read_pred("geo", 8)
    full = adjust(base, (mlp + geo) / 2, .5, "spatial")
    rows = []

    def record(name, g=geo, m=mlp):
        p = adjust(base, (m + g) / 2, .5, "spatial")
        rows.append(dict(change=name, **score(y[~TRAIN], p), **audit(y[~TRAIN], p, full)))

    record("full")
    for group in GROUPS:
        record("mask_graph_"+group, g=read_pred("geo-"+group, 8))
    record("replace_graph_with_dense", g=read_pred("dense", 8))
    record("replace_graph_with_tcn_geo", g=read_pred("tcn_geo", 8))
    x, prior = neural.design(frame, DATES, 24)
    for group in neural.GROUPS:
        model, features = neural.fit(x, prior, y[TRAIN], group)
        record("remove_mlp_"+group, m=neural.predict(model, features, prior)[~TRAIN])
        if group == "four_hour_blocks":
            np.save(SAVE/"mlp_reduced.npy", neural.predict(model, features, prior)[~TRAIN])
            record("both_reduced", g=read_pred("geo-summary", 8),
                   m=neural.predict(model, features, prior)[~TRAIN])
    x, anchor = inputs(frame, DATES - pd.Timedelta(hours=24))
    adj = graph(frame, "geo")
    preds = []
    for seed in SEEDS:
        for epoch, p in fit(x, anchor, y[TRAIN], False, adj, seed):
            if epoch == 8:
                preds.append(p[~TRAIN])
                record(f"graph_seed_{seed}", g=p[~TRAIN])
    np.testing.assert_allclose(np.mean(preds, axis=0), geo)
    pd.DataFrame(rows).to_csv(SAVE/"ablation.csv", index=False)


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(1):
        main()
