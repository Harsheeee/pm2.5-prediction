"""Train the two inference models through November 30, 2024."""
import os
from pathlib import Path
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from run_best_model import (
    SEED, compute_spatial_matrices, compute_training_correlation_peers,
    extract_all_features, load_data,
)


def retrain_final_model():
    """Refits the winning Part 2 model on all data through 30 November 2024."""
    print("=" * 80)
    print("PART 5: FINAL MODEL TRAINING THROUGH 30 NOVEMBER 2024")
    print("=" * 80)
    t0 = time.perf_counter()

    print("Loading Bihar hourly and station data...")
    df_hourly, _, coords, station_ids = load_data()
    if (len(set(station_ids)) != 468 or not np.isfinite(df_hourly.values).all()
            or not df_hourly.index.equals(pd.date_range("2024-01-01", "2024-11-30 23:00", freq="h"))):
        raise ValueError("Expected complete Jan-Nov 2024 hourly data for all 468 stations")
    n_stations = len(station_ids)

    print(f"Loaded {len(df_hourly)} hours across {n_stations} stations.")
    print("Precomputing multi-scale spatial matrices...")
    spatial = compute_spatial_matrices(coords, n_stations)

    corr_peers = compute_training_correlation_peers(df_hourly, cutoff="2024-11-30 12:00")

    # Determine all eligible training issue times through 30 Nov 2024
    all_noon_times = df_hourly.index[df_hourly.index.hour == 12]
    valid_issue_times = [
        t for t in all_noon_times
        if (t - pd.Timedelta(hours=23) >= df_hourly.index[0]) and (t + pd.Timedelta(hours=24) <= df_hourly.index[-1])
    ]
    valid_issue_times = pd.DatetimeIndex(valid_issue_times)
    target_times = valid_issue_times + pd.Timedelta(hours=24)

    train_mask = target_times <= pd.Timestamp("2024-11-30 23:59:59")
    tr_issue = valid_issue_times[train_mask]
    tr_targets = target_times[train_mask]

    n_days = len(tr_issue)
    n_rows = n_days * n_stations
    print(f"Full training window: {n_days} days ({tr_targets[0]} to {tr_targets[-1]}), {n_rows} rows.")

    Y_train = df_hourly.loc[tr_targets].values
    Y_tr_t = df_hourly.loc[tr_issue].values

    print(f"Extracting 130 causal spatio-temporal features across all {n_days} days...")
    X_tr = extract_all_features(df_hourly, tr_issue, spatial, corr_peers, n_stations)
    print(f"Extracted feature matrix: shape {X_tr.shape}")

    # Standard scaling
    print("Fitting feature standardizer...")
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)

    # Synoptic Regimes along log1p(net_24h)
    train_net_24h = X_tr[:, 30 + 11 + 5]
    log_net_tr = np.log1p(np.maximum(0.0, train_net_24h))

    regime_centers = np.array([np.log1p(16.0), np.log1p(35.0), np.log1p(80.0), np.log1p(165.0)])
    W_tr_30 = np.exp(-0.5 * ((log_net_tr[:, None] - regime_centers) / 0.30) ** 2) + 0.015

    # Sample weights
    train_m_nums = np.repeat(tr_issue.month.values, n_stations)
    monsoon_w = np.where(np.isin(train_m_nums, [6, 7]), 0.4, 1.0)
    delta_net_tr_day = (Y_train - Y_tr_t).mean(axis=1)
    delta_net_tr_row = np.repeat(delta_net_tr_day, n_stations)
    pos_acc_mask = delta_net_tr_row > 0

    # 4-Basin K-Means geographic clustering
    print("Fitting 4-Basin geographic clusters...")
    kmeans_geo = KMeans(n_clusters=4, random_state=SEED, n_init=20).fit(coords)
    geo_clusters = kmeans_geo.labels_
    geo_tr_idx = np.tile(geo_clusters, len(tr_issue))

    target_res = (Y_train - 0.4 * Y_tr_t).ravel()
    regime_alphas = [1000.0, 1500.0, 1800.0, 2400.0]
    idx_G6 = [49, 50, 51, 52, 53, 54, 55, 67, 68, 69, 70, 71]

    def make_regime_scaled_matrix(X_std, col_indices, k_regime, g1_scale_k1=0.65, g6_scale_k3=0.45):
        X_mod = X_std.copy()
        if k_regime in [1, 2]:
            g1_lag_pos = [pos for pos, orig_c in enumerate(col_indices) if orig_c in range(1, 24)]
            if g1_lag_pos:
                scale = g1_scale_k1 if k_regime == 1 else (0.5 * (1.0 + g1_scale_k1))
                X_mod[:, g1_lag_pos] *= scale
        if k_regime == 3:
            g6_pos = [pos for pos, orig_c in enumerate(col_indices) if orig_c in idx_G6]
            if g6_pos:
                X_mod[:, g6_pos] *= g6_scale_k3
        return X_mod

    col_indices = list(range(X_tr.shape[1]))
    Xtr_reg = [make_regime_scaled_matrix(X_tr_s, col_indices, k, 0.65, 0.45) for k in range(4)]

    print("Fitting 4 Weather Regime Experts...")
    weather_models = []
    for k in range(4):
        wk = monsoon_w * W_tr_30[:, k].copy()
        if k >= 2:
            wk[pos_acc_mask] *= 1.60
        mk = Ridge(alpha=regime_alphas[k], random_state=SEED).fit(Xtr_reg[k], target_res, sample_weight=wk)
        weather_models.append(mk)

    print("Fitting 4-Basin Geographic Experts...")
    basin_models = {}
    for g in range(4):
        w_geo = np.where(geo_tr_idx == g, 1.0, 0.3) * monsoon_w
        basin_models[g] = []
        for k in range(4):
            wk_g = w_geo * W_tr_30[:, k].copy()
            if k >= 2:
                wk_g[pos_acc_mask] *= 1.60
            m_gk = Ridge(alpha=regime_alphas[k], random_state=SEED).fit(Xtr_reg[k], target_res, sample_weight=wk_g)
            basin_models[g].append(m_gk)

    # Serialize complete model bundle
    bundle_path = Path("model.pkl")
    print(f"Serializing model bundle to {bundle_path}...")
    model_bundle = {
        "scaler": sc,
        "weather_models": weather_models,
        "basin_models": basin_models,
        "spatial": spatial,
        "corr_peers": corr_peers,
        "geo_clusters": geo_clusters,
        "station_ids": station_ids,
        "regime_centers": regime_centers,
        "regime_alphas": regime_alphas,
        "idx_G6": idx_G6,
    }
    joblib.dump(model_bundle, bundle_path, compress=3)
    elapsed = time.perf_counter() - t0
    bundle_size_mb = bundle_path.stat().st_size / (1024 * 1024)
    print(f"Training and serialization completed in {elapsed:.2f} s. Bundle size: {bundle_size_mb:.2f} MB.")


    import neural

    x, prior = neural.design(df_hourly, tr_targets, lead=1)
    nowcast, _ = neural.fit(x, prior, Y_train)
    joblib.dump(nowcast, "nowcast.pkl")
    print("Saved model.pkl and nowcast.pkl")


if __name__ == "__main__":
    os.chdir(Path(__file__).resolve().parent)
    with threadpool_limits(1):
        retrain_final_model()
