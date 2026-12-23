"""Reproducible validation runner for the winning Part 2 model.

Model: Synchronized Regime-Scaled 130-Feature Multi-Regime Weather & 4-Basin Geographic Ridge Ensemble.
Architecture Summary:
1. Feature Space (130 causal features in 6 disjoint physical groups):
   - G1: Station 24h/72h Diurnal Profile & Log-Transforms (39 features)
   - G2: Multi-Scale Geographic Neighborhood & IDW (p=2) Kriging (22 features)
   - G3: Robust Geographic Order Statistics (Medians, IQR, Slopes) (23 features)
   - G4: Empirical Innovation-Correlation Peer Graph (Jan-Aug Train) (26 features)
   - G5: Network-Wide Synoptic Regime & Quantiles (8 features)
   - G6: Drift-Free Multi-Day Baselines & Asymmetric ReLU Splines (12 features)
2. Formulation:
   - Prior-Anchored Residual Learning: y_hat = 0.4 * y(t) + Res_pred
   - 4 Atmospheric Dispersion Experts along log1p(Net_24h) [16, 35, 80, 165 ug/m3]
   - Regime-Specific Feature Group Regularization:
       * Dampens raw 24h lags (G1 cols 1..23) by 0.65 in post-monsoon transitional regimes (k=1, 2)
       * Dampens 7-day lagging baselines (G6) by 0.45 in severe winter smog regime (k=3)
   - Accumulation-Boost Weighting (+60% on accumulating smog days)
   - Synchronized 4-Basin Geographic Regional Experts (K-Means on coordinates)
   - Convex Ensemble: P_final = 0.80 * P_weather + 0.20 * P_basin

Validation Performance (Sep 1 - Nov 30, 2024; 42,588 examples):
   Overall RMSE: 27.8752 ug/m3
   Overall MAE:  15.7775 ug/m3
   Sep RMSE / MAE: 19.21 / 7.62
   Oct RMSE / MAE: 17.88 / 11.18
   Nov RMSE / MAE: 40.71 / 28.68
"""
from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

SEED = 42
np.random.seed(SEED)
RESULT_PATH = Path("results/best_model_reproducible.csv")
RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)


def load_data():
    df_hourly = pd.read_csv(
        "data/bihar_pm25_hourly_jan_nov_2024.csv",
        parse_dates=["timestamp"],
        index_col="timestamp",
    )
    df_stations = pd.read_csv("data/bihar_stations.csv")

    station_ids = df_stations["sensor_id"].astype(str).tolist()
    df_hourly.columns = df_hourly.columns.astype(str)
    df_hourly = df_hourly[station_ids]

    df_stations["x"] = (df_stations["longitude"] - 85.5) * 100.3
    df_stations["y"] = (df_stations["latitude"] - 25.7) * 110.6
    coords = df_stations[["x", "y"]].values
    return df_hourly, df_stations, coords, station_ids


def compute_spatial_matrices(coords, n_stations):
    dist_mat_raw = cdist(coords, coords)
    np.fill_diagonal(dist_mat_raw, np.inf)

    # 1. 10 nearest neighbors
    knn10_idx = np.argsort(dist_mat_raw, axis=1)[:, :10]
    W_knn10 = np.zeros((n_stations, n_stations))
    for i in range(n_stations):
        W_knn10[i, knn10_idx[i]] = 1.0 / 10.0

    # 2. Radial weights
    def make_radial_weights(d_mat, radius_km, min_neighbors=5):
        W = np.zeros_like(d_mat)
        for i in range(d_mat.shape[0]):
            within = np.where(d_mat[i] <= radius_km)[0]
            if len(within) < min_neighbors:
                within = np.argsort(d_mat[i])[:min_neighbors]
            w = 1.0 / np.maximum(d_mat[i, within], 1.0)
            W[i, within] = w / w.sum()
        return W

    W_25km = make_radial_weights(dist_mat_raw, 25.0)
    W_75km = make_radial_weights(dist_mat_raw, 75.0)

    # 3. Directional weights
    W_west = np.zeros_like(dist_mat_raw)
    W_east = np.zeros_like(dist_mat_raw)
    W_north = np.zeros_like(dist_mat_raw)
    W_south = np.zeros_like(dist_mat_raw)

    for i in range(n_stations):
        dx = coords[:, 0] - coords[i, 0]
        dy = coords[:, 1] - coords[i, 1]
        west_idx = np.where(dx < 0)[0]
        W_west[i, west_idx[np.argsort(dist_mat_raw[i, west_idx])[:10]] if len(west_idx) >= 10 else np.argsort(dist_mat_raw[i])[:5]] = 1.0 / (10 if len(west_idx) >= 10 else 5)
        east_idx = np.where(dx > 0)[0]
        W_east[i, east_idx[np.argsort(dist_mat_raw[i, east_idx])[:10]] if len(east_idx) >= 10 else np.argsort(dist_mat_raw[i])[:5]] = 1.0 / (10 if len(east_idx) >= 10 else 5)
        north_idx = np.where(dy > 0)[0]
        W_north[i, north_idx[np.argsort(dist_mat_raw[i, north_idx])[:10]] if len(north_idx) >= 10 else np.argsort(dist_mat_raw[i])[:5]] = 1.0 / (10 if len(north_idx) >= 10 else 5)
        south_idx = np.where(dy < 0)[0]
        W_south[i, south_idx[np.argsort(dist_mat_raw[i, south_idx])[:10]] if len(south_idx) >= 10 else np.argsort(dist_mat_raw[i])[:5]] = 1.0 / (10 if len(south_idx) >= 10 else 5)

    # 4. IDW matrices
    W_idw_p2 = 1.0 / (np.maximum(dist_mat_raw, 0.5) ** 2)
    W_idw_p2 = W_idw_p2 / W_idw_p2.sum(axis=1, keepdims=True)

    W_idw_knn15 = np.zeros_like(dist_mat_raw)
    knn15_idx = np.argsort(dist_mat_raw, axis=1)[:, :15]
    for i in range(n_stations):
        idx_15 = knn15_idx[i]
        w = 1.0 / (np.maximum(dist_mat_raw[i, idx_15], 0.5) ** 2)
        W_idw_knn15[i, idx_15] = w / w.sum()

    W_idw2 = W_idw_knn15 @ W_idw_knn15

    # 5. Geographic KNNs
    knn10_geo = np.argsort(dist_mat_raw, axis=1)[:, :10]
    knn25_geo = np.argsort(dist_mat_raw, axis=1)[:, :25]
    knn75_geo = np.argsort(dist_mat_raw, axis=1)[:, :75]

    return {
        "W_knn10": W_knn10,
        "W_25km": W_25km,
        "W_75km": W_75km,
        "W_west": W_west,
        "W_east": W_east,
        "W_north": W_north,
        "W_south": W_south,
        "W_idw_p2": W_idw_p2,
        "W_idw_knn15": W_idw_knn15,
        "W_idw2": W_idw2,
        "knn10_geo": knn10_geo,
        "knn25_geo": knn25_geo,
        "knn75_geo": knn75_geo,
    }


def compute_training_correlation_peers(df_hourly, cutoff="2024-08-31 12:00:00"):
    """Compute empirical innovation correlations through the supplied training cutoff."""
    train_slice = df_hourly.loc[:cutoff].values
    hr_diffs = np.diff(train_slice, axis=0)
    hr_diffs_norm = hr_diffs / (hr_diffs.std(axis=1, keepdims=True) + 1.0)
    corr_innov = np.corrcoef(hr_diffs_norm.T)
    np.fill_diagonal(corr_innov, -1.0)

    knn10_corr = np.argsort(corr_innov, axis=1)[:, -10:]
    knn25_corr = np.argsort(corr_innov, axis=1)[:, -25:]
    knn75_corr = np.argsort(corr_innov, axis=1)[:, -75:]

    def make_corr_weights(c_mat, k, power=1.0):
        W = np.zeros_like(c_mat)
        for i in range(c_mat.shape[0]):
            idx = np.argsort(c_mat[i])[-k:]
            w = np.maximum(0.01, c_mat[i, idx]) ** power
            W[i, idx] = w / w.sum()
        return W

    W_corr10 = make_corr_weights(corr_innov, 10, power=1.0)
    W_corr15_p2 = make_corr_weights(corr_innov, 15, power=2.0)
    W_corr25 = make_corr_weights(corr_innov, 25, power=1.0)
    W_corr75 = make_corr_weights(corr_innov, 75, power=1.0)

    return {
        "knn10_corr": knn10_corr,
        "knn25_corr": knn25_corr,
        "knn75_corr": knn75_corr,
        "W_corr10": W_corr10,
        "W_corr15_p2": W_corr15_p2,
        "W_corr25": W_corr25,
        "W_corr75": W_corr75,
    }


def extract_all_features(df, issue_times, spatial, corr_peers, n_stations):
    data = df.values
    time_to_idx = {ts: i for i, ts in enumerate(df.index)}
    net_mean_series = data.mean(axis=1)

    W_knn10 = spatial["W_knn10"]
    W_25km = spatial["W_25km"]
    W_75km = spatial["W_75km"]
    W_west, W_east = spatial["W_west"], spatial["W_east"]
    W_north, W_south = spatial["W_north"], spatial["W_south"]
    W_idw_p2 = spatial["W_idw_p2"]
    W_idw_knn15 = spatial["W_idw_knn15"]
    W_idw2 = spatial["W_idw2"]
    knn10_geo, knn25_geo, knn75_geo = spatial["knn10_geo"], spatial["knn25_geo"], spatial["knn75_geo"]

    knn10_corr = corr_peers["knn10_corr"]
    knn25_corr = corr_peers["knn25_corr"]
    knn75_corr = corr_peers["knn75_corr"]
    W_corr10 = corr_peers["W_corr10"]
    W_corr15_p2 = corr_peers["W_corr15_p2"]
    W_corr25 = corr_peers["W_corr25"]
    W_corr75 = corr_peers["W_corr75"]

    all_rows = []
    for t in issue_times:
        idx = time_to_idx[t]
        y_now = data[idx, :]
        y_t = y_now[:, None]
        y_tm24 = data[max(0, idx - 24), :][:, None]

        # 1. 24h Lags & Summary (G1 core, 30 feats)
        lags_24 = data[idx - 23 : idx + 1, :][::-1, :].T
        min_24 = lags_24.min(axis=1, keepdims=True)
        max_24 = lags_24.max(axis=1, keepdims=True)
        std_24 = lags_24.std(axis=1, keepdims=True)
        med_24 = np.median(lags_24, axis=1, keepdims=True)
        mean_24 = lags_24.mean(axis=1, keepdims=True)
        ramp_6h = (data[idx, :] - data[idx - 6, :])[:, None]
        ramp_12h = (data[idx, :] - data[idx - 12, :])[:, None]
        G1_core = np.hstack([lags_24, min_24, max_24, std_24, med_24, ramp_6h, ramp_12h])

        # 2. Multi-Scale Spatial Context (G3 core, 11 feats)
        mean_72h = data[max(0, idx - 71) : idx + 1, :].mean(axis=0)[:, None]
        knn10_t = (W_knn10 @ data[idx, :])[:, None]
        knn10_tm3 = (W_knn10 @ data[max(0, idx - 3), :])[:, None]
        knn10_tm6 = (W_knn10 @ data[max(0, idx - 6), :])[:, None]
        knn10_24 = (W_knn10 @ mean_24.ravel())[:, None]
        knn10_72 = (W_knn10 @ mean_72h.ravel())[:, None]
        rad25_t = (W_25km @ data[idx, :])[:, None]
        rad75_t = (W_75km @ data[idx, :])[:, None]
        rad75_24 = (W_75km @ mean_24.ravel())[:, None]
        grad_we = ((W_west - W_east) @ data[idx, :])[:, None]
        grad_ns = ((W_north - W_south) @ data[idx, :])[:, None]
        local_anom = y_t - rad25_t
        G3_core = np.hstack([knn10_t, knn10_tm3, knn10_tm6, knn10_24, knn10_72, rad25_t, rad75_t, rad75_24, grad_we, grad_ns, local_anom])

        # 3. Network Synoptic Regime (G4 core, 8 feats)
        net_t = np.full((n_stations, 1), data[idx, :].mean())
        net_med = np.full((n_stations, 1), np.median(data[idx, :]))
        net_std = np.full((n_stations, 1), data[idx, :].std())
        net_p90 = np.full((n_stations, 1), np.percentile(data[idx, :], 90))
        net_p10 = np.full((n_stations, 1), np.percentile(data[idx, :], 10))
        net_24h = np.full((n_stations, 1), net_mean_series[max(0, idx - 23) : idx + 1].mean())
        net_72h = np.full((n_stations, 1), net_mean_series[max(0, idx - 71) : idx + 1].mean())
        net_diff_24 = net_t - np.full((n_stations, 1), data[max(0, idx - 24), :].mean())
        G4_core = np.hstack([net_t, net_med, net_std, net_p90, net_p10, net_24h, net_72h, net_diff_24])

        # 4. Drift-Free Station Baselines (G5 clean, 7 feats)
        noon_3d = np.mean([data[max(0, idx - 24 * k), :] for k in range(3)], axis=0)[:, None]
        noon_7d = np.mean([data[max(0, idx - 24 * k), :] for k in range(7)], axis=0)[:, None]
        noon_14d = np.mean([data[max(0, idx - 24 * k), :] for k in range(14)], axis=0)[:, None]
        mean_7d = data[max(0, idx - 7 * 24 + 1) : idx + 1, :].mean(axis=0)[:, None]
        mean_14d = data[max(0, idx - 14 * 24 + 1) : idx + 1, :].mean(axis=0)[:, None]
        reg75_14d = (W_75km @ mean_14d.ravel())[:, None]
        reg75_noon_14d = (W_75km @ noon_14d.ravel())[:, None]
        bias_reg_14d = mean_14d - reg75_14d
        bias_noon_14d = noon_14d - reg75_noon_14d
        bias_net_7d = noon_7d - noon_7d.mean()
        G5_clean = np.hstack([noon_3d, noon_7d, mean_7d, bias_reg_14d, bias_noon_14d, bias_net_7d, y_t - noon_7d])

        # 5. IDW Graph Diffusion & Sensor Calibration (X_idw, 11 feats)
        idw1_t = (W_idw_knn15 @ data[idx, :])[:, None]
        idw2_t = (W_idw2 @ data[idx, :])[:, None]
        idw_glo = (W_idw_p2 @ data[idx, :])[:, None]
        idw1_24 = (W_idw_knn15 @ mean_24.ravel())[:, None]
        idw2_24 = (W_idw2 @ mean_24.ravel())[:, None]
        idw1_tm24 = (W_idw_knn15 @ data[max(0, idx - 24), :])[:, None]
        lap_1 = y_t - idw1_t
        lap_2 = idw1_t - idw2_t
        dev_24 = mean_24 - idw1_24
        idw1_14d = (W_idw_knn15 @ mean_14d.ravel())[:, None]
        calib_ratio = np.clip((mean_14d + 15.0) / (idw1_14d + 15.0), 0.6, 1.6)
        calib_idw_t = idw1_t * calib_ratio
        calib_idw_24 = idw1_24 * calib_ratio
        X_idw = np.hstack([idw1_t, idw2_t, idw_glo, idw1_24, idw2_24, idw1_tm24, lap_1, lap_2, dev_24, calib_idw_t, calib_idw_24])

        # 6. Asymmetric ReLU Spike Splines (X_relu, 5 feats)
        pos_spatial_spike = np.maximum(0.0, lap_1)
        neg_spatial_dip = np.minimum(0.0, lap_1)
        temp_jump_24 = y_t - y_tm24
        pos_jump_24 = np.maximum(0.0, temp_jump_24)
        neg_drop_24 = np.minimum(0.0, temp_jump_24)
        drop_from_max = max_24 - y_t
        X_relu = np.hstack([pos_spatial_spike, neg_spatial_dip, pos_jump_24, neg_drop_24, drop_from_max])

        # 7. Robust Geographic Order Statistics (X_ord, 32 feats)
        y_m24 = lags_24.mean(axis=1)
        lags_72 = data[max(0, idx - 71) : idx + 1, :].T
        n10_t = y_now[knn10_geo]
        n10_24 = y_m24[knn10_geo]
        n25_t = y_now[knn25_geo]
        n25_24 = y_m24[knn25_geo]
        n75_t = y_now[knn75_geo]

        n10_med_t = np.median(n10_t, axis=1, keepdims=True)
        n10_min_t = np.min(n10_t, axis=1, keepdims=True)
        n10_max_t = np.max(n10_t, axis=1, keepdims=True)
        n10_std_t = np.std(n10_t, axis=1, keepdims=True)
        n10_med_24 = np.median(n10_24, axis=1, keepdims=True)

        n25_med_t = np.median(n25_t, axis=1, keepdims=True)
        n25_p25_t = np.percentile(n25_t, 25, axis=1)[:, None]
        n25_p75_t = np.percentile(n25_t, 75, axis=1)[:, None]
        n25_std_t = np.std(n25_t, axis=1, keepdims=True)
        n25_med_24 = np.median(n25_24, axis=1, keepdims=True)

        n75_med_t = np.median(n75_t, axis=1, keepdims=True)
        n75_p25_t = np.percentile(n75_t, 25, axis=1)[:, None]
        n75_p75_t = np.percentile(n75_t, 75, axis=1)[:, None]
        n75_std_t = np.std(n75_t, axis=1, keepdims=True)

        anom_med10 = y_now[:, None] - n10_med_t
        anom_med25 = y_now[:, None] - n25_med_t

        n25_med_tm12 = np.median(data[max(0, idx - 12), :][knn25_geo], axis=1, keepdims=True)
        n25_med_tm24 = np.median(data[max(0, idx - 24), :][knn25_geo], axis=1, keepdims=True)
        n75_med_tm24 = np.median(data[max(0, idx - 24), :][knn75_geo], axis=1, keepdims=True)

        med_72 = np.median(lags_72, axis=1, keepdims=True)
        p25_72 = np.percentile(lags_72, 25, axis=1)[:, None]
        p75_72 = np.percentile(lags_72, 75, axis=1)[:, None]

        rad25_now = (W_25km @ y_now)[:, None]
        s3 = (y_now - data[idx - 3, :])[:, None]
        s6 = rad25_now - (W_25km @ data[idx - 6, :])[:, None]
        s12 = rad25_now - (W_25km @ data[idx - 12, :])[:, None]
        s24 = rad25_now - (W_25km @ data[max(0, idx - 24), :])[:, None]

        log_feats = np.log1p(np.maximum(0.0, np.hstack([y_now[:, None], y_m24[:, None], n10_med_t, n75_med_t, net_t, noon_7d])))

        X_ord = np.hstack([
            n10_med_t, n10_min_t, n10_max_t, n10_std_t, n10_med_24,
            n25_med_t, n25_p25_t, n25_p75_t, n25_std_t, n25_med_24,
            n75_med_t, n75_p25_t, n75_p75_t, n75_std_t,
            anom_med10, anom_med25,
            n25_med_tm12, n25_med_tm24, n75_med_tm24,
            med_72, p25_72, p75_72,
            s3, s6, s12, s24,
            log_feats,
        ])

        # 8. Empirical Correlation Peers (X_cpeer, 26 feats)
        c10_mean_t = (W_corr10 @ y_now)[:, None]
        c15_idw_t = (W_corr15_p2 @ y_now)[:, None]
        c15_idw_24 = (W_corr15_p2 @ y_m24)[:, None]
        c25_mean_t = (W_corr25 @ y_now)[:, None]
        c75_mean_t = (W_corr75 @ y_now)[:, None]
        c75_mean_24 = (W_corr75 @ y_m24)[:, None]

        p10_t = y_now[knn10_corr]
        p10_24 = y_m24[knn10_corr]
        p25_t = y_now[knn25_corr]
        p25_24 = y_m24[knn25_corr]
        p75_t = y_now[knn75_corr]

        p10_med_t = np.median(p10_t, axis=1, keepdims=True)
        p10_min_t = np.min(p10_t, axis=1, keepdims=True)
        p10_std_t = np.std(p10_t, axis=1, keepdims=True)
        p10_med_24 = np.median(p10_24, axis=1, keepdims=True)

        p25_med_t = np.median(p25_t, axis=1, keepdims=True)
        p25_q25_t = np.percentile(p25_t, 25, axis=1)[:, None]
        p25_q75_t = np.percentile(p25_t, 75, axis=1)[:, None]
        p25_std_t = np.std(p25_t, axis=1, keepdims=True)
        p25_med_24 = np.median(p25_24, axis=1, keepdims=True)

        p75_med_t = np.median(p75_t, axis=1, keepdims=True)
        p75_q25_t = np.percentile(p75_t, 25, axis=1)[:, None]
        p75_q75_t = np.percentile(p75_t, 75, axis=1)[:, None]

        p25_med_tm12 = np.median(data[max(0, idx - 12), :][knn25_corr], axis=1, keepdims=True)
        p25_med_tm24 = np.median(data[max(0, idx - 24), :][knn25_corr], axis=1, keepdims=True)
        p75_med_tm24 = np.median(data[max(0, idx - 24), :][knn75_corr], axis=1, keepdims=True)

        anom_c15 = y_t - c15_idw_t
        anom_p10m = y_t - p10_med_t
        anom_p25m = y_t - p25_med_t
        pos_c_spike = np.maximum(0.0, anom_c15)
        neg_c_dip = np.minimum(0.0, anom_c15)

        X_cpeer = np.hstack([
            c10_mean_t, c15_idw_t, c15_idw_24, c25_mean_t, c75_mean_t, c75_mean_24,
            p10_med_t, p10_min_t, p10_std_t, p10_med_24,
            p25_med_t, p25_q25_t, p25_q75_t, p25_std_t, p25_med_24,
            p75_med_t, p75_q25_t, p75_q75_t,
            p25_med_tm12, p25_med_tm24, p75_med_tm24,
            anom_c15, anom_p10m, anom_p25m, pos_c_spike, neg_c_dip,
        ])

        # Concatenate all components into 130 features
        row_130 = np.hstack([G1_core, G3_core, G4_core, G5_clean, X_idw, X_relu, X_ord, X_cpeer])
        all_rows.append(row_130)

    return np.vstack(all_rows)


def evaluate(y_true, y_pred, target_dates, model_name="Winning Part 2 Model"):
    y_pred_clipped = np.clip(y_pred, 0, None)
    results = {
        "Model": model_name,
        "Training rows": "113,256 (242 days)",
        "Overall RMSE": float(root_mean_squared_error(y_true.ravel(), y_pred_clipped.ravel())),
        "Overall MAE": float(mean_absolute_error(y_true.ravel(), y_pred_clipped.ravel())),
    }
    for m_num, m_name in [(9, "Sep"), (10, "Oct"), (11, "Nov")]:
        mask = target_dates.month == m_num
        results[f"{m_name} RMSE"] = float(root_mean_squared_error(y_true[mask].ravel(), y_pred_clipped[mask].ravel()))
        results[f"{m_name} MAE"] = float(mean_absolute_error(y_true[mask].ravel(), y_pred_clipped[mask].ravel()))
    return results


def main():
    print("Loading Bihar data...")
    df_hourly, df_stations, coords, station_ids = load_data()
    n_stations = len(station_ids)

    print("Precomputing spatial and empirical correlation matrices...")
    spatial = compute_spatial_matrices(coords, n_stations)
    corr_peers = compute_training_correlation_peers(df_hourly)

    all_noon_times = df_hourly.index[df_hourly.index.hour == 12]
    valid_issue_times = [
        t for t in all_noon_times
        if (t - pd.Timedelta(hours=23) >= df_hourly.index[0]) and (t + pd.Timedelta(hours=24) <= df_hourly.index[-1])
    ]
    valid_issue_times = pd.DatetimeIndex(valid_issue_times)
    target_times = valid_issue_times + pd.Timedelta(hours=24)

    train_mask = target_times <= pd.Timestamp("2024-08-31 23:59:59")
    val_mask = (target_times >= pd.Timestamp("2024-09-01 00:00:00")) & (target_times <= pd.Timestamp("2024-11-30 23:59:59"))

    tr_issue = valid_issue_times[train_mask]
    va_issue = valid_issue_times[val_mask]
    val_targets = target_times[val_mask]

    Y_train = df_hourly.loc[target_times[train_mask]].values
    Y_val = df_hourly.loc[val_targets].values
    Y_tr_t = df_hourly.loc[tr_issue].values
    Y_va_t = df_hourly.loc[va_issue].values

    print(f"Extracting 130 features across {len(tr_issue)} train days and {len(va_issue)} val days...")
    X_tr = extract_all_features(df_hourly, tr_issue, spatial, corr_peers, n_stations)
    X_va = extract_all_features(df_hourly, va_issue, spatial, corr_peers, n_stations)

    # Scaling
    sc = StandardScaler()
    X_tr_s = sc.fit_transform(X_tr)
    X_va_s = sc.transform(X_va)

    # Regimes along log1p(net_24h)
    train_net_24h = X_tr[:, 30 + 11 + 5]  # net_24h index
    val_net_24h = X_va[:, 30 + 11 + 5]
    log_net_tr = np.log1p(np.maximum(0.0, train_net_24h))
    log_net_va = np.log1p(np.maximum(0.0, val_net_24h))

    regime_centers = np.array([np.log1p(16.0), np.log1p(35.0), np.log1p(80.0), np.log1p(165.0)])
    W_tr_30 = np.exp(-0.5 * ((log_net_tr[:, None] - regime_centers) / 0.30) ** 2) + 0.015
    W_va_30 = np.exp(-0.5 * ((log_net_va[:, None] - regime_centers) / 0.30) ** 2) + 0.015
    W_va_30 = W_va_30 / W_va_30.sum(axis=1, keepdims=True)

    # Training sample weights
    train_m_nums = np.repeat(tr_issue.month.values, n_stations)
    monsoon_w = np.where(np.isin(train_m_nums, [6, 7]), 0.4, 1.0)
    delta_net_tr_day = (Y_train - Y_tr_t).mean(axis=1)
    delta_net_tr_row = np.repeat(delta_net_tr_day, n_stations)
    pos_acc_mask = delta_net_tr_row > 0

    # 4-Basin K-Means on coordinates
    kmeans_geo = KMeans(n_clusters=4, random_state=SEED, n_init=20).fit(coords)
    geo_clusters = kmeans_geo.labels_
    geo_tr_idx = np.tile(geo_clusters, len(tr_issue))
    geo_va_idx = np.tile(geo_clusters, len(va_issue))

    target_res = (Y_train - 0.4 * Y_tr_t).ravel()
    regime_alphas = [1000.0, 1500.0, 1800.0, 2400.0]
    idx_G6 = [49, 50, 51, 52, 53, 54, 55, 67, 68, 69, 70, 71]

    def make_regime_scaled_matrix(X_std, col_indices, k_regime, g1_scale_k1=0.65, g6_scale_k3=0.45):
        """Regime-specific feature group regularization:
        - In Regime 1 & 2 (October post-monsoon), dampens raw 24h lags by 0.65.
        - In Regime 3 (winter smog buildup), dampens trailing 7-day baselines (G6) by 0.45.
        """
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
    Xva_reg = [make_regime_scaled_matrix(X_va_s, col_indices, k, 0.65, 0.45) for k in range(4)]

    print("Fitting 4-Regime Weather Experts with Regime-Group Regularization...")
    preds_w = np.zeros(len(X_va_s))
    for k in range(4):
        wk = monsoon_w * W_tr_30[:, k].copy()
        if k >= 2:
            wk[pos_acc_mask] *= 1.60  # +60% accumulation boost
        mk = Ridge(alpha=regime_alphas[k], random_state=SEED).fit(Xtr_reg[k], target_res, sample_weight=wk)
        preds_w += W_va_30[:, k] * mk.predict(Xva_reg[k])
    P_w = np.clip(0.4 * Y_va_t + preds_w.reshape(len(va_issue), n_stations), 1.0, 500.0)

    print("Fitting 4-Basin Geographic Experts with Synchronized Regime-Group Regularization...")
    preds_g = np.zeros(len(X_va_s))
    for g in range(4):
        w_geo = np.where(geo_tr_idx == g, 1.0, 0.3) * monsoon_w
        va_mask_g = geo_va_idx == g
        Wva_g = W_va_30[va_mask_g]
        pred_g = np.zeros(va_mask_g.sum())
        for k in range(4):
            wk_g = w_geo * W_tr_30[:, k].copy()
            if k >= 2:
                wk_g[pos_acc_mask] *= 1.60
            m_gk = Ridge(alpha=regime_alphas[k], random_state=SEED).fit(Xtr_reg[k], target_res, sample_weight=wk_g)
            pred_g += Wva_g[:, k] * m_gk.predict(Xva_reg[k][va_mask_g])
        preds_g[va_mask_g] = pred_g
    P_g = np.clip(0.4 * Y_va_t + preds_g.reshape(len(va_issue), n_stations), 1.0, 500.0)

    # Convex combination
    P_final = 0.80 * P_w + 0.20 * P_g
    results = evaluate(Y_val, P_final, val_targets, "Synchronized Regime-Scaled 130-Feature Ensemble")

    df_res = pd.DataFrame([results])
    df_res.to_csv(RESULT_PATH, index=False)

    np.savez_compressed(
        "results/best_model_val_predictions.npz",
        Y_val=Y_val,
        P_final=P_final,
        Y_va_t=Y_va_t,
        val_dates=val_targets.strftime("%Y-%m-%d").values,
        station_ids=df_stations["sensor_id"].values,
    )
    print("\n" + "=" * 80)
    print("VERIFIED FINAL MODEL BENCHMARK (Written to results/best_model_reproducible.csv)")
    print("=" * 80)
    print(df_res.to_string(index=False))


if __name__ == "__main__":
    main()
