"""Reproducible evaluation runner for Part 3: Lead-Time Dynamics.

Evaluates 5 lead times (1h, 3h, 6h, 12h, 24h) for a fixed noon target (12:00 IST on Day d+1):
  - 1 hour:  Issue at 11:00 IST on Day d+1 (Nowcast)
  - 3 hours: Issue at 09:00 IST on Day d+1
  - 6 hours: Issue at 06:00 IST on Day d+1
  - 12 hours: Issue at 00:00 IST on Day d+1 (Midnight)
  - 24 hours: Issue at 12:00 IST on Day d (Day-ahead)

Methods evaluated per lead:
  1. Persistence Baseline: y_hat = y(issue_time)
  2. Part 1 Ridge Baseline: 29 features ending at issue_time, refitted per lead (alpha=1.0, raw unscaled)
  3. Part 2 Model: 130-feature Multi-Regime & 4-Basin Geographic Ridge Ensemble, refitted per lead

Outputs:
  - results/part3_lead_time_metrics.csv
  - results/part3_nowcast_vs_dayahead.csv
  - figures/part3_rmse_vs_lead_time.png
  - figures/part3_mae_vs_lead_time.png
  - figures/part3_diurnal_cycle_validation.png
"""
from pathlib import Path
import warnings
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from sklearn.cluster import KMeans
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.preprocessing import StandardScaler

from run_best_model import (
    SEED,
    compute_spatial_matrices,
    compute_training_correlation_peers,
    extract_all_features,
    load_data,
)

warnings.filterwarnings("ignore")

RESULTS_DIR = Path("results")
FIGURES_DIR = Path("figures")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

LEADS = [1, 3, 6, 12, 24]


def build_part1_features(df, issue_times, target_times_list, W_knn10, n_stations):
    """Build the official 29 features ending at issue_time."""
    data = df.values
    time_to_idx = {ts: i for i, ts in enumerate(df.index)}
    days_since_jan1 = (issue_times - pd.Timestamp("2024-01-01")).days.values
    sin_d = np.sin(2 * np.pi * days_since_jan1 / 365.0)
    cos_d = np.cos(2 * np.pi * days_since_jan1 / 365.0)

    X_list = []
    for day_i, t in enumerate(issue_times):
        idx = time_to_idx[t]
        lags_24 = data[idx - 23 : idx + 1, :][::-1, :].T  # (468, 24)
        knn_t = (W_knn10 @ data[idx, :])[:, None]
        mean_24_station = lags_24.mean(axis=1)
        knn_24 = (W_knn10 @ mean_24_station)[:, None]
        net_t = np.full((n_stations, 1), data[idx, :].mean())
        sin_feat = np.full((n_stations, 1), sin_d[day_i])
        cos_feat = np.full((n_stations, 1), cos_d[day_i])

        feats = np.hstack([lags_24, knn_t, knn_24, net_t, sin_feat, cos_feat])
        X_list.append(feats)
    return np.vstack(X_list)


def evaluate_slice(y_true, y_pred, target_dates, method_name, lead_hours):
    y_pred_clipped = np.clip(y_pred, 0, None)
    res = {
        "Lead (hours)": lead_hours,
        "Method": method_name,
        "Overall RMSE": float(root_mean_squared_error(y_true.ravel(), y_pred_clipped.ravel())),
        "Overall MAE": float(mean_absolute_error(y_true.ravel(), y_pred_clipped.ravel())),
    }
    for m_num, m_name in [(9, "Sep"), (10, "Oct"), (11, "Nov")]:
        mask = target_dates.month == m_num
        res[f"{m_name} RMSE"] = float(root_mean_squared_error(y_true[mask].ravel(), y_pred_clipped[mask].ravel()))
        res[f"{m_name} MAE"] = float(mean_absolute_error(y_true[mask].ravel(), y_pred_clipped[mask].ravel()))
    return res


def main(prediction_lead=None):
    """Optionally return a single validation matrix without writing plots or scores."""
    if prediction_lead is not None and prediction_lead not in LEADS:
        raise ValueError(prediction_lead)
    print("=" * 80)
    print("PART 3: LEAD-TIME DYNAMICS (1h, 3h, 6h, 12h, 24h)")
    print("=" * 80)
    print("Loading Bihar data and setting up geometry...")
    df_hourly, df_stations, coords, station_ids = load_data()
    n_stations = len(station_ids)

    spatial = compute_spatial_matrices(coords, n_stations)
    corr_peers = compute_training_correlation_peers(df_hourly)
    W_knn10 = spatial["W_knn10"]

    all_noon_times = df_hourly.index[df_hourly.index.hour == 12]
    valid_issue_times = [
        t for t in all_noon_times
        if (t - pd.Timedelta(hours=23) >= df_hourly.index[0]) and (t + pd.Timedelta(hours=24) <= df_hourly.index[-1])
    ]
    valid_issue_times = pd.DatetimeIndex(valid_issue_times)
    target_times = valid_issue_times + pd.Timedelta(hours=24)

    train_mask = target_times <= pd.Timestamp("2024-08-31 23:59:59")
    val_mask = (target_times >= pd.Timestamp("2024-09-01 00:00:00")) & (target_times <= pd.Timestamp("2024-11-30 23:59:59"))

    train_targets = target_times[train_mask]
    val_targets = target_times[val_mask]

    Y_train = df_hourly.loc[train_targets].values
    Y_val = df_hourly.loc[val_targets].values

    # K-Means geographic basins
    kmeans_geo = KMeans(n_clusters=4, random_state=SEED, n_init=20).fit(coords)
    geo_clusters = kmeans_geo.labels_
    geo_tr_idx = np.tile(geo_clusters, len(train_targets))
    geo_va_idx = np.tile(geo_clusters, len(val_targets))

    regime_alphas = [1000.0, 1500.0, 1800.0, 2400.0]
    regime_centers = np.array([np.log1p(16.0), np.log1p(35.0), np.log1p(80.0), np.log1p(165.0)])

    all_results = []
    plot_records = []

    print("\nEvaluating all 5 lead times across Persistence, Part 1 Ridge, and Part 2 Model...\n")

    for lead in LEADS if prediction_lead is None else [prediction_lead]:
        tr_issue = train_targets - pd.Timedelta(hours=lead)
        va_issue = val_targets - pd.Timedelta(hours=lead)

        Y_tr_t = df_hourly.loc[tr_issue].values
        Y_va_t = df_hourly.loc[va_issue].values

        # -------------------------------------------------------------
        # 1. Persistence Baseline
        # -------------------------------------------------------------
        P_persist = Y_va_t
        res_persist = evaluate_slice(Y_val, P_persist, val_targets, "Persistence Baseline", lead)
        all_results.append(res_persist)

        # -------------------------------------------------------------
        # 2. Part 1 Ridge Baseline (Refitted on 29 raw features)
        # -------------------------------------------------------------
        X_tr_p1 = build_part1_features(df_hourly, tr_issue, train_targets, W_knn10, n_stations)
        X_va_p1 = build_part1_features(df_hourly, va_issue, val_targets, W_knn10, n_stations)

        m_p1 = Ridge(alpha=1.0, random_state=SEED)
        m_p1.fit(X_tr_p1, Y_train.ravel())
        P_p1 = m_p1.predict(X_va_p1).reshape(len(va_issue), n_stations)
        res_p1 = evaluate_slice(Y_val, P_p1, val_targets, "Part 1 Ridge Baseline (Refitted)", lead)
        all_results.append(res_p1)

        # -------------------------------------------------------------
        # 3. Part 2 Multi-Regime & 4-Basin Ensemble (Refitted)
        # -------------------------------------------------------------
        X_tr_p2 = extract_all_features(df_hourly, tr_issue, spatial, corr_peers, n_stations)
        X_va_p2 = extract_all_features(df_hourly, va_issue, spatial, corr_peers, n_stations)

        sc = StandardScaler()
        Xtr_s = sc.fit_transform(X_tr_p2)
        Xva_s = sc.transform(X_va_p2)

        # Lead-adaptive prior anchor scale: 0.75 for 1-3h nowcasting, 0.55 for 6-12h, 0.40 for 24h day-ahead
        ps_L = 0.75 if lead <= 3 else (0.55 if lead <= 12 else 0.40)
        target_res = (Y_train - ps_L * Y_tr_t).ravel()

        train_net_24h = X_tr_p2[:, 30 + 11 + 5]
        val_net_24h = X_va_p2[:, 30 + 11 + 5]
        log_net_tr = np.log1p(np.maximum(0.0, train_net_24h))
        log_net_va = np.log1p(np.maximum(0.0, val_net_24h))

        W_tr_30 = np.exp(-0.5 * ((log_net_tr[:, None] - regime_centers) / 0.30) ** 2) + 0.015
        W_va_30 = np.exp(-0.5 * ((log_net_va[:, None] - regime_centers) / 0.30) ** 2) + 0.015
        W_va_30 = W_va_30 / W_va_30.sum(axis=1, keepdims=True)

        train_m_nums = np.repeat(tr_issue.month.values, n_stations)
        monsoon_w = np.where(np.isin(train_m_nums, [6, 7]), 0.4, 1.0)
        delta_net_tr_day = (Y_train - Y_tr_t).mean(axis=1)
        delta_net_tr_row = np.repeat(delta_net_tr_day, n_stations)
        pos_acc_mask = delta_net_tr_row > 0

        # Synchronized Regime-Group Regularization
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

        col_indices = list(range(X_tr_p2.shape[1]))
        Xtr_reg = [make_regime_scaled_matrix(Xtr_s, col_indices, k, 0.65, 0.45) for k in range(4)]
        Xva_reg = [make_regime_scaled_matrix(Xva_s, col_indices, k, 0.65, 0.45) for k in range(4)]

        # Weather Experts
        preds_w = np.zeros(len(Xva_s))
        for k in range(4):
            wk = monsoon_w * W_tr_30[:, k].copy()
            if k >= 2 and lead >= 12:
                wk[pos_acc_mask] *= 1.60
            mk = Ridge(alpha=regime_alphas[k], random_state=SEED).fit(Xtr_reg[k], target_res, sample_weight=wk)
            preds_w += W_va_30[:, k] * mk.predict(Xva_reg[k])
        P_w = np.clip(ps_L * Y_va_t + preds_w.reshape(len(va_issue), n_stations), 1.0, 500.0)

        # Geographic Basin Experts
        preds_g = np.zeros(len(Xva_s))
        for g in range(4):
            w_geo = np.where(geo_tr_idx == g, 1.0, 0.3) * monsoon_w
            va_mask_g = geo_va_idx == g
            Wva_g = W_va_30[va_mask_g]
            pred_g = np.zeros(va_mask_g.sum())
            for k in range(4):
                wk_g = w_geo * W_tr_30[:, k].copy()
                if k >= 2 and lead >= 12:
                    wk_g[pos_acc_mask] *= 1.60
                m_gk = Ridge(alpha=regime_alphas[k], random_state=SEED).fit(Xtr_reg[k], target_res, sample_weight=wk_g)
                pred_g += Wva_g[:, k] * m_gk.predict(Xva_reg[k][va_mask_g])
            preds_g[va_mask_g] = pred_g
        P_g = np.clip(ps_L * Y_va_t + preds_g.reshape(len(va_issue), n_stations), 1.0, 500.0)

        P_p2 = 0.80 * P_w + 0.20 * P_g
        if prediction_lead is not None:
            return P_p2
        if lead == 24:
            np.testing.assert_allclose(P_p2, np.load(RESULTS_DIR / "frozen.npz")["P_final"], atol=1e-6)
        res_p2 = evaluate_slice(Y_val, P_p2, val_targets, "Part 2 Winning Ensemble (Refitted)", lead)
        all_results.append(res_p2)

        print(
            f"Lead {lead:2d}h | "
            f"Persist RMSE: {res_persist['Overall RMSE']:5.2f} (MAE: {res_persist['Overall MAE']:5.2f}) | "
            f"Ridge RMSE: {res_p1['Overall RMSE']:5.2f} (MAE: {res_p1['Overall MAE']:5.2f}) | "
            f"Part 2 RMSE: {res_p2['Overall RMSE']:5.2f} (MAE: {res_p2['Overall MAE']:5.2f})"
        )

        plot_records.append({
            "Lead": lead,
            "Persistence_RMSE": res_persist["Overall RMSE"],
            "Part1_Ridge_RMSE": res_p1["Overall RMSE"],
            "Part2_Model_RMSE": res_p2["Overall RMSE"],
            "Persistence_MAE": res_persist["Overall MAE"],
            "Part1_Ridge_MAE": res_p1["Overall MAE"],
            "Part2_Model_MAE": res_p2["Overall MAE"],
        })

    # Save comprehensive results table
    df_metrics = pd.DataFrame(all_results)
    df_metrics.to_csv(RESULTS_DIR / "part3_lead_time_metrics.csv", index=False)

    # Save explicit 1h nowcast vs 24h day-ahead table
    df_sub = df_metrics[df_metrics["Lead (hours)"].isin([1, 24])]
    df_sub.to_csv(RESULTS_DIR / "part3_nowcast_vs_dayahead.csv", index=False)

    print("\n" + "=" * 80)
    print("MASTER PART 3 SUMMARY TABLE (Written to results/part3_lead_time_metrics.csv)")
    print("=" * 80)
    print(df_metrics[["Lead (hours)", "Method", "Overall RMSE", "Overall MAE", "Sep RMSE", "Oct RMSE", "Nov RMSE"]].to_string(index=False))

    # -------------------------------------------------------------
    # Plot 1: Validation RMSE vs Lead Time
    # -------------------------------------------------------------
    df_plot = pd.DataFrame(plot_records)
    plt.figure(figsize=(9, 5.5), dpi=200)
    plt.plot(df_plot["Lead"], df_plot["Persistence_RMSE"], marker="o", color="#d95f02", linewidth=2.5, linestyle="--", label="Persistence Baseline")
    plt.plot(df_plot["Lead"], df_plot["Part1_Ridge_RMSE"], marker="s", color="#7570b3", linewidth=2.5, linestyle="-.", label="Part 1 Ridge Baseline (Refitted)")
    plt.plot(df_plot["Lead"], df_plot["Part2_Model_RMSE"], marker="^", color="#1b9e77", linewidth=3.0, linestyle="-", label="Part 2 Winning Ensemble (Refitted)")

    plt.xlabel("Forecast Lead Time (Hours Ahead of 12:00 IST Target)", fontsize=12, fontweight="bold")
    plt.ylabel("Validation RMSE (µg/m³)", fontsize=12, fontweight="bold")
    plt.title("Validation RMSE vs Lead Time (Fixed Target: 12:00 IST on Day d+1)", fontsize=13, fontweight="bold")
    plt.xticks(LEADS, [f"{l}h\n({(12 - l) % 24:02d}:00 IST)" for l in LEADS], fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=11, frameon=True, facecolor="white", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "part3_rmse_vs_lead_time.png")
    plt.close()
    print("\nSaved figure: figures/part3_rmse_vs_lead_time.png")

    # -------------------------------------------------------------
    # Plot 2: Validation MAE vs Lead Time
    # -------------------------------------------------------------
    plt.figure(figsize=(9, 5.5), dpi=200)
    plt.plot(df_plot["Lead"], df_plot["Persistence_MAE"], marker="o", color="#d95f02", linewidth=2.5, linestyle="--", label="Persistence Baseline")
    plt.plot(df_plot["Lead"], df_plot["Part1_Ridge_MAE"], marker="s", color="#7570b3", linewidth=2.5, linestyle="-.", label="Part 1 Ridge Baseline (Refitted)")
    plt.plot(df_plot["Lead"], df_plot["Part2_Model_MAE"], marker="^", color="#1b9e77", linewidth=3.0, linestyle="-", label="Part 2 Winning Ensemble (Refitted)")

    plt.xlabel("Forecast Lead Time (Hours Ahead of 12:00 IST Target)", fontsize=12, fontweight="bold")
    plt.ylabel("Validation MAE (µg/m³)", fontsize=12, fontweight="bold")
    plt.title("Validation MAE vs Lead Time (Fixed Target: 12:00 IST on Day d+1)", fontsize=13, fontweight="bold")
    plt.xticks(LEADS, [f"{l}h\n({(12 - l) % 24:02d}:00 IST)" for l in LEADS], fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.legend(fontsize=11, frameon=True, facecolor="white", framealpha=0.9)
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "part3_mae_vs_lead_time.png")
    plt.close()
    print("Saved figure: figures/part3_mae_vs_lead_time.png")

    # -------------------------------------------------------------
    # Plot 3: Diurnal Cycle across Validation Period
    # -------------------------------------------------------------
    val_slice = df_hourly.loc["2024-09-01 00:00:00":"2024-11-30 23:00:00"]
    diurnal_hourly = val_slice.mean(axis=1).groupby(val_slice.index.hour).mean()

    plt.figure(figsize=(10, 5), dpi=200)
    bars = plt.bar(diurnal_hourly.index, diurnal_hourly.values, color="#4575b4", edgecolor="#313695", alpha=0.85, width=0.7)

    # Highlight target and issue hours
    for h, col, lbl in [(12, "#d73027", "12:00 Target / 24h Issue"), (0, "#f46d43", "00:00 (12h Lead)"), (6, "#fdae61", "06:00 (6h Lead)"), (9, "#fee090", "09:00 (3h Lead)"), (11, "#e0f3f8", "11:00 (1h Lead)")]:
        bars[h].set_color(col)
        bars[h].set_edgecolor("black")
        bars[h].set_linewidth(1.5)

    plt.axhline(diurnal_hourly[12], color="#d73027", linestyle="--", linewidth=1.5, label=f"12:00 Noon Target Level ({diurnal_hourly[12]:.1f} µg/m³)")
    plt.axhline(diurnal_hourly[0], color="#f46d43", linestyle=":", linewidth=1.5, label=f"00:00 Midnight Peak Level ({diurnal_hourly[0]:.1f} µg/m³)")

    plt.xlabel("Local Hour of Day (IST)", fontsize=12, fontweight="bold")
    plt.ylabel("Network-Average PM2.5 (µg/m³)", fontsize=12, fontweight="bold")
    plt.title("Diurnal Cycle of Ambient PM2.5 in Bihar (Validation Period: Sep–Nov 2024)", fontsize=13, fontweight="bold")
    plt.xticks(range(24), [f"{h:02d}:00" for h in range(24)], rotation=45, fontsize=9)
    plt.grid(axis="y", linestyle=":", alpha=0.6)
    plt.legend(fontsize=10, frameon=True, facecolor="white", framealpha=0.9, loc="upper right")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "part3_diurnal_cycle_validation.png")
    plt.close()
    print("Saved figure: figures/part3_diurnal_cycle_validation.png")


if __name__ == "__main__":
    main()
