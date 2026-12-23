"""Production inference module for Part 5: Hidden December Test Submission.

Course: CS771 Autumn 2026 — Mini-Project 1: Next-Day PM2.5 Forecasting and Mapping
Model: Synchronized Regime-Scaled 130-Feature Multi-Regime Weather & 4-Basin Geographic Ridge Ensemble.

Refitted strictly on all eligible targets through 30 November 2024 (155,844 rows across 333 days)
in compliance with Rule 8.1 and Section 10 of mini-project-1.pdf.

Required Grader Function Signature:
    def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series
"""
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent

# Load fitted model bundle once at module import time (NOT inside forecast())
MODEL_PATH = HERE / "model.pkl"
if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Required model bundle '{MODEL_PATH}' not found. Please ensure model.pkl is in the same directory."
    )

BUNDLE = joblib.load(MODEL_PATH)

SCALER = BUNDLE["scaler"]
WEATHER_MODELS = BUNDLE["weather_models"]
BASIN_MODELS = BUNDLE["basin_models"]
SPATIAL = BUNDLE["spatial"]
CORR_PEERS = BUNDLE["corr_peers"]
GEO_CLUSTERS = BUNDLE["geo_clusters"]
STATION_IDS = BUNDLE["station_ids"]
REGIME_CENTERS = BUNDLE["regime_centers"]
IDX_G6 = BUNDLE["idx_G6"]

from run_best_model import extract_all_features

N_STATIONS = len(STATION_IDS)
G1_LAG_POS = list(range(1, 24))


def _extract_single_issue_features(history, issue_time):
    history = history.loc[:issue_time]
    if len(history) < 24 or history.index[-1] != issue_time:
        raise ValueError("Missing issue time or insufficient history")
    if not history.index.equals(pd.date_range(history.index[0], issue_time, freq="h")):
        raise ValueError("Expected contiguous hourly readings")
    if not np.isfinite(history.values).all():
        raise ValueError("Expected finite readings")
    x = extract_all_features(history, [issue_time], SPATIAL, CORR_PEERS, N_STATIONS)
    return x, history.values[-24:].mean(), history.values[-1]


def forecast(history: pd.DataFrame, issue_time: pd.Timestamp) -> pd.Series:
    """Predict PM2.5 concentrations for issue_time + 24 h across all 468 Bihar monitoring stations.

    Parameters
    ----------
    history : pd.DataFrame
        Wide hourly table (DatetimeIndex 'timestamp', one string column per sensor_id),
        every hour from 1 Jan 2024 00:00 up to and including issue_time.
    issue_time : pd.Timestamp
        12:00 IST on some day.

    Returns
    -------
    pd.Series
        Predicted PM2.5 for issue_time + 24 h, indexed by sensor_id (all 468 stations).
    """
    # 1. Ensure string column names and align to canonical station order
    hist_cols = history.columns.astype(str)
    if issue_time != issue_time.normalize() + pd.Timedelta(hours=12):
        raise ValueError("Expected noon IST")
    if len(hist_cols) != 468 or set(hist_cols) != set(STATION_IDS):
        raise ValueError("Expected all 468 station IDs exactly once")
    history_aligned = history.copy()
    history_aligned.columns = hist_cols
    history_aligned = history_aligned[STATION_IDS]

    # 2. Extract 130 features for this single issue time
    X_raw, net_24h_val, y_now = _extract_single_issue_features(history_aligned, issue_time)

    # 3. Standardize features using the fitted scaler
    X_std = SCALER.transform(X_raw)

    # 4. Compute soft Gaussian regime weights along log1p(net_24h)
    log_net = np.log1p(max(0.0, net_24h_val))
    reg_w = np.exp(-0.5 * ((log_net - REGIME_CENTERS) / 0.30) ** 2) + 0.015
    reg_w = reg_w / reg_w.sum()

    # 5. Build regime-scaled feature matrices for k in [0, 1, 2, 3]
    X_reg = []
    for k in range(4):
        X_k = X_std.copy()
        if k in [1, 2]:
            scale = 0.65 if k == 1 else (0.5 * (1.0 + 0.65))
            X_k[:, G1_LAG_POS] *= scale
        elif k == 3:
            X_k[:, IDX_G6] *= 0.45
        X_reg.append(X_k)

    # 6. Predict Weather Experts Ensemble
    res_weather = np.zeros(N_STATIONS)
    for k in range(4):
        res_weather += reg_w[k] * WEATHER_MODELS[k].predict(X_reg[k])
    P_weather = np.clip(0.4 * y_now + res_weather, 1.0, 500.0)

    # 7. Predict 4-Basin Geographic Experts Ensemble
    res_basin = np.zeros(N_STATIONS)
    for g in range(4):
        mask_g = GEO_CLUSTERS == g
        if not mask_g.any():
            continue
        pred_g = np.zeros(mask_g.sum())
        for k in range(4):
            pred_g += reg_w[k] * BASIN_MODELS[g][k].predict(X_reg[k][mask_g])
        res_basin[mask_g] = pred_g
    P_basin = np.clip(0.4 * y_now + res_basin, 1.0, 500.0)

    # 8. Convex combination (80% Weather + 20% Basin Geographic Experts)
    P_final = 0.80 * P_weather + 0.20 * P_basin
    P_final = np.clip(P_final, 0.0, None)

    # Return series indexed identically to history columns
    out_series = pd.Series(P_final, index=STATION_IDS, name="pm25_forecast")
    return out_series.reindex(hist_cols)
