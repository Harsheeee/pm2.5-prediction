#!/usr/bin/env python3
"""Exploratory Kanpur cleaning and diagnostics (original Python baseline).

Run from the project root:
    python kanpur.py

The script intentionally preserves rows with problematic measurements.  Numeric
summaries and calibration exclude their flags, but no missing hours are created
or imputed.
"""
from __future__ import annotations

from pathlib import Path
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "data" / "kanpur_pm25_raw_jul_aug_2026.csv"
OUT = ROOT / "outputs" / "kanpur"
OUT.mkdir(parents=True, exist_ok=True)

N_SENSORS = 76
RAW_GRID_ROWS = 62 * 24 * 4
HOURLY_GRID_ROWS = 62 * 24
ERROR_CODE = 999.0


def id_style(sensor_id: str) -> str:
    if re.fullmatch(r"\d{10}", sensor_id):
        return "10-digit"
    if re.fullmatch(r"[A-Z0-9]{8}", sensor_id):
        return "8-character alphanumeric"
    return "other ID format"


def consecutive_stuck(frame: pd.DataFrame) -> pd.Series:
    """Return True for every valid hour in a 24+-hour equal-value run.

    A run is consecutive only when adjacent *reported* hourly timestamps are
    exactly one hour apart. Error-code hours are excluded because their hourly
    value is deliberately set missing; zero runs can additionally be stuck.
    """
    valid = ~(frame["error_code"] | frame["pm25"].isna())
    key_changed = (
        frame["pm25"].ne(frame["pm25"].shift())
        | frame["timestamp_utc"].diff().ne(pd.Timedelta(hours=1))
        | ~valid
        | ~valid.shift(fill_value=False)
    )
    run_id = key_changed.cumsum()
    run_sizes = frame.loc[valid].groupby(run_id[valid]).size()
    return valid & run_id.map(run_sizes).fillna(0).ge(24)


def km_distance(lat1, lon1, lat2, lon2) -> float:
    """Assignment-specified locally projected kilometre distance."""
    x = (lon1 - lon2) * 100.3
    y = (lat1 - lat2) * 110.6
    return float(np.hypot(x, y))


def runs_from_hours(hours: pd.Series) -> list[tuple[pd.Timestamp, pd.Timestamp, int]]:
    if hours.empty:
        return []
    hours = pd.DatetimeIndex(hours.sort_values().unique())
    starts = [hours[0]]
    ends = []
    for previous, current in zip(hours[:-1], hours[1:]):
        if current - previous != pd.Timedelta(hours=1):
            ends.append(previous)
            starts.append(current)
    ends.append(hours[-1])
    return [(a, b, int((b - a) / pd.Timedelta(hours=1) + 1)) for a, b in zip(starts, ends)]


def tex(s: object) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%")


def main() -> None:
    raw = pd.read_csv(RAW_PATH, parse_dates=["timestamp_utc"])
    raw["timestamp_utc"] = pd.to_datetime(raw["timestamp_utc"], utc=True)
    pm_columns = [c for c in raw.columns if c.endswith("_pm25")]
    sensors = [c[: -len("_pm25")] for c in pm_columns]
    assert len(sensors) == N_SENSORS, f"Expected {N_SENSORS}, found {len(sensors)}"

    # Build one reproducible raw-long record per non-missing sensor reading.
    records = []
    sensor_rows = []
    coords = []
    for sensor in sensors:
        cols = ["timestamp_utc", f"{sensor}_latitude", f"{sensor}_longitude", f"{sensor}_pm25"]
        one = raw[cols].rename(
            columns={
                f"{sensor}_latitude": "latitude",
                f"{sensor}_longitude": "longitude",
                f"{sensor}_pm25": "pm25",
            }
        )
        reported = one.dropna(subset=["pm25"]).copy()
        reported["sensor_id"] = sensor
        records.append(reported)
        observed_coords = reported[["latitude", "longitude"]].dropna()
        pair_count = len(observed_coords.drop_duplicates())
        med_lat, med_lon = observed_coords.median()
        max_shift = max(
            (km_distance(lat, lon, med_lat, med_lon) for lat, lon in observed_coords.to_numpy()),
            default=np.nan,
        )
        coords.append((sensor, med_lat, med_lon, pair_count, max_shift))
        minute_counts = reported["timestamp_utc"].dt.minute.value_counts()
        if len(reported) and minute_counts.get(0, 0) == len(reported):
            cadence = "hourly (:00 only)"
        elif len(reported) and set(reported["timestamp_utc"].dt.minute.unique()) <= {0, 15, 30, 45}:
            cadence = "15-minute grid"
        else:
            cadence = "irregular"
        sensor_rows.append(
            {
                "sensor_id": sensor,
                "id_style": id_style(sensor),
                "cadence_observed": cadence,
                "raw_grid_rows": len(raw),
                "raw_reported_readings": len(reported),
                "raw_missing_rows": len(raw) - len(reported),
                "raw_grid_report_rate_pct": 100 * len(reported) / len(raw),
                "pm25_mean_raw": reported.pm25.mean(),
                "pm25_median_raw": reported.pm25.median(),
                "pm25_min_raw": reported.pm25.min(),
                "pm25_max_raw": reported.pm25.max(),
                "zero_values_raw": int(reported.pm25.eq(0).sum()),
                "error_999_values_raw": int(reported.pm25.eq(ERROR_CODE).sum()),
                "negative_values_raw": int(reported.pm25.lt(0).sum()),
                "unique_pm25_values": reported.pm25.nunique(),
                "noninteger_reading_share_pct": 100 * (~np.isclose(reported.pm25 % 1, 0)).mean(),
                "coordinate_unique_pairs": pair_count,
                "max_coordinate_shift_km": max_shift,
            }
        )
    raw_long = pd.concat(records, ignore_index=True)
    coord_df = pd.DataFrame(coords, columns=["sensor_id", "latitude", "longitude", "coordinate_unique_pairs", "max_coordinate_shift_km"])

    # Aggregate only actual reports.  An entirely missing sensor-hour has no row.
    raw_long["hour"] = raw_long["timestamp_utc"].dt.floor("h")
    raw_long["error_raw"] = raw_long.pm25.eq(ERROR_CODE)
    raw_long["zero_raw"] = raw_long.pm25.eq(0)
    raw_long["valid_for_hourly_mean"] = ~raw_long.error_raw
    # Vectorised aggregation is materially faster than a Python function per
    # sensor-hour (there are almost 90,000 reported sensor-hours).
    raw_long["pm25_valid"] = raw_long.pm25.where(raw_long.valid_for_hourly_mean)
    keys = ["sensor_id", "hour"]
    hourly = raw_long.groupby(keys, sort=True).agg(
        latitude=("latitude", "mean"),
        longitude=("longitude", "mean"),
        pm25=("pm25_valid", "mean"),
        n_raw_readings=("pm25", "size"),
        n_error_code_raw=("error_raw", "sum"),
        n_zero_raw=("zero_raw", "sum"),
    ).reset_index().rename(columns={"hour": "timestamp_utc"})
    minute_zero = raw_long.loc[raw_long.timestamp_utc.dt.minute.eq(0), keys + ["pm25"]]
    minute_zero = minute_zero.rename(columns={"pm25": "minute00_pm25"})
    hourly = hourly.merge(minute_zero, how="left", left_on=["sensor_id", "timestamp_utc"], right_on=keys).drop(columns="hour")
    hourly["timestamp_utc"] = pd.to_datetime(hourly["timestamp_utc"], utc=True)
    hourly["error_code"] = hourly.n_error_code_raw.gt(0)
    # A zero is preserved as a flag whenever it was actually reported in the hour.
    hourly["zero"] = hourly.n_zero_raw.gt(0)
    hourly = hourly.sort_values(["sensor_id", "timestamp_utc"]).reset_index(drop=True)
    # A short explicit loop avoids depending on pandas' version-specific
    # GroupBy.apply(include_groups=...) behaviour.
    stuck_parts = [consecutive_stuck(group) for _, group in hourly.groupby("sensor_id", sort=False)]
    hourly["stuck"] = pd.concat(stuck_parts).sort_index()

    # Mostly unusable uses the union of the three observation-level diagnostics.
    hourly["observation_flagged"] = hourly[["error_code", "zero", "stuck"]].any(axis=1)
    flag_rates = hourly.groupby("sensor_id").agg(
        hourly_reported_hours=("pm25", "size"),
        error_code_hours=("error_code", "sum"),
        zero_hours=("zero", "sum"),
        stuck_hours=("stuck", "sum"),
        union_flagged_reported_hours=("observation_flagged", "sum"),
    )
    flag_rates["union_flag_share_pct"] = 100 * flag_rates.union_flagged_reported_hours / flag_rates.hourly_reported_hours
    flag_rates["dropped_sensor"] = flag_rates.union_flag_share_pct.gt(50)
    hourly = hourly.join(flag_rates.dropped_sensor, on="sensor_id")

    # Preserve every reason; flag is a compact primary display label only.
    def reasons(row: pd.Series) -> str:
        out = []
        if row.error_code:
            out.append("error_code")
        if row.zero:
            out.append("zero")
        if row.stuck:
            out.append("stuck")
        if row.dropped_sensor:
            out.append("dropped_sensor")
        return ";".join(out) if out else "ok"
    hourly["flag_reasons"] = hourly.apply(reasons, axis=1)
    hourly["flag"] = np.select(
        [hourly.error_code, hourly.zero, hourly.stuck], ["error_code", "zero", "stuck"], default="ok"
    )

    # Network availability is calculated from observed hourly rows, before quality exclusion.
    # Reindex to the complete UTC hourly grid: absent group rows mean zero
    # reporters and must count as an outage rather than disappearing.
    all_hours = pd.date_range(raw.timestamp_utc.min().floor("h"), raw.timestamp_utc.max().floor("h"), freq="h", tz="UTC")
    availability = pd.DataFrame({"timestamp_utc": all_hours}).merge(
        hourly.groupby("timestamp_utc").sensor_id.nunique().rename("reporting_sensors").reset_index(),
        on="timestamp_utc", how="left"
    )
    availability["reporting_sensors"] = availability.reporting_sensors.fillna(0).astype(int)
    availability["network_outage"] = availability.reporting_sensors.lt(0.10 * N_SENSORS)
    outages = availability.loc[availability.network_outage, "timestamp_utc"]
    outage_runs = runs_from_hours(outages)

    # Association with a leave-one-out network median over overlapping usable hourly observations.
    usable = hourly.loc[~hourly.observation_flagged, ["timestamp_utc", "sensor_id", "pm25"]]
    usable_wide = usable.pivot(index="timestamp_utc", columns="sensor_id", values="pm25")
    assoc_rows = []
    for sensor in sensors:
        own = usable_wide.get(sensor, pd.Series(dtype=float))
        peers = usable_wide.drop(columns=[sensor], errors="ignore").median(axis=1)
        overlap = pd.concat([own.rename("own"), peers.rename("peer_median")], axis=1).dropna()
        rho = overlap.own.corr(overlap.peer_median, method="spearman") if len(overlap) >= 3 else np.nan
        # rho < .40 is a deliberately conservative ``weak'' association
        # cutoff; the 100-overlap floor prevents a short record deciding it.
        assoc_rows.append({"sensor_id": sensor, "overlap_hours": len(overlap), "spearman_rho": rho, "barely_follows": len(overlap) >= 100 and pd.notna(rho) and rho < 0.40})
    association = pd.DataFrame(assoc_rows)

    # Pair every 10-digit sensor to the nearest eight-character reference sensor.
    coord_index = coord_df.set_index("sensor_id")
    ten_ids = [s for s in sensors if id_style(s) == "10-digit"]
    eight_ids = [s for s in sensors if id_style(s) == "8-character alphanumeric"]
    pair_rows = []
    for s10 in ten_ids:
        a = coord_index.loc[s10]
        candidates = []
        for s8 in eight_ids:
            b = coord_index.loc[s8]
            candidates.append((km_distance(a.latitude, a.longitude, b.latitude, b.longitude), s8))
        dist, s8 = min(candidates)
        pair_rows.append({"sensor_10digit": s10, "nearest_sensor_8char": s8, "distance_km": dist, "within_3km": dist <= 3})
    pairs = pd.DataFrame(pair_rows)
    valid_pairs = pairs.loc[pairs.within_3km].copy()

    cal = hourly.loc[~hourly.observation_flagged & ~hourly.dropped_sensor, ["sensor_id", "timestamp_utc", "pm25"]]
    cal_parts = []
    for pair in valid_pairs.itertuples(index=False):
        left = cal.loc[cal.sensor_id.eq(pair.sensor_10digit), ["timestamp_utc", "pm25"]].rename(columns={"pm25": "pm25_10digit"})
        right = cal.loc[cal.sensor_id.eq(pair.nearest_sensor_8char), ["timestamp_utc", "pm25"]].rename(columns={"pm25": "pm25_8char"})
        both = left.merge(right, on="timestamp_utc", how="inner")
        both["sensor_10digit"] = pair.sensor_10digit
        both["sensor_8char"] = pair.nearest_sensor_8char
        both["distance_km"] = pair.distance_km
        cal_parts.append(both)
    calibration = pd.concat(cal_parts, ignore_index=True) if cal_parts else pd.DataFrame()
    calibration["month"] = calibration.timestamp_utc.dt.month
    july = calibration.loc[calibration.month.eq(7)]
    if len(july) >= 2:
        slope, intercept = np.polyfit(july.pm25_10digit, july.pm25_8char, 1)
    else:
        slope, intercept = np.nan, np.nan
    calibration["pm25_10digit_corrected_to_8char"] = intercept + slope * calibration.pm25_10digit
    cal_metrics = []
    for month, label in [(7, "July fit"), (8, "August test")]:
        x = calibration.loc[calibration.month.eq(month)]
        before = x.pm25_10digit - x.pm25_8char
        after = x.pm25_10digit_corrected_to_8char - x.pm25_8char
        cal_metrics.append(
            {
                "period": label,
                "paired_hourly_observations": len(x),
                "pre_rmse": np.sqrt(np.mean(before**2)),
                "post_rmse": np.sqrt(np.mean(after**2)),
                "pre_mae": np.mean(np.abs(before)),
                "post_mae": np.mean(np.abs(after)),
                "pre_mean_bias_10minus8": before.mean(),
                "post_mean_bias": after.mean(),
            }
        )
    cal_metrics = pd.DataFrame(cal_metrics)

    # The :00 comparison is meaningful only for groups that contain a minute-00 reading.
    comparison = hourly.dropna(subset=["pm25", "minute00_pm25"])
    difference = comparison.pm25 - comparison.minute00_pm25
    hourly_averaged_rows = int(hourly.n_raw_readings.gt(1).sum())

    # Build per-sensor audit after hourly diagnostics are known.
    audit = pd.DataFrame(sensor_rows).set_index("sensor_id").join(flag_rates).join(association.set_index("sensor_id")).reset_index()
    audit = audit.merge(coord_df, on="sensor_id", suffixes=("", "_from_coords"))
    audit["hourly_possible_rows"] = HOURLY_GRID_ROWS
    audit["hourly_coverage_pct"] = 100 * audit.hourly_reported_hours / HOURLY_GRID_ROWS
    audit.to_csv(OUT / "kanpur_sensor_audit.csv", index=False)

    # Required cleaned output plus extra audit columns.  UTC ISO labels remain explicit.
    clean_columns = [
        "sensor_id", "timestamp_utc", "latitude", "longitude", "pm25", "flag",
        "flag_reasons", "dropped_sensor", "n_raw_readings", "n_error_code_raw", "n_zero_raw",
    ]
    clean = hourly[clean_columns].copy()
    clean["timestamp_utc"] = clean.timestamp_utc.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    clean.to_csv(OUT / "kanpur_hourly_clean.csv", index=False)
    availability.to_csv(OUT / "network_hourly_availability.csv", index=False)
    pairs.to_csv(OUT / "calibration_pairs.csv", index=False)
    cal_metrics.to_csv(OUT / "calibration_metrics.csv", index=False)
    association.to_csv(OUT / "network_association.csv", index=False)

    # Descriptive daily cycle: only usable, non-dropped readings; UTC + 5:30 explicitly.
    cycle = hourly.loc[~hourly.observation_flagged & ~hourly.dropped_sensor, ["timestamp_utc", "pm25"]].copy()
    cycle["timestamp_ist"] = cycle.timestamp_utc + pd.Timedelta(hours=5, minutes=30)
    daily_cycle = cycle.groupby(cycle.timestamp_ist.dt.hour).pm25.agg(["mean", "count", "std"]).rename_axis("hour_ist")
    daily_cycle.to_csv(OUT / "daily_cycle_ist.csv")
    fig, ax = plt.subplots(figsize=(7.2, 3.5))
    ax.plot(daily_cycle.index, daily_cycle["mean"], marker="o", linewidth=1.8, color="#1f5a94")
    ax.set(xlabel="Hour of day (IST; hourly UTC labels shift to :30)", ylabel=r"Mean PM$_{2.5}$ ($\mu$g/m$^3$)", xticks=range(0, 24, 2))
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "daily_cycle_ist.png", dpi=200)
    plt.close(fig)

    # Machine-readable report facts, avoiding any hand-entered claims.
    style_summary = audit.groupby("id_style").agg(
        sensors=("sensor_id", "size"),
        raw_readings=("raw_reported_readings", "sum"),
        raw_median_of_sensor_medians=("pm25_median_raw", "median"),
        median_noninteger_share_pct=("noninteger_reading_share_pct", "median"),
    ).reset_index()
    style_summary.to_csv(OUT / "id_style_summary.csv", index=False)
    before_rows = N_SENSORS * RAW_GRID_ROWS
    after_rows = N_SENSORS * HOURLY_GRID_ROWS
    before_count = len(raw_long)
    after_count = len(hourly)
    before_after = pd.DataFrame([
        {"stage": "raw 15-minute", "sensors": N_SENSORS, "possible_sensor_times": before_rows, "reported_readings": before_count, "missing_share_pct": 100 * (1 - before_count / before_rows)},
        {"stage": "cleaned hourly (not imputed)", "sensors": N_SENSORS, "possible_sensor_times": after_rows, "reported_readings": after_count, "missing_share_pct": 100 * (1 - after_count / after_rows)},
    ])
    before_after.to_csv(OUT / "before_after_summary.csv", index=False)

    dropped = flag_rates.index[flag_rates.dropped_sensor].tolist()
    print(f"Hourly rows: {after_count:,}; flagged sensors: {dropped}")
    print(f"Results saved in {OUT}")


if __name__ == "__main__":
    main()
