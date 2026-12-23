# Forecasting noon PM2.5 across Bihar

How much can neighboring sensors improve tomorrow’s air-quality forecast? This project compares time-series and graph models at **468 stations** and maps their errors across **3,396 grid points**. A separate Kanpur study evaluates sensor reliability and calibration.

[Experiment log](portfolio/EXPERIMENTS.md) · [Six-page study](portfolio/Bihar_PM25.pdf) · [Validation results](portfolio/results/graph/audit.csv) · [Setup and inference](portfolio/README.md)

## Day-ahead results

Each forecast uses readings available by noon IST to predict noon the next day. Validation covers all **42,588 station-days** from September through November 2024. Lower errors are better.

| Model | RMSE (µg/m³) | MAE (µg/m³) |
|---|---:|---:|
| Persistence | 32.745 | 17.467 |
| Fixed Ridge | 29.584 | 18.156 |
| Original 130-feature ensemble | 27.875 | 15.778 |
| Full spatial blend | 27.746 | 15.730 |
| Reduced spatial blend | **27.715** | **15.714** |

The best experimental model keeps the ensemble’s statewide level and adjusts local predictions using a geographic graph network and a multilayer perceptron. It lowered day-ahead RMSE by **0.57%** versus the original ensemble, with the largest gain in November. The validation period also guided model selection. December remains withheld.

The inference CLI runs the original day-ahead ensemble and the one-hour neural nowcast. The spatial blends are research results.

![Bihar on November 29, 2024. Observed PM2.5, original ensemble forecast, persistence and forecast error](portfolio/figures/map_2024-11-29.png)

On November 29 the statewide mean fell from about 159 to 77 µg/m³. Both forecasts overpredicted concentrations. The maps interpolate station values using inverse-square distance weights.

## Reproduce

Use Python 3.12. Place the [course CSVs](portfolio/data/README.md) in `portfolio/data/`. Raw data, fitted estimators and per-station prediction arrays stay local.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r portfolio/requirements.txt
cd portfolio
```

- **Train and verify** — Run `python train.py` with the hourly Bihar readings and station metadata, then `python starter/check_submission.py .`. This builds the day-ahead ensemble and one-hour MLP.
- **Temporal and graph experiments** — Install [CPU PyTorch](portfolio/EXPERIMENTS.md#reproduce-the-experiments) and run `python run_graph.py`. This workflow also needs the Bihar grid CSV.
- **Kanpur sensor audit** — Run `python kanpur.py` with the raw Kanpur readings to produce quality flags, calibration diagnostics and the daily cycle.
- **Checks without datasets** — Run `python -m unittest test_results` to verify the published metrics.

## Project guide

| Path | Contents |
|---|---|
| [portfolio/](portfolio/) | Python scripts, setup and tests |
| [Experiment log](portfolio/EXPERIMENTS.md) | Original report, neural architectures, ablations and uncertainty analysis |
| [Results](portfolio/results/) | Aggregate scores by lead, month, model and seed |
| [Forecasting](portfolio/forecast.py) | Day-ahead inference with shared feature extraction |
| [Graph experiments](portfolio/graph_experiment.py) | Temporal and graph architectures and training |
