# Forecasting noon PM2.5 across Bihar

[Experiment log and original report](EXPERIMENTS.md) · [Validation audit](results/graph/audit.csv) · [Ablations](results/graph/ablation.csv)

## Latest experiments

The best 24-hour validation result came from **combining the original ensemble’s statewide mean with local adjustments from a geographic graph network and an MLP**. We evaluated every station on every validation day. The best standalone TCN and graph models both trailed the original ensemble.

| 24-hour model | RMSE | MAE |
|---|---:|---:|
| Original ensemble | 27.875 | 15.778 |
| Full spatial blend | 27.746 | 15.730 |
| Reduced spatial blend | **27.715** | **15.714** |

The reduced blend lowered RMSE by **0.57%** and won on 53 of 91 days. The largest improvement came in November. Its mean daily map RMSE fell from 13.673 to 13.589 µg/m³. Validation guided model selection, and December remains withheld. At three hours a standalone geographic graph scored 26.13 RMSE versus 26.82 for the original ensemble, though the paired interval includes zero.

See [the research log](EXPERIMENTS.md#reproduce-the-experiments) for the CPU PyTorch setup. Run `python run_graph.py` to repeat the experiments from the command line. The production models and previous report remain unchanged.

## Original forecasting workflow

[Six-page study](Bihar_PM25.pdf) · [Neural experiments](neural.py) · [Original validation table](results/comparison.csv) · [Worst day](figures/map_2024-11-29.png)

A two-stage forecasting workflow for 468 sensors. At noon, forecast tomorrow using a 130-feature Ridge ensemble. At 11 am the next day, update the estimate using a shared neural network. Each model predicts directly from the available sensor history. The update needs no saved forecast from yesterday.

![Validation RMSE by lead time and neural change against the original ensemble](figures/comparison.png)

### Original comparison

The original ensemble won the initial day-ahead comparison. Adding a neural nowcast reduced **one-hour RMSE by 2.26%** versus the refitted ensemble. The neural network also improved one-hour RMSE in each validation month. One-hour MAE rose slightly in September and fell in October and November. All numbers below are validation errors in µg/m³.

| Model | 24 h RMSE | 24 h MAE | 1 h RMSE | 1 h MAE |
|---|---:|---:|---:|---:|
| Persistence | 32.75 | 17.47 | 23.95 | 10.36 |
| Fixed Ridge | 29.58 | 18.16 | 18.95 | 8.67 |
| Original ensemble | **27.88** | **15.78** | 18.50 | 8.23 |
| Residual MLP | 29.06 | 16.43 | **18.08** | **8.09** |

The original assignment prohibits neural networks. This portfolio extension relaxes that restriction only. The course submission stays separate. Supply the [local input CSVs](data/README.md) before training. Fitted model files and full prediction arrays are generated locally.

## Run locally

Use Python 3.12 from this directory. The dependencies are pinned to the tested environment. Load only trusted serialized models.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
python starter/check_submission.py .
python predict.py data/bihar_pm25_hourly_jan_nov_2024.csv "2024-11-30 12:00" > next_day.csv
```

The example produces 468 predictions for December 1. December observations are unavailable. For the neural update supply a history extending through 11 am on the target day. The CSV must have a timestamp column in local IST and one column per station. Both entry points preserve station order and reject incomplete inputs. Supply contiguous hourly data from January 1 for the ensemble and at least the last 169 hours for the nowcast.

```python
from forecast import forecast
from neural import nowcast

# history is a pandas DataFrame with a naive IST DatetimeIndex.
# issue_time is a pandas Timestamp at the appropriate hour.
prediction = (forecast if issue_time.hour == 12 else nowcast)(history, issue_time)
```

## Python workflows

| Command | Purpose |
|---|---|
| `python train.py` | Fit both inference models through November 30 and write `model.pkl` and `nowcast.pkl`. |
| `python kanpur.py` | Run the original exploratory Python audit. Outputs go to `outputs/kanpur/`. Its flagging rules differ from the later audit described in the report. |
| `python run_graph.py` | Run the full graph and temporal experiments including baseline preparation, ablations, spatial scoring and tests. Requires PyTorch. |
| `python -m unittest test_results` | Check published metrics without local data. |
| `python -m unittest` | Run all available tests. Tests requiring missing inputs, models or optional dependencies are skipped. |

The graph runner rebuilds missing validation arrays from the training data and checks the scores against the published CSV. It preserves existing frozen predictions. See [the research log](EXPERIMENTS.md#reproduce-the-experiments) for setup and individual steps.

Validation covers every noon from September 1 through November 30, 2024. The target date determines the split. Only January–August targets enter the validation fits. Locally refitted estimators include November for December inference, so the checker’s November sanity score cannot measure generalization. The 42,588 station-days share weather and spatial structure. Unmarked upstream gap filling, validation tuning and the single seasonal transition limit conclusions.
