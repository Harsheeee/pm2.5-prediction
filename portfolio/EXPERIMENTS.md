# Bihar PM2.5 forecasting experiments

[Jump to the TCN and graph experiments](#temporal-and-graph-experiments)

## Original portfolio report

Transcribed from [Bihar_PM25.pdf](Bihar_PM25.pdf). Concentrations and errors are in µg/m³. Forecast times are IST.

### 1. Which forecast should we use at noon?

**Keep the ensemble for tomorrow. Update at 11 am.**

The existing Ridge ensemble won at 24 hours. At one hour, a residual neural network reduced RMSE by 2.26% against the ensemble and improved MAE. These are validation results. The course team withheld December, so generalization to that month remains unknown.

![comparison](figures/comparison.png)

| 24 hours | Overall | Sep | Oct | Nov |
| --- | --- | --- | --- | --- |
| Persistence | 32.75 / 17.47 | 23.33 / 8.91 | 20.22 / 11.97 | 47.81 / 31.70 |
| Ridge | 29.58 / 18.16 | 20.34 / 10.35 | 19.36 / 13.46 | 43.06 / 30.81 |
| Ensemble | 27.88 / 15.78 | 19.21 / 7.62 | 17.88 / 11.18 | 40.71 / 28.68 |
| Neural | 29.06 / 16.43 | 19.49 / 7.85 | 18.10 / 11.60 | 42.94 / 30.00 |

**RMSE / MAE across 42,588 station forecasts**

All models cover 468 stations on 91 dates. Persistence copies the issue reading. The pooled Ridge uses 24 hourly lags, two ten-neighbor means (current and trailing day), statewide mean and issue-day sine and cosine. Raw features, alpha 1 and a zero floor follow the brief. Squared loss penalizes large misses heavily. Ridge reduces RMSE but its typical absolute errors can exceed those of persistence.

### 2. What the Kanpur sensors recorded

**A separate audit of July and August 2026**

All 76 sensors stayed fixed. The 44 numeric IDs reported integer values and 31 eight-character IDs generally reported fractional values. Both groups reported hourly. AC0BFBE34CC7 reported every 15 minutes. Its hourly mean differed from minute zero by 2.61 on average in absolute terms. We retained UTC hour starts, preserved gaps and converted to IST for the cycle.

| Usable set | Sensors | Sensor-hours | Missing / unusable |
| --- | --- | --- | --- |
| Before | 76 | 82,131 | 27.4% |
| After | 74 | 79,605 | 29.6% |

**Preserve flags and distinguish outages**

There were 136 sentinel values (999), 788 zeros with peer median at least 10, 64 spikes at least 150 and over ten times the peer median, and 1,693 stuck hours (24 identical reports or more). Flags overlap. Two sensors exceeded 50% flagged. Coverage fell below 10% for 117 hours. Five of 74 rated sensors correlated below 0.5 with the other sensors’ median. The notebook lists IDs, thresholds and pairs.

**July calibration failed in August**

For 21 pairs within 3 km, mapping numeric readings to their nearest eight-character partner using 21.242 + 0.450 × reading increased August MAE from 12.11 to 13.66. We rejected it. The 06 IST peak is descriptive because outages and exclusions change coverage.

![kanpur_cycle](figures/kanpur_cycle.png)

### 3. Why the day-ahead ensemble holds up

**242 training days  /  113,256 station examples**

Targets run from 3 January through 31 August 2024. Earlier targets lack a full day of history at the previous noon. We fit scalers and peer correlations on training data. The 80% statewide and 20% geographic blend learns residuals around 40% persistence. Four pollution regimes weight Ridge fits around levels 16, 35, 80 and 165. Four geographic clusters allow local adjustment.

**One feature group removed per refit**

Positive changes indicate a higher validation RMSE with that group removed. All other hyperparameters stay fixed. The grouping spans 130 columns exactly once.

| Removed group | Retained | RMSE | Change |
| --- | --- | --- | --- |
| Station lags (39) | 91 | 27.9528 | 0.0776 |
| Spatial context (22) | 108 | 27.9194 | 0.0441 |
| Spatial quantiles (23) | 107 | 27.9042 | 0.029 |
| Innovation peers (26) | 104 | 28.0137 | 0.1384 |
| Statewide summaries (8) | 122 | 28.0631 | 0.1878 |
| History and spikes (12) | 118 | 27.9321 | 0.0568 |

**Geographic proximity and shared changes capture different signals**

Station lags capture persistence. Neighbor levels and robust quantiles overlap, so removing either has a smaller effect. Peers selected by correlated hourly changes can capture shared behavior beyond geographic distance. Statewide summaries add the most here. Longer baselines and spike terms distinguish brief excursions from sustained changes. November has the largest errors. Wind and mixing-height forecasts might help explain sudden transitions, but no external data entered the models.

### 4. What changes with an hour of warning?

**A shared residual network**

The MLP predicts a correction to 40% station persistence plus 60% current neighbor mean. Two ReLU layers (48 and 24 units) train for five epochs using Adam, batch size 1,024, learning rate 0.002 and seed 42. Each lead gets its own fit. The columns below give overall RMSE / MAE for noon targets.

| Lead (hours) | Ensemble | Neural | Persistence | Ridge |
| --- | --- | --- | --- | --- |
| 1 | 18.50 / 8.23 | 18.08 / 8.09 | 23.95 / 10.36 | 18.95 / 8.67 |
| 3 | 26.82 / 14.08 | 27.01 / 14.79 | 51.43 / 28.28 | 28.37 / 16.55 |
| 6 | 30.70 / 17.75 | 31.21 / 18.42 | 66.82 / 41.28 | 33.72 / 22.80 |
| 12 | 29.01 / 16.65 | 29.12 / 16.78 | 72.74 / 46.74 | 31.70 / 21.00 |
| 24 | 27.88 / 15.78 | 29.06 / 16.43 | 32.75 / 17.47 | 29.58 / 18.16 |

**Why midnight persistence fails**

Midnight readings tend to be higher than noon readings. This daily cycle hurts 12-hour persistence. A full day restores the time-of-day match. Learned models reduce the midnight error. Waiting until 11 am improves accuracy but leaves only an hour to act.

| Removed neural inputs | 1 h RMSE change | 24 h RMSE change |
| --- | --- | --- |
| four_hour_blocks | 0.502 | -0.238 |
| neighbors | 0.66 | 0.293 |
| prior_week | 0.304 | 0.033 |
| regional | 0.26 | -0.123 |
| station | 0.71 | -0.006 |

**Feature value depends on lead time**

All five groups help at one hour. At 24 hours, removing four-hour blocks raises training error but lowers validation RMSE, consistent with overfitting. Regional means overlap with neighbor features. Even the best ablation trails the original ensemble.

### 5. Where the day-ahead forecast misses

![map_2024-09-15](figures/map_2024-09-15.png)

![map_2024-11-27](figures/map_2024-11-27.png)

![map_2024-11-29](figures/map_2024-11-29.png)

**Cleanest, most polluted and worst forecast days**

On 29 November the statewide mean fell from about 159 to 77. The ensemble overpredicted across much of Bihar. The rightmost panel shows forecast minus observed. Red indicates overprediction. Concentration scales match within each row. Stations appear in black. The 3,396 grid points are estimates from the same 468 sensors.

### 6. How to interpret the results

| Method | Station RMSE | Map RMSE | Pattern r |
| --- | --- | --- | --- |
| Persistence Baseline | 32.75 | 15.37 | 0.5804 |
| Part 1 Ridge Baseline | 29.58 | 15.42 | 0.6046 |
| Part 2 Winning Ensemble | 27.88 | 13.67 | 0.6277 |

**91 daily maps  /  0.05° spacing**

We applied inverse-square weights in approximate kilometers to all stations for both fields, using exact readings at coincident locations. The table averages daily map RMSE and correlation. Station RMSE pools all station-days. Spatial averaging can cancel errors and changes the weight of individual stations. Correlation captures shape and ignores a uniform offset, so high correlation can coexist with high RMSE. The observed surface interpolates upstream gap-filled data and offers no independent ground truth between stations.

**Validation uncertainty**

The 24-hour neural RMSE exceeded the ensemble by 1.19. A paired circular bootstrap of 5,000 samples of 13 seven-day blocks yielded a 95% interval of +0.29 to +1.96. This keeps stations together but cannot capture model selection bias or a new season. November alone contributes many large errors. The smaller one-hour gain needs independent confirmation.

**Refit and deployment**

Both selected models were refit on 155,844 examples through 30 November. The course interface returns 468 next-day values without updating parameters. The separate neural nowcast runs at 11 IST. November checker timings verify the interface only.

**Use of AI tools**

The original work used AI for model ideas, code, plotting and editing. OpenAI Codex helped with the neural experiments, evaluation audit, tests and portfolio report.

## Temporal and graph experiments

Objective: improve 24-hour validation RMSE against the frozen ensemble.

### Protocol and model definitions

This phase uses the existing Bihar data only. The model restriction is lifted for experiments. The frozen day-ahead forecast and MLP nowcast are separate from every new fit. All model choices use September–November validation. December is unavailable.

- **Targets.** Local IST noon from January 3 through November 30, 2024. Use the same 242 training dates and 91 validation dates at every lead, with all 468 stations on each date. Training batches shuffle whole days within January–August. The split itself is chronological. Refit from scratch for each lead.
- **Inputs.** Match sensors to coordinates by string ID. Reject a missing hour, missing sensor or nonfinite reading in the supplied dataset. Scale readings by 100. Use 24 hourly readings ending at issue, seven previous same-hour readings and six summaries (current, four-hour mean, daily mean, population standard deviation, minimum and maximum). Repeat the earliest available same-hour observation at the start of January.
- **Residual target.** All models start from 40% current station reading plus 60% mean of the ten nearest other stations. They learn the correction by minimizing mean squared error. Restore units and clip each prediction to [1, 500]. The temporal-only model still has geographic information through this shared prior.
- **TCN.** Four 1D convolutions with eight channels, kernel sizes and strides 3, 2, 2, 2, no padding, ReLU after the first three. The final time step covers exactly the 24-hour history. Concatenate its eight outputs with the seven daily lags and six summaries.
- **Graph network.** A station encoder projects inputs to 24 hidden values with ReLU. Concatenate each station state with a mean of ten neighbor states. A shared 24-unit ReLU layer and linear output predict the residual. Geo uses Euclidean distances after scaling longitude by 100.3 and latitude by 110.6 km per degree. Peer uses highest Pearson correlations of hourly first differences through August 31 noon. Edges are directed and exclude self. The graph stays fixed during validation.
- **Combined model.** Pass the TCN outputs and auxiliary inputs into the graph encoder. Graph-only variants instead pass all 37 raw features. The TCN alone skips neighbor-state aggregation.
- **Optimization.** CPU PyTorch, deterministic algorithms, AdamW at 0.003 with default weight decay 0.01, eight dates per batch, eight epochs. Seeds 42, 43 and 44. Evaluate after epochs 2, 4 and 8. The row marked mean scores the average of three clipped prediction arrays. We choose checkpoints by overall validation RMSE, so reported estimates are exploratory.

### 1. Can a neural model replace the day-ahead ensemble?

No standalone model improved on the frozen 27.8752 RMSE. Geographic message passing helped substantially compared with using a dense encoder alone. Replacing the raw hourly inputs with temporal convolutions gave no clear benefit. The geographic model improved on the peer graph, which selected neighbors by correlation alone.

| 24-hour residual model | Epoch | Train RMSE | Validation RMSE | Validation MAE |
|---|---:|---:|---:|---:|
| Dense, no messages | 8 | 30.881 | 31.490 | 18.406 |
| TCN | 8 | 30.568 | 31.609 | 18.438 |
| Geographic graph | 4 | 28.954 | 29.335 | 16.732 |
| Correlation graph | 8 | 29.356 | 30.173 | 17.281 |
| TCN + geographic graph | 4 | 28.749 | 29.420 | 16.782 |
| TCN + correlation graph | 2 | 30.488 | 30.560 | 17.976 |
| Geographic graph, centered loss | 8 | 27.592 | 28.742 | 16.370 |
| Correlation graph, centered loss | 8 | 29.047 | 29.934 | 17.220 |

The centered-loss experiment subtracts each date’s mean station error before computing MSE. During prediction it subtracts the mean predicted correction from the correction, retaining the prior’s mean before clipping. This separates spatial variation from the task of estimating the statewide level.

For the TCN with geographic messages, training RMSE dropped from 28.749 to 28.655 between epochs 4 and 8 while validation RMSE rose from 29.420 to 29.842. More training improved the fit but hurt generalization. These results apply to the compact strided TCN tested here. Other temporal encoders could perform differently.

The first exploratory correlation graph included the evening of August 31, after the first validation issue at noon. Those runs were discarded and both affected architectures were rerun with the cutoff fixed at August 31 noon. All peer results here use that correction. The geographic graph uses only coordinates.

### 2. Can the graph improve the ensemble’s local predictions?

The original ensemble estimates statewide changes better than the neural alternatives. The neural models can still help estimate which stations will sit above or below the statewide mean. For each issue date, let B be the original prediction vector, G the mean of three geographic graph forecasts at epoch 8 and M the previous residual MLP. The mean operator averages the 468 stations on that date. It uses predictions only.

```text
D = (G + M) / 2 - B
full blend = clip(B + 0.5 × (D - mean(D)), 1, 500)
```

The statewide mean is preserved before clipping. The adjustment replaces half the spatial pattern while keeping the baseline level. We compared direct mixing, changing only the statewide mean and changing only the spatial pattern at weights 0.1, 0.2, 0.3, 0.5 and 1.0. We compared single candidates first and then tested an equal graph/MLP mixture. We selected the full blend on pooled RMSE. The MLP is its own 24-hour refit, independent of the 11 am inference model.

| Controlled comparison | RMSE | MAE |
|---|---:|---:|
| Frozen ensemble | 27.8752 | 15.7775 |
| Change only the statewide mean at 0.5 | 28.1956 | 15.8413 |
| Raw mixture at 0.5 | 28.0699 | 15.7799 |
| Only MLP spatial contribution at 0.25 | 27.7918 | 15.7400 |
| Only graph spatial contribution at 0.25 | 27.7896 | 15.7401 |
| Both spatial contributions at 0.25 each | **27.7461** | **15.7304** |

The 0.3 spatial mixture gave lower MAE (15.7221) but higher RMSE (27.7629). The full blend with one graph seed at a time scored 27.7367, 27.7553 and 27.7607. All three improved on the original. A TCN plus geographic graph at epoch 2 blended separately at weight 0.2 reached 27.7902 RMSE. Its benefit came from spatial adjustment.

### 3. Which signals contribute?

The following ablations keep the original ensemble and shared residual prior fixed. We retrain one neural branch at a time, holding epoch, seeds and mixing coefficients fixed. Graph groups are zeroed to preserve layer dimensions. MLP groups are removed before fitting. The same information can still enter through another branch or the prior. These are conditional effects. See the earlier report for separate ablations of the frozen ensemble.

| Change to full blend | Input count removed | RMSE | Change |
|---|---:|---:|---:|
| Graph hourly sequence | 24 | 27.7384 | −0.0077 |
| Graph previous days | 7 | 27.7675 | +0.0214 |
| Graph summaries | 6 | 27.7228 | −0.0233 |
| MLP station summaries | 6 | 27.7436 | −0.0025 |
| MLP nearest-neighbor features | 3 | 27.8323 | +0.0861 |
| MLP four-hour blocks | 6 | 27.7389 | −0.0072 |
| MLP regional averages | 16 | 27.7534 | +0.0073 |
| MLP previous week | 5 | 27.8332 | +0.0871 |
| Replace graph with dense encoder | — | 27.8929 | +0.1467 |
| Replace graph with TCN + geographic graph | — | 27.7525 | +0.0064 |

The same hourly sequence feeds the graph and several derived summaries, so there is substantial overlap. Neighbor comparisons and weekly history mattered most within the MLP. Based on the single-group results we tested one combined reduction, masking the graph summaries and removing the MLP four-hour blocks. This reached **27.7151 RMSE and 15.7136 MAE**. Its improvement over the full blend was small, with a paired 95% interval for the RMSE change of −0.0695 to +0.0112. The full blend is the more extensively tested configuration across leads.

### 4. Does the fixed blend transfer across leads?

All values below are pooled RMSE / MAE. Refit at each lead, holding the full blend at 0.5 and its geographic branch at epoch 8. The standalone graph column selects the best of epochs 2, 4 and 8 at each lead. The reduced blend was explored only at 24 hours.

| Lead | Ensemble | Previous MLP | Standalone geo | Fixed full blend |
|---|---:|---:|---:|---:|
| 1 h | 18.50 / 8.23 | **18.08 / 8.09** | 18.71 / 8.60 | 18.36 / 8.17 |
| 3 h | 26.82 / 14.08 | 27.01 / 14.79 | **26.13 / 13.86** | 26.54 / 13.91 |
| 6 h | 30.70 / 17.75 | 31.21 / 18.42 | 31.79 / 18.88 | **30.57 / 17.66** |
| 12 h | 29.01 / 16.65 | 29.12 / 16.78 | 29.70 / 17.22 | **28.97 / 16.63** |
| 24 h | 27.88 / 15.78 | 29.06 / 16.43 | 29.34 / 16.73 | **27.75 / 15.73** |

At 3 hours the geographic model improved pooled RMSE by 2.57% at epoch 4 but won only 38 of 91 dates. Its September and October RMSE rose and November fell from 39.53 to 37.61. The paired interval for the overall change spans zero (−1.566 to +0.282). Removing hourly inputs, daily lags or summaries at epoch 4 raised RMSE to 26.836, 26.301 or 26.627 respectively. The fixed blend won 61 dates at this lead. At 1 hour the original MLP remains preferable. At 12 hours the difference is small and the interval also spans zero.

### 5. Day-ahead results and uncertainty

| Method | Overall RMSE / MAE | September | October | November |
|---|---:|---:|---:|---:|
| Persistence | 32.75 / 17.47 | 23.33 / 8.91 | 20.22 / 11.97 | 47.81 / 31.70 |
| Fixed Ridge | 29.58 / 18.16 | 20.34 / 10.35 | 19.36 / 13.46 | 43.06 / 30.81 |
| Original ensemble | 27.875 / 15.778 | 19.207 / 7.619 | 17.881 / 11.182 | 40.715 / 28.684 |
| Full spatial blend | 27.746 / 15.730 | 19.224 / 7.627 | 17.816 / 11.179 | 40.468 / 28.537 |
| Reduced spatial blend | **27.715 / 15.714** | 19.198 / 7.613 | 17.830 / 11.202 | 40.409 / 28.476 |

The reduced blend lowered pooled station RMSE by 0.160 µg/m³ (0.57%) and MAE by 0.064 (0.41%). It improved RMSE in all three months but increased October MAE. November accounts for most of the gain. Weather forecasts could help anticipate large statewide changes. These runs use only the supplied concentrations and station coordinates.

For each paired comparison we resampled 13 circular seven-day blocks 5,000 times with seed 42. Each block preserves all 468 stations and the same dates for both forecasts. The table reports percentile intervals for the change in pooled RMSE. Negative changes favor the candidate. Mapping uses the same all-station inverse-square weights in kilometers on 3,396 points, with coincident stations receiving the entire weight. Map scores are averages of 91 daily values.

| 24-hour forecast | Days with lower RMSE | 95% interval for change | Map RMSE | Pattern correlation |
|---|---:|---:|---:|---:|
| Original ensemble | — | — | 13.673 | 0.6277 |
| Full blend | 57 | −0.247 to −0.024 | 13.613 | 0.6330 |
| Reduced blend | 53 | −0.272 to −0.051 | 13.589 | 0.6333 |

These are descriptive intervals for selected forecasts. The circular resampling joins November to September, and the seasonal shift limits its interpretation. The same 91 days determined the architecture, checkpoint, blending and feature choices. The intervals do not correct for this search. The upstream data have unmarked imputation, and the observed map is interpolated. No hidden December labels were used. Keep the original production files unchanged pending an independent evaluation.

### Reproduce the experiments

Use Python 3.12 from the portfolio directory. Place the Bihar hourly readings, stations and grid CSVs in [data/](data/README.md). The runner uses [prepare.py](prepare.py) to rebuild missing validation arrays and verify their scores against results/comparison.csv. The following commands train and score the experimental models without replacing the production estimators.

```bash
python -m pip install -r requirements.txt
python -m pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python run_graph.py
```

The [runner](run_graph.py) lists every architecture and lead. It runs these stages in order.

1. [Training](graph_experiment.py) writes 19 configurations with three seeds and three checkpoints each. In [results/graph](results/graph/), each lead and model has a CSV for individual seeds plus the prediction average, and an NPZ with validation predictions, target dates and sensor IDs. For example, [24_geo.csv](results/graph/24_geo.csv) and [3_geo.csv](results/graph/3_geo.csv). The peer graph cutoff is covered by regression tests.
2. [Lead evaluation](graph_leads.py) calls the original [lead runner](part3.py) with an optional single-lead return path. It checks recomputed MLP and ensemble metrics against the earlier results and writes [component and lead comparisons](results/graph/leads.csv). It uses frozen validation predictions at 24 hours. The deployed November refits never enter validation.
3. [Conditional ablations](graph_ablate.py) retrain changed branches, check graph seed reproducibility and save [ablation results](results/graph/ablation.csv). The reference for changes in this file is the full blend.
4. [Scoring](graph_scores.py) exports [all averaged checkpoints](results/graph/checkpoints.csv), [all blend combinations](results/graph/blends.csv), [paired comparisons](results/graph/audit.csv), [daily map metrics](results/graph/daily_maps.csv) and `results/graph/reduced24.npz` locally. The grid includes controls and masked inputs for diagnostics. The initial full-model selection excludes masked inputs. The final reduction is a follow-up experiment.
5. [Tests](test_graph_experiment.py) cover the issue cutoff, lag indexing, graph normalization, exclusion of self and future edges, invariance to statewide offsets, and recomputation of every averaged checkpoint score. Run together with the existing forecast tests using `python -m unittest`.

### Use of AI tools

OpenAI Codex transcribed the existing report, implemented and ran the CPU experiments, checked the time cutoffs, compared validation forecasts, and drafted the analysis and README updates.
