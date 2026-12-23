# Local inputs

Use the original CSVs from the CS771 Mini-Project 1 course package. Copy them unchanged into this directory. The repository excludes observations and sensor metadata. If you do not have the course data, the [aggregate results](../results/) and [experiment log](../EXPERIMENTS.md) are available for review.

| Filename | Contents |
|---|---|
| `bihar_pm25_hourly_jan_nov_2024.csv` | 8,040 rows of hourly readings. The first column is `timestamp` in local IST, followed by 468 string station IDs. |
| `bihar_stations.csv` | Station coordinates keyed by `sensor_id`, with latitude and longitude in degrees. |
| `bihar_grid_005deg.csv` | 3,396 interpolation locations with grid IDs and coordinates. |
| `bihar_boundary.csv` | Ordered state boundary for plotting. |
| `kanpur_pm25_raw_jul_aug_2026.csv` | 15-minute UTC grid with coordinates and PM2.5 columns for 76 sensors. |

Inference training uses the Bihar hourly readings and station metadata. The Kanpur audit uses only the raw Kanpur file. The boundary file is optional for plotting. Graph training and scoring need hourly Bihar readings, station coordinates and grid locations. The Kanpur data never enter a Bihar forecast. The Bihar observations were gap-filled upstream without flags.
