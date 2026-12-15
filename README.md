# TMI

**Detecting and Characterizing Carrier-Fishing Vessel Transshipment Patterns in the East China Sea Using VMS Trajectories**

TMI identifies potential transshipment interactions from paired vessel monitoring system (VMS) trajectories. It aligns carrier positions to fishing-vessel report times, assembles close encounters across spatial grid cells and screens each event using distance, relative speed and heading differences.

## Scripts

| File | Purpose |
| --- | --- |
| `TMI.py` | Core TMI algorithm for identifying carrier–fishing vessel interactions using PySpark. |
| `parameter_calibration.py` | Gaussian mixture models of reported carrier speeds, vessel-blocked validation, duration thresholds, kinematic distributions and spatial spans (Tables 2–3). |
| `method_comparison.py` | Regional baseline, TMI and Miller/Boerder-style encounters, including temporal overlap for the same vessel pair (Table 5). |
| `sensitivity_analysis.py` | Proximity, duration, speed and tolerance tests, plus PCHIP alignment on fixed candidate events (Tables 6–10). |
| `performance_evaluation.py` | Reviewer agreement, post-stratification weights, classification metrics and confidence intervals (Tables 4 and S2). |
| `spatiotemporal_analysis.py` | Grid-level hours, overlap of the highest-ranked cells, monthly carrier participation and voyage-level statistics (Figures 9–14). |

## Input data

The VMS input is a Parquet dataset with one row per vessel and observation time. Include coastal records so that re-entry into the coastal zone separates offshore voyages.

| Field | Definition |
| --- | --- |
| `vessel_id` | Stable vessel identifier, unique across both groups |
| `role` | `carrier` or `fishing`. The latter includes refrigerated vessels and all other non-carriers. |
| `vessel_type` | Vessel category, e.g. `trawler` or `refrigerated` |
| `timestamp` | Study-local clock time as `YYYY-MM-DD HH:MM:SS`, without a time-zone offset |
| `lon`, `lat` | Longitude and latitude in decimal degrees |
| `speed`, `course` | VMS-reported speed in knots and course in degrees |
| `coast_nmi` | Distance to the coastline in nautical miles, computed beforehand from the coastline used for the study |

The study covers September through May in three fishing seasons beginning in 2015, 2016 and 2017. September 2015 is reserved for calibration. Method comparisons, sensitivity tests, visual evaluation and voyage summaries use the remaining 26 months. Spatial and monthly summaries include all 27 months.

## Outputs

`TMI.py` takes the input dataset and a new output directory as positional arguments. It writes four Parquet datasets. The analysis scripts take the same output directory as their first argument and write CSV summaries in separate subdirectories. Use a shared filesystem path accessible to Spark and Python.

- `tracks` contains offshore tracks by vessel role and voyage.
- `events` contains event statistics from five minutes onward for duration analyses. The regional baseline uses events lasting at least 15 minutes.
- `points` contains aligned observations for the regional baseline.
- `retained` contains events meeting the primary duration and kinematic criteria.

For visual evaluation, supply a second argument to `performance_evaluation.py` with the path to a CSV containing `event_id`, `reviewer_a`, `reviewer_b` and `adjudicated`. Use the candidate IDs from `events`. A value of 1 indicates visual plausibility and 0 indicates a negative assessment. Adjudication is required when the two reviewers disagree. The review sample must cover every populated stratum.

## Data availability

The original vessel-level VMS records are subject to confidentiality and data-use restrictions. This repository contains code only. Vessel trajectories, derived event records and individual review labels are excluded.
