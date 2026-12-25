# SOFTT Green AI experiments

Reproducible research for **Accuracy Budgets and Routing Overhead in Green Edge AI for Environmental Sensor Networks** by Abeer Saleh Alshammari and Ahmed Khalid Zaalan.

**Status:** accepted to ICAIIC 2027; the camera-ready version is in preparation.

## Run the experiment

Use Python 3.12 and an isolated environment:

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python download_data.py
python experiment.py
python tune_boosting.py
python revision_experiments.py
```

The download script fetches the original public archive, verifies SHA-256, and stores it as `data/beijing.zip`. No credentials or Kaggle account are required. Data are not included in Git to avoid duplicating the upstream archive.

## Data provenance

S. Chen, **Beijing Multi-Site Air Quality**, UCI Machine Learning Repository, 2017. DOI: [10.24432/C5RK5G](https://doi.org/10.24432/C5RK5G). License: **CC BY 4.0**.

Official source: https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data

SHA-256 of the downloaded archive:
`b04da438b2f331ac0ffd45aebdfec0d20d2367feb5f6948c4b1f7ce1191e33c4`

The source has 420,768 hourly records across 12 monitoring stations. The experiment retains 409,180 current/next-hour pairs with observed PM2.5 and an exactly one-hour target interval. It forecasts next-hour PM2.5 from current observations and historical lags.

## Chronological methodology

| Target partition | Period | Eligible pairs |
|---|---|---:|
| Training | Before 2015 | 188,119 |
| Validation | 2015 | 102,193 |
| Test | 2016–2017 | 118,868 |

Models: persistence; median-imputed/scaled ridge; histogram gradient boosting; and a volatility-gated ridge/boosting cascade. Thresholds are selected on validation MAE allowances of 0%, 2%, 5%, and 10%. Validation allowances are not guaranteed future error bounds. No future target or backward-filled value is used as a feature.

Controls include 30 random-routing seeds matched to realized test invocation probability, station-level metrics, and 2,000 paired daily-cluster bootstrap resamples. Random gates are descriptive controls, not independent model-training replications. The test set has already been inspected; changes inspired by its results require transparent exploratory labeling.

## Results of the revised paper

| Policy | Test MAE | Test RMSE | Larger-model calls | Median batch ms | Mean single-record ms |
|---|---:|---:|---:|---:|---:|
| Persistence | 10.072 | 20.048 | 0% | 0.1 | 0.003 |
| Ridge | 10.233 | 19.153 | 0% | 55.6 | 0.379 |
| Boosting | 9.748 | 20.131 | 100% | 553.6 | 1.015 |
| Tuned boosting | 9.302 | 18.800 | 100% | 1410.9 | 2.490 |
| Ridge-boosting gate, 2% (wrapper) | 9.902 | 20.166 | 82.8% | 559.0 | 1.275 |
| Ridge-boosting gate, 2% (gate-first) | 9.902 | 20.166 | 82.8% | 482.2 | 1.006 |
| Persistence-tuned gate, 2% | 9.460 | 18.929 | 49.0% | 703.8 | 1.297 |
| Persistence-tuned gate, 5% | 9.741 | 19.264 | 11.3% | 164.9 | 0.290 |

Errors are in µg/m³. Times are from one CPU host with one thread; they are not edge-device latency.

- **Persistence replaces ridge** at the 5% allowance once it is a candidate.
- **Ridge-boosting routing gains little:** 17.2% of calls are avoided, batch time changes little, and random routing is more accurate.
- **Persistence-tuned routing works:** the 2% gate avoids 51% of calls, halves batch time, raises test MAE by 1.7%, and beats random routing.

### Timing correction

`experiment.py` passes boosting a column-major array but passes the cascade a row-major subset, on which the same predictor is markedly slower. The batch times in `results/metrics.csv` and `results/run.log` come from that script and are kept as the original record. They should not be used to compare the cascade with boosting. `revision_experiments.py` gives every policy the same layout; its times are in `results/revision.json`.

The revision analyses were added after the test set had been inspected. Their selection used only 2013-2015 data, but they should be read as exploratory.

**No physical energy or carbon measurement was performed.** The energy model is an analytical sensitivity analysis. No radio link or live network was evaluated.

## Files and reproduction outputs

- `experiment.py`: original benchmark; complete executed training, validation, inference timing, controls, and uncertainty analysis.
- `download_data.py`: checksum-verified UCI download.
- `results/metrics.csv`, `station_metrics.csv`, `validation_sweep.csv`: original tabular outputs.
- `results/metadata.json`, `numerical_versions.json`: dataset checksum, model/split details, bootstrap intervals, and numerical environment.
- `results/run.log`: original execution output.
- `results/test_predictions_sample.csv`: first 100 saved predictions for easy inspection; **not used to recompute pooled metrics**.
- `experiment.py` regenerates the full 118,868-row `results/test_predictions.csv.gz` locally. Its checksum is recorded in `results/full_predictions_manifest.json`.
- `tune_boosting.py`: selects the tuned boosting model using 2013-2014 data only; output in `results/tune_boosting.csv`.
- `revision_experiments.py`: persistence as a candidate, tuned model, layout-matched and gate-first timing, single-record latency, threshold stability, and tail error; output in `results/revision.json`.
- `revision_common.py`: shared data preparation for the two scripts above.
- `make_figures.py`: regenerates the paper figures from the saved results.

Run `python make_figures.py` to redraw the figures. Do not mix timings from different hosts.

## Limitations

Saved full predictions were checked against every reported pooled MAE and RMSE. Only one dataset and one primary chronological split were used. Learned gates, additional rolling origins, edge devices, and hardware power measurement remain untested.
