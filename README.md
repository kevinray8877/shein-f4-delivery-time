# SHEIN 2026 AI Innovation Challenge — Track B, F4: When Will the Parcel Arrive?

Predict the total delivery time (pay → sign, in hours) for US cross-border
parcels, at order-inflow time (`issue_time`).

## Approach

- **Quantile regression, not mean regression.** The official score is
  mean-error plus per-carrier penalties for on-time rate below 90% and severe
  overtime (>24h late) above 3%. Predicting the mean gives ~50% on-time and
  catastrophic penalties, so we predict conditional quantiles
  (τ = 0.85 / 0.90 / 0.93 / 0.97, log-hours target) and calibrate per carrier.
- **Per-carrier calibration on the exact score.** Per-carrier τ choice plus an
  additive δ, searched on a held-out window (Sep 11–12) to minimise official
  Score A; the honest score is measured on a separate day (Sep 13).
- **Knowable-day history, no leakage.** A label enters history only on its
  sign day; a parcel's features use only labels signed before its decision
  day. The 43 post-decision stage timestamps are never per-parcel features —
  only historical aggregates keyed by each stage's own completion day.
- **Models:** LightGBM quantile first, sklearn `HistGradientBoostingRegressor`
  (quantile loss) as fallback. The submitted run used the HGB fallback
  (`--force-hgb`) because LightGBM could not import on the run machine
  (missing system `libomp`).

## Honest validation (full data, n = 5,267,074 train)

| Window | Score A | Score B | ME | pen_on | pen_sev |
|---|---|---|---|---|---|
| Search Sep 11–12 (calibrated) | 58.95 | 57.88 | 57.88 | 0.00 | 1.07 |
| **Honest Sep 13** | **74.27** | **62.30** | **62.30** | **0.00** | **11.97** |
| Reference Sep 11–13 | 63.20 | 59.42 | 59.42 | 0.00 | 3.78 |

Honest day: all 8 carriers on-time 92.3%–98.6%; severe overtime 0.7%–4.2%.
Final models trained on all training rows; `submission.csv` has 911,415 rows
(mean 246.3h, median 235.9h, p90 334.4h). See `validation_report.md` for the
full report, including brute-force leakage checks (`test_knowable.py`,
all checks passed) and the label-completeness probe (`probe_labels.py`).

## Reproduce

Data is the official competition package (3GB+, not included here). Place the
code and data files in one folder:

- `run_full.py`, `model.py`, `requirements.txt` (this repo)
- `train_202608_0920.csv`, `test_202609.csv` (official package)
- `train_sample.csv`, `test_sample.csv` (official samples, for the self-check)

```bash
pip install -r requirements.txt
python3 run_full.py --sample --force-hgb        # self-check, ~0.5 min
python3 run_full.py --train train_202608_0920.csv --test test_202609.csv --out submission.csv --force-hgb   # full run, ~26 min
```

Check the output: header exactly `pkg_no,pred_hours`, 911,415 data rows
(`wc -l submission.csv` should be 911416).

Notes:

- Keep `--force-hgb` (submitted path). Without it, LightGBM is tried first
  and needs system `libomp` installed.
- Do not use `--use-catboost` (tested, worse) or `--history-mode paydate`
  (legacy pay-date-keyed history, kept for comparison only).
- Keep `--drop-tail-days 0`: the label probe shows censoring affects only
  ~0.07% of the extreme tail, so truncating recent data has no measurable
  benefit (see `validation_report.md` §0).

## Files

- `model.py` — feature builders (knowable-day history, stage-duration
  history, hierarchical target encoding), quantile models, calibration,
  and the official scoring function.
- `run_full.py` — end-to-end run: fold fit, calibration search, honest
  scoring, final training, prediction, format check.
- `requirements.txt` — pandas, numpy, scikit-learn, lightgbm (lower bounds).
- `validation_report.md` — validation results, verification, probes, and
  experiment findings (multi-fold / LightGBM / 3-day feature / τ=0.99).
- `results_for_doc.md` — numbers and tables used in the solution document.
- `test_knowable.py` — brute-force leakage verification (synthetic + 200
  real rows, including a pandas-3 datetime-resolution regression check).
- `probe_labels.py` — label-completeness probe behind the drop-tail decision.
