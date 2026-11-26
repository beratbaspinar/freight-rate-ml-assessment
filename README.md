# Freight Rate Prediction

Predicts `posted_rate` for 12,000 freight loads dated November–December 2025, using 48,000 labelled loads from January–October 2025.

The number reported here is computed on every forward-test row. On 28,890 rows the locked model has MAPE **3.87%**, MAE **$90**, RMSE **$626**, median APE **1.29%**, WAPE **3.73%**, and **97.8%** of rows within ±5%. About 1.4% of labels sit several times away from the fitted rate, and they dominate MAE and RMSE. A diagnostic that sets those rows aside has MAPE near 1.5%. That diagnostic was not used to choose the model.

Folds 1 and 2 (May–June, July–August) selected the model. Their mean MAPE is 3.78%. Fold 3 (September–October) scores 4.07% and was already visible during exploration, so it is not an untouched test. The write-up is `reports/report.pdf` and `reports/report.docx`.

![December chart](scorer_results/candidate_december.png)

## Data files

The company CSVs are not in this repository. Keep them locally, in `data/`:

| File | Role |
|---|---|
| `data/train_test.csv` | 48,000 labelled loads, January–October 2025 |
| `data/validation.csv` | 12,000 unlabelled loads, November–December 2025 |
| `data/validation_predictions_template.csv` | `load_id` order for the submission |
| `data/december_chart_inputs.csv` | Lexington → Fort Wayne, one row per day in December |

`score.py` ships with this repo and is the organiser's checker. It was not modified. A local copy of the brief and the CSVs can live in `company_materials/`; that folder is gitignored.

## Run

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python -m freight_rate all
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs.csv
pytest -q
```

`python -m freight_rate all` takes a few minutes. It runs, in order:

1. `select` — 16 configurations on folds 1 and 2, all rows, seed 42. Writes `artifacts/model_selection.csv` and `artifacts/model_selection.json`.
2. `backtest` — the locked model and the comparison models on all three folds, every test row. Writes `artifacts/backtest_results.csv`, `backtest_summary.csv` and `backtest_predictions.csv.gz`.
3. `predict` — fits on the labelled file, writes `validation_predictions.csv` and fills `predicted_rate` in `data/december_chart_inputs.csv`. Also writes `artifacts/model.joblib`, `model_info.json` and `december_detail.csv`.

The December file holds the market level at the mean of the last 28 training days. A sensitivity that uses December market values from `validation.csv` is stored in `artifacts/december_detail.csv` and is not submitted.

`diag_*` columns drop a post-hoc tail. They are not the score.

Rebuild the report with `python reports/make_figures.py && ./reports/build_report.sh` (pandoc, and Google Chrome for the PDF).

## Model

A Huber regression of log(rate) carries distance, equipment, the daily market level, a quarterly step and a quarter-end ramp. LightGBM learns the residual from coordinates and from calendar fields that recur. It does not see month or day of year. `quote_signal` was compared and left out: on the selection folds it did not improve all-rows MAPE. The lock rule prefers the simpler model within 0.15 MAPE points of the best cell.

Preprocessing that is estimated from data — weight medians, the market fallback, the scaler, the label screen, the Huber fit and the tree — is fit on each fold's training rows only.

## Layout

```
src/freight_rate/
  config.py       paths and constants
  data.py         load, train-only preparation, December frame
  features.py     structural terms and tree features
  models.py       baseline, structural, LightGBM, hybrid
  evaluation.py   metrics and forward folds
  selection.py    the grid and the lock rule
  pipeline.py     select, backtest, predict
  __main__.py     CLI: select | backtest | predict | all
tests/            fold isolation, leakage, full scoring, submission format
reports/          report source, figures, PDF and DOCX
score.py          organiser's checker, unchanged
```

`score.py` checks file formats and draws the December chart. It does not score accuracy. The printed line after a successful run is: `Final validation metrics are calculated by Spotter after submission.`
