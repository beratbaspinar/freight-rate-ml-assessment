---
title: "Freight Rate Prediction — ML Engineer Assessment"
subtitle: "Approach, validation design and December forecast"
author: "Berat Başpınar"
date: "26 November 2026"
---

# 1. Summary

The task is to predict `posted_rate` for 12,000 loads dated November–December 2025, from 48,000 labelled loads dated January–October 2025.

The rate is close to log-linear in distance, with stable equipment shifts, a daily market level, and a calendar pattern: the level steps at quarter boundaries and rises through March, June and September. A hybrid uses that structure. A Huber regression on log(rate) carries the terms that have to be evaluated after October. LightGBM fits the residual, using coordinates and calendar fields that recur, and no absolute date.

**Headline, every test row.** On 28,890 forward-test rows the locked model has MAPE 3.87%, MAE $90, RMSE $626, median APE 1.29%, WAPE 3.73%, and 97.8% of rows within ±5%. The mean is pulled by 1.4% of labels that sit several times away from the fitted rate. On the other rows, MAPE is about 1.5%. That second number is a diagnostic. It is not the score, and it was not used to choose the model.

Folds 1 and 2 (May–June and July–August) were the selection window. Their mean MAPE is 3.78%. Fold 3 (September–October) scores 4.07%. Fold 3 was visible while the quarterly terms were being specified, so it is a reported check, not an untouched test.

The December chart holds the lane, the equipment, the weight and the market level fixed. Only the date changes. The submitted rates run from $837 on 1 December to $868 on 31 December.

# 2. The data

| | `train_test.csv` | `validation.csv` | `december_chart_inputs.csv` |
|--------------------|--------------------------|-------------------------|-----------------------------|
| Rows | 48,000 | 12,000 | 31 |
| Dates | 2025-01-01 – 2025-10-31 | 2025-11-01 – 2025-12-31 | 2025-12-01 – 2025-12-31 |
| Label | `posted_rate` | hidden | to fill |
| Cities | 64 | 72 (8 never seen in training) | Lexington → Fort Wayne |

Columns on a load are origin and destination with coordinates, `distance`, `equipment` (Dry Van 57%, Reefer 25%, Flatbed 18%), `weight`, `date`, `market_index` and `quote_signal`. The December file has lane, distance, equipment, weight and date only.

Each city has one fixed coordinate pair, and some pairs are far from the real city (Los Angeles is stored at 28.57°N, 116.70°W). The model uses the coordinates as given. It does not look up real geography, and it never uses the city name. That matters for the 1,447 validation loads that touch Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk or San Diego.

# 3. What the exploration showed

![Figure 1. Rate against distance, and the separate cluster of labels.](figures/fig1_rate_structure_and_outliers.png)

1. **Distance dominates.** On the final structural fit, the distance elasticity is 0.87. Longer hauls are cheaper per mile.
2. **Equipment, weight and the daily market are stable multipliers.** Reefer is about +12.9% and Flatbed about +8.3% over Dry Van. Weight is about +3.0% per 10,000 lb. A 10% higher daily `market_index` is about +1.5% on the rate. Within a day the index is a level plus small noise, so the model uses that day's mean.
3. **Calendar structure remains after the market is controlled** (Figure 2). Rates step up at quarter starts and rise through the last month of each quarter. December is such a month. This shape was read off the full January–October series, which is why September–October is not treated below as a fresh test.
4. **Origin coordinates still move the residual by a few percent** (Figure 3). The tree's gain is concentrated on latitude and longitude.
5. **`quote_signal` is a weak feature.** Models with it and without it are compared in §6. The locked model does not use it.

![Figure 2. Daily market index, and the residual of a fit with no time terms. Quarter-end months are shaded.](figures/fig3_time_structure.png)

![Figure 3. Pickup residual after distance, equipment, weight and market.](figures/fig4_geography.png)

# 4. Data handling

![Figure 4. Recorded weight, and the row counts in the table below.](figures/fig2_data_quality.png)

| Issue | Rows (train / validation) | Treatment |
|-----------------------------|----------------------|-------------------------------------------------|
| Label far from a structural fit | 677 / unknown | Two-pass screen, \|log residual\| > 0.4. Dropped from the fit only. Every test row is still scored. |
| Negative weight | 292 / 145 | Replaced by the absolute value and flagged. Consistent with a sign error; the file does not prove that. |
| Missing weight | 300 / 165 | Equipment median from the training window, then the global training median. Flagged. |
| Weight at 47,500 lb | 1,191 / 297 | Kept and flagged. |
| Missing `market_index` | 374 / 249 | Same-day mean inside the frame being transformed. A date with no observations uses the training fallback. |
| Distance at 70 miles | 48 / 21 | Kept. The tree also sees great-circle miles and a floor flag. |

Learnable steps are fit on the training side of each split: equipment weight medians, the market fallback, the Huber scaler and coefficients, the label screen, and the tree. The screen does not read the test labels. The same-day market mean is computed inside the frame being transformed, so a validation day uses that day's own `market_index` values. Those are features, not labels.

The same-day mean assumes batch inference. Scoring a load uses every `market_index` on that date in the frame, including the other loads. A one-load forecast, made before the rest of that day's index values are known, would not have this feature. The validation predictions use it. The December chart does not: those rows have no `market_index`, and the level is the training constant described in §8.

The 0.4 threshold sits in the gap between ordinary residuals and a separate cluster (roughly 0.2–0.5× or 2–5× the fitted rate). It was chosen by looking at that gap in the training labels, then applied unchanged inside each fold. A classifier on the features was not strong evidence that these rows are unpredictable, so the report does not claim that. They are left out of the fit because a log-error loss would be dominated by them. They stay in the published error.

# 5. Validation

## 5.1 Why the split is by time

The task is a forecast: train through 31 October, predict 1 November–31 December. A random split would put the same days on both sides and would not test extrapolation of the price level.

## 5.2 Folds

![Figure 5. Folds 1–2 are the selection window. Fold 3 is reported and was not used to choose the model.](figures/fig5_backtest_design.png)

| Fold | Train | Test | Role |
|------------|------------------|-------------------|---------------------------------------------------|
| 1 | Jan–Apr | May–Jun | Selection. The test window contains a quarter-end month. |
| 2 | Jan–Jun | Jul–Aug | Selection. The market falls from about 1.26 to about 0.95. |
| 3 | Jan–Aug | Sep–Oct | Reported only. Used during exploration, so not an untouched test. |
| Final | Jan–Oct | Nov–Dec | The submission. Labels are hidden. |

Primary metrics on every test row: MAPE, MAE, RMSE, median APE, WAPE, and the share within ±5%. WAPE is the sum of absolute errors divided by the sum of actual rates.

The artifacts also contain a secondary slice, `diag_*`. It drops test rows whose absolute log residual against a structural fit on the training window exceeds 0.4, and building that slice reads the test label. Those rows stay inside the primary metrics and inside the selection score. Selection calls the evaluation with `diagnostic=False`, so the slice is not computed there and nothing is subtracted from the score.

## 5.3 How the model was chosen

`python -m freight_rate select` scores a fixed grid on folds 1 and 2 only: quarterly or linear trend, `quote_signal` on or off, 15 or 31 leaves, 400 or 800 trees. Other LightGBM settings stay at the defaults in `models.py` (learning rate 0.03, `min_child_samples` 40, subsample 0.8, `colsample_bytree` 0.8, `reg_lambda` 1, seed 42).

The lock rule was written down before this run. Take the lowest mean all-rows MAPE. Among configurations within 0.15 MAPE points of it, prefer `quote_signal` off, then a linear trend, then fewer leaves, then fewer trees.

The best cell is quarterly, `quote_signal` off, 31 leaves, 800 trees, at 3.72% on the selection folds. The linear models sit outside the 0.15 band (best linear cell 3.96%). Inside the band, the rule keeps the quarterly trend, drops `quote_signal`, and takes 15 leaves and 400 trees. That cell scores 3.78% on the selection folds, 0.06 points behind the best cell. Fold 3 was not an input to this choice. The grid is in `artifacts/model_selection.csv`.

# 6. Model

## 6.1 Structural stage

Huber regression of log(rate), after `StandardScaler`. The scaler and the coefficients are fit on the rows that remain after the training-window screen. Coefficients below are translated back to the original units. They come from the final fit on 47,323 rows.

log(rate) = 1.463 + 0.873·log(distance) + 0.121·Reefer + 0.080·Flatbed + 0.156·log(market_index of the day) + 0.030·weight/10,000 + 0.018·Q + 0.054·ramp

`Q` is 0 in 2025 Q1, 1 in Q2, 2 in Q3 and 3 in Q4. `ramp` is 0 in the first two months of a quarter and equals day / days-in-month in March, June, September and December. Dry Van is the base equipment. The locked model has no `quote_signal` term.

Huber's loss is quadratic for small residuals and linear outside a threshold. In scikit-learn that threshold is epsilon × scale_, not epsilon. Here epsilon is 1.35 and the estimated scale is 0.0224, so the linear region starts at 0.0302 in log(rate), about 3.1% in rate. Of the 47,323 rows used in the fit, 16,890 (35.7%) fall in that region. The 677 far labels were removed before this fit, so this count is among the rows that were kept.

## 6.2 Residual stage

LightGBM is trained on the in-sample log residual, log(y) − s(x), from the same rows the structural model just fit. The prediction is exp(s(x) + g(z)). Because the residual is in-sample, the tree sees errors from rows that also determined s. That is a limitation. The tree was not cross-fitted.

The tree does not receive month, day of year, or days since the origin. A split on those fields cannot place November and December anywhere except the October leaves. It does receive day of week, day of month, month within the quarter, days to quarter end, the ramp, coordinates, distance, equipment, weight and the daily market level. Most of its gain is on the coordinates.

The saved booster carries the locked settings rather than the library defaults: 400 trees, 15 leaves, learning rate 0.03, `min_child_samples` 40, subsample 0.8 with `subsample_freq` 1, `colsample_bytree` 0.8, `reg_lambda` 1, seed 42. All 400 trees have exactly 15 leaves, and the smallest leaf has 40 rows, so both the leaf cap and the row floor bind. Each tree's root count is about 80% of the fit rows, in line with the subsample.

# 7. Results

![Figure 6. All-rows MAPE. The bar is the mean of three folds. The highlighted model was locked on folds 1 and 2.](figures/fig6_model_comparison.png)

Means below are the mean of the three fold scores. Every test row is included. RMSE is almost the same for every model because the far labels dominate a squared error.

| Model | MAPE | MAE | RMSE | MedAPE | WAPE | Within ±5% |
|----------------------------------|---------:|---------:|---------:|-----------:|---------:|-------------:|
| **Hybrid, quarterly, quote off (locked)** | **3.87%** | **$90** | **$626** | **1.29%** | **3.73%** | **97.8%** |
| Hybrid, quarterly, quote on | 3.87% | $90 | $626 | 1.28% | 3.74% | 97.2% |
| Hybrid, linear, quote on | 3.99% | $93 | $625 | 1.36% | 3.86% | 96.3% |
| Hybrid, linear, quote off | 4.04% | $93 | $625 | 1.46% | 3.88% | 96.9% |
| LightGBM only, month + day of year | 4.60% | $107 | $630 | 1.96% | 4.45% | 91.5% |
| Structural only, quarterly | 5.08% | $113 | $630 | 2.36% | 4.67% | 84.8% |
| Structural only, linear | 5.16% | $114 | $629 | 2.40% | 4.73% | 83.6% |
| LightGBM only, no absolute time | 5.29% | $126 | $636 | 2.85% | 5.23% | 82.1% |
| Median $/mile by equipment and distance band | 6.84% | $157 | $645 | 4.14% | 6.50% | 60.6% |

Locked model, by fold, every test row:

| Fold | Rows | MAPE | MAE | RMSE | MedAPE | WAPE | Within ±5% |
|-----------------|-----------:|----------:|---------:|----------:|------------:|----------:|--------------:|
| 1 May–Jun | 9,696 | 3.76% | $90 | $629 | 1.27% | 3.66% | 98.0% |
| 2 Jul–Aug | 9,671 | 3.79% | $87 | $619 | 1.27% | 3.67% | 97.8% |
| 3 Sep–Oct | 9,523 | 4.07% | $92 | $630 | 1.33% | 3.86% | 97.6% |

Pooled over all 28,890 rows: MAPE 3.87%, MAE $90, RMSE $626, median APE 1.29%, WAPE 3.73%, 97.8% within ±5%. The secondary slice from §5.2, which is not part of this score, has MAPE 1.48%, 1.50% and 1.54% on the three folds.

The same locked hyperparameters, scored on every test row, with the training screen turned off:

| Fold | Far labels kept in training | MAPE | MAE | RMSE | MedAPE | WAPE | Within ±5% |
|---------|-------------------:|----------:|---------:|----------:|------------:|----------:|--------------:|
| 1 | 275 of 19,110 | 4.53% | $107 | $632 | 1.87% | 4.34% | 90.1% |
| 2 | 400 of 28,806 | 4.11% | $94 | $620 | 1.54% | 3.95% | 95.5% |
| 3 | 533 of 38,477 | 4.39% | $100 | $631 | 1.58% | 4.17% | 94.7% |

Keeping those training rows raises the all-rows error on every fold. The locked model still drops them from the fit only. The numbers above are in `artifacts/training_label_screen.csv`.

Every city in the labelled file appears on 1 or 2 January. In each forward fold, every test load's pickup and delivery already occur in that fold's training window, so the unseen-city slice has 0 rows and the seen-city slice is the full test set in the table above. The eight cities absent from the whole training file are Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk and San Diego, on 1,447 validation loads. Those labels are hidden, and no error is reported for them.

`quote_signal` does not earn its place. At the locked tree size, quarterly with the feature scores 3.81% on the selection folds and quarterly without it scores 3.78%. Across all three folds the two means are 3.87% and 3.87%. The simpler model is the one without it.

The quarterly trend earns its place on fold 2. A linear trend fitted through the rising first half of the year scores 4.32% MAPE there, against 3.79% for the quarterly form. Fold 1 does not show the same gain: linear is slightly better on May–June (3.70% against 3.76%). A structural model fit only through April still under-predicts the 4,720 ordinary June rows by about 1.2% in log rate, and that gap stays through the month. The ramp is a useful extrapolation into July–August and into December. It is not a finished description of a quarter-end month.

A tree with month and day of year beats a tree with no time features (4.60% against 5.29%, and 6.25% on fold 3 for the tree with no time features). Both lose to the hybrid, which is the reason the time terms sit in the linear stage.

![Figure 7. Fold 3, every row. Far labels are marked on the left. The boxes on the right omit them.](figures/fig7_fold3_diagnostics.png)

The submitted model is fit on the 47,323 training rows that pass the screen. The 12,000 validation predictions have median $2,069, from $196 to $7,026.

## 7.1 Follow-up model comparison

The locked hybrid was retained after six challengers were evaluated on the same 28,890 rows. The fixed rule required a gain of at least 0.15 percentage points in mean MAPE, a paired 95% interval below zero and safeguards for individual folds, WAPE, RMSE and unseen cities. The closest challenger, an L1 residual tree trained on all labels, scored 3.8813% versus 3.8722%. Its MAPE difference was +0.0091 points, with a 7-day block-bootstrap interval of [+0.0038, +0.0141].

The tested forward cross-fitted residual tree scored 4.7123% MAPE and lost 0.568 points in city holdouts. Early structural forecasts had a different error profile from those of the outer fit. A residual tree trained on those earlier errors can inherit their calendar bias. The regularized classifier for extreme outcomes had ROC-AUC 0.497–0.516. The 402 extreme outcomes accounted for 99.32% of squared error, including every row in the score.

In three September–October stress repeats, eight cities at a time were withheld from training. Final November–December city outcomes remain unknown. Using a single recent market level in place of the available daily inputs raised the July–August MAPE from 3.79% to 6.19%. The technical appendix at `research/REPORT.md` gives all six challenger scores and intervals, matched city results, market scenarios and remaining limitations.

# 8. December

The chart below is the file written by the supplied `score.py`. Both submission files passed its checks. `score.py` was not modified.

![Figure 8. December chart written by score.py.](../scorer_results/candidate_december.png)

The chart file has no coordinates and no `market_index`. Lexington and Fort Wayne coordinates come from the training rows. The market level is the mean of the daily mean `market_index` over the last 28 training days, 4–31 October, which is 0.955. It is a constant. Lane, distance, equipment and weight are the constants already in the file. The locked model does not read `quote_signal`. The only thing that changes from row to row is the date, through `Q` (fixed in December), the ramp, and the recurring calendar fields.

The submitted rate goes from $837.00 on 1 December to $867.94 on 31 December.

Using each December day's mean `market_index` from `validation.csv` instead moves the same lane between $825 and $877. That series is in `artifacts/december_detail.csv` and in Figure 9. It is not the submitted chart. The December file does not contain those values, and the chart caption says only the date changes.

![Figure 9. Submitted December path, with the market level held fixed, and the sensitivity that uses validation-day market levels.](figures/fig8_december_explained.png)

# 9. Limitations

* There is no untouched test. The quarterly shape was specified after seeing January–October, including the months in fold 3. Folds 1 and 2 are the selection score (3.78% MAPE). Fold 3 (4.07%) is a check on a window that was already inspected.
* The label-gap threshold was set from the training labels, then frozen. It is not re-chosen inside each fold.
* The residual tree is fit on errors from the same rows used by the structural stage. The forward cross-fitting result applies to the tested schedule.
* One year cannot separate a quarter-end ramp from a one-off pattern in March, June and September. The June check above is the evidence that the ramp does not transfer cleanly.
* The December market level is the late-October level, held flat. If December's market moves the way November–December does in the validation file, the lane moves by more than the submitted chart shows. The validation predictions themselves use each day's mean `market_index` across that day's validation batch.
* If the hidden labels contain a similar far cluster, RMSE near $600 and MAPE near 4% is the relevant expectation. A filtered error near 1.5% describes the ordinary rows only.
* The organiser's scoring metric is not stated. These six numbers are reported so the result does not depend on picking the flattering one.

# 10. Reproducing this

The raw CSVs and the assessment brief are local. They are not part of the git history. Place them as in the README, then:

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m freight_rate all
python score.py --predictions validation_predictions.csv \
                --december-predictions data/december_chart_inputs.csv
pytest -q
```

`all` runs selection, then the comparison backtest, then the final fit and both submission files. Seed 42. Runtime is a few minutes.
