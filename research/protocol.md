# Spotter model research protocol

Frozen 26 November 2026 before running challenger experiments. Baseline commit: `2f3f719`. The local brief specifies a 2–3 minute Loom and supplies no AI or research time constraint. Keep all raw data and all experiment execution local.

## Primary evaluation

Re-fit the locked quarterly, quote-off hybrid and each challenger on expanding January–April, January–June and January–August windows. Evaluate every row in the subsequent two calendar months. The primary estimand is the mean of the three fold MAPEs. Also report per-fold and pooled MAPE, WAPE, MAE, RMSE and median APE. All windows are development evidence because the original exploration covered January–October. November–December has no labels available. Do not estimate error on it.

Fit transformations, screens and all model parameters inside the training window. Preserve the batch contract for the reference. Report a no-future-market diagnostic by holding the last 28 training days' market level fixed. Use the most recent fold for three cold-city repeats with seeds 42, 43 and 44, eight cities each. Remove all touching loads from training and score every load touching a held-out city in that fold. Use identical masks across candidates and reference. These are stress tests.

## Fixed experiments

1. Replace the residual tree with a joint Huber regression on the existing structural features and smooth, low-dimensional endpoint effects. Add smooth nuisance terms for distance, weight, market and seasonality. This tests whether the useful signal is largely additive, with spatial interpolation.
2. Replace same-row structural residuals with forward out-of-fold residuals for the existing LightGBM. Train a new structural model on all allowed rows for outer prediction. Use monthly inner folds after two months of warm-up. The out-of-sample residual can include structural extrapolation errors, and the tree gets fewer rows.
3. Fit the existing structural stage on screened training rows and LightGBM with absolute loss on all training residuals. This tests retaining unusual observations in stage two.
4. Fit the locked hybrid using the row market observation only at training and test time, with the training fallback for missing values. This checks the value of same-day feature pooling.
5. Fit scalar MAPE and RMSE calibrations from forward out-of-fold reference predictions within each training window. Use inverse-actual-weighted median and squared-error optimal scale respectively. Compare the effects on all metrics.
6. Test whether the tail is forecastable with a single regularized logistic model on input features. Use fold-trained tail definitions and report out-of-sample PR-AUC and prevalence, with ROC-AUC as a secondary measure. Use this as a diagnostic only.

Use structural coefficient summaries and residuals to examine plausible mechanisms. Full-development descriptive diagnostics may explain results after the fixed comparison. Do not respecify candidates after reading the comparison. Report unsuccessful methods and diagnostics. No external geocoding, ID-based feature, unseen-label lookup or external upload.

## Promotion rule

A challenger must beat the baseline by at least 0.15 percentage points mean MAPE. A paired 95% circular block-bootstrap interval for the difference (7-day blocks within each fold, 2,000 replicates, seed 42, equal fold weights) must have its upper endpoint below zero. Treat this as conditional historical uncertainty rather than independent confirmation or a multiplicity-adjusted test. No fold may worsen by more than 0.10 MAPE points. Mean WAPE may worsen by at most 0.10 points and mean RMSE by at most 1% relative. Matched mean cold-city MAPE may worsen by at most 0.20 points. Among qualifiers, use the lowest primary MAPE and prefer lower operational complexity for differences under 0.03 points. Otherwise keep the locked model.

## Implementation and verification

Run this as a separate research command in the research worktree, with a fixed version record and aggregate-only outputs. Verify baseline scores, row counts and test-label independence. Observe the existing clean-checkout failure before fixing the submission tests. Validate both the no-data and full-data paths. Rebuild and inspect the report in this worktree, preserving the original prediction and model artifacts. Document exact runtime dependencies and a repeatable scorer and report workflow. Publish no branches or files from this run.

## Method references

- [Hyndman and Athanasopoulos, time series cross-validation](https://otexts.com/fpp3/tscv.html)
- [de Myttenaere et al., Mean Absolute Percentage Error for regression models](https://arxiv.org/abs/1605.02541)
- [scikit-learn, radial basis kernels](https://scikit-learn.org/stable/modules/metrics.html#rbf-kernel)
