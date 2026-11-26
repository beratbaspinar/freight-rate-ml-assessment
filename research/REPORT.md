# Spotter research report

**Recommendation. Keep the locked quarterly Huber–LightGBM hybrid.** Six challengers were run against the same baseline on all 28,890 forward-test loads. The fixed protocol required at least 0.15 percentage points mean MAPE improvement, an upper paired block-bootstrap bound below zero, and guardrails for individual folds, WAPE, RMSE and cold-city performance. No challenger met the primary criterion.

## Evaluation and decision criteria

Fit each model on January–April, January–June and January–August and evaluate every row in the next two months. The three windows have 9,696, 9,671 and 9,523 test loads. Average MAPE across the windows with equal weights. Fit preprocessing, label screening and models on the training side of each window. Observed market features are available in the assessment batch.

The promotion rule was fixed before fitting challengers. A candidate needed a mean MAPE gain of at least 0.15 percentage points and an upper 95% paired block-bootstrap bound below zero for candidate minus reference. The maximum allowed degradation was 0.10 MAPE points in any fold, 0.10 points in mean WAPE, 1% relative in mean RMSE and 0.20 points in matched cold-city MAPE. Among qualifiers, differences smaller than 0.03 MAPE points favored lower operational complexity.

The intervals use 2,000 draws with seed 42. Resample contiguous circular 7-day blocks separately within each fold and keep each sampled day's loads and paired model errors together. Recompute the fold MAPEs and take their equally weighted mean difference. Positive values favor the reference. The intervals describe uncertainty conditional on these historical windows and model procedures. They do not account for multiple comparisons, model refitting uncertainty or transfer to the final months.

## Evidence on the data mechanism

The structural estimates are stable across the three windows. Distance elasticity lies in 0.872–0.873. Reefer is 12.9–13.0% above Dry Van conditional on inputs, Flatbed is 8.1–8.4% above, and 10,000 lb adds about 3%. These are model associations. A log-scale multiplicative structure is plausible.

Log air distance explains 99.85% of log recorded mileage among screened development loads after excluding zero air distance and the recorded mileage floor. Only 3 of 3,947 repeated directed lanes have invariant mileage. This is consistent with an approximate geometric distance plus row-level variation. The supplied coordinates are the basis for these calculations and their correspondence to real city geography is uncertain. Most mileage information is already captured by the measured distance.

Daily market-index means have SD 0.167. Within-day deviations have SD 0.025. A model fit to row-level market features tests inference when only the current load's index is available. In a separate inference-only scenario using a fixed recent level for every future row, the locked model reaches 6.19% MAPE in July–August versus 3.79% with the supplied daily market features. The fixed December chart is a controlled scenario and has no actual December market input.

After fitting price on inputs without calendar features, the difference between the last and first seven daily median residuals in each month implies price increases of 3.48%, 3.67% and 3.83% for March, June and September. Other months range from −0.60% to +1.48%. This supports the quarter-end ramp as a hypothesis from one year of exploratory data. The strength and shape of a December ramp remain uncertain.

Rates in the two extreme groups have median multiples of 0.287 and 3.357 relative to structural estimates on the full development file. In forward testing, the two groups contain 196 low and 206 high outcomes. Together they account for 99.32% of the baseline's squared error. A regularized classifier using only prediction-time inputs achieved ROC-AUC of 0.4974, 0.5157 and 0.4994 in chronological order. Average precision was 1.49%, 1.92% and 1.52% against respective prevalence of 1.29%, 1.38% and 1.51%. This is weak evidence for identifying individual tails with the available design. The generator, label quality and tail predictability remain unresolved.

## Every candidate

- **Locked hybrid** had 3.8722% mean MAPE, 3.7319% mean WAPE and \$625.92 mean RMSE. Fold MAPEs were 3.7619%, 3.7887% and 4.0661%. Pooled MAE was \$89.90.
- **All-label L1 residual tree** had 3.8813% MAPE with a +0.0091-point difference and a paired interval of [+0.0038, +0.0141]. Its WAPE and RMSE were nearly identical. The Huber stage still uses screened labels. This is the closest tested option if the training policy favors keeping all examples in stage two. When the original squared-loss hybrid trained on every label, its fold MAPEs were 4.53%, 4.11% and 4.39%.
- **Row-market hybrid** had 3.8952% MAPE. It gave up 0.0230 points overall and gained 0.0176 points on the matched cold-city stress samples. This is a reasonable candidate for a row-at-a-time interface with a contemporaneous index. The batch contract of the assessment supports the reference.
- **Forward-OOF MAPE scale** had 4.0739% MAPE. The inverse-actual-weighted calibration is optimal for the inner data among scalar multipliers, yet the fitted multipliers of 1.006–1.017 transferred poorly. It improved cold-city MAPE by 0.0708 points and average RMSE by \$1.24.
- **Joint smooth Huber** had 4.2179% MAPE. It used separate radial bases for the two endpoints and spline terms for continuous inputs. Its cold-city mean was 0.0367 points worse. Its worst temporal degradation was 0.7317 points. The smooth design sacrificed accuracy even with an explicit extrapolatable calendar.
- **Forward-OOF residual tree** had 4.7123% MAPE and lost 0.5680 points on cold-city stress samples. The earliest outer fold gives the tree 9,718 inner ordinary rows. March inner forecasts underpredicted the median price by 2.82% in multiplicative terms, while July had a −0.72% actual-to-prediction shift. A tree trained on these residuals can absorb calendar extrapolation errors that the refitted structural model handles differently. This result applies to the tested forward splitting schedule.
- **Forward-OOF RMSE scale** had 4.8308% MAPE. The multiplier range was 1.020–1.029 and the average RMSE gain was about \$1.00. The metric trade-off is unfavorable with the assessment's primary scoring rule unspecified.

## Paired differences and stress checks

The MAPE point estimate and 95% interval for each challenger follow. Cold-city differences use the same reference and a mean over the three matched repeats.

- **All-label L1 residual tree** +0.0091 points, [+0.0038, +0.0141]. Matched cold-city difference +0.0107 points.
- **Row-market hybrid** +0.0230 points, [+0.0094, +0.0357]. Matched cold-city difference -0.0176 points.
- **Forward-OOF MAPE scale** +0.2017 points, [+0.1467, +0.2594]. Matched cold-city difference -0.0708 points.
- **Joint smooth Huber** +0.3457 points, [+0.2446, +0.4571]. Matched cold-city difference +0.0367 points.
- **Forward-OOF residual tree** +0.8401 points, [+0.5798, +1.1007]. Matched cold-city difference +0.5680 points.
- **Forward-OOF RMSE scale** +0.9586 points, [+0.8487, +1.0742]. Matched cold-city difference +0.3218 points.

Reference cold-city MAPE for seeds 42, 43 and 44 was 4.1132% on 2,516 loads, 2.9488% on 1,884 loads, 4.0392% on 2,444 loads, respectively. For the market sensitivity, hold the fitted model fixed and replace both index features with the mean over the final 28 training days. Across the three forward windows, reference MAPE moved from 3.7619% to 4.3276%, 3.7887% to 6.1944%, 4.0661% to 4.3215%, respectively. This scenario changes the inference inputs. The separately trained row-market challenger measures inference with the row's observed index.

## Generalization and reproducibility

All results are development evidence. Sep–Oct was already inspected in the original exploration. For the cold-city stress, eight cities at a time were removed from training. The matched samples contained 2,516, 1,884 and 2,444 loads and overlap across repeats. Same-day features were computed within the scored subset. The stress estimates pertain to sampled development cities. The final file has 1,447 rows touching eight genuinely unseen cities with hidden outcomes. The confidence intervals compare paired historical errors over days, conditional on the data and model procedure.

The reference prediction CSV and model artifacts remain available as originally provided. A clean checkout verifies the tracked forecast contract. Template alignment and December input checks run when their local inputs exist. For the rendered report, use Pandoc 3.9.0.2 and Chrome 158.0.8127.38 from the verified machine or compatible versions. The delivered PDF and Word document are generated from the Markdown report and the checked-in figures.

Run the commands in the [README](../README.md). The [protocol](protocol.md) records the original thresholds and research sources. The comparison and audit Python scripts write only aggregate results. `results/summary.csv` contains pooled metrics, paired intervals and the promotion decision for each candidate. `results/folds.csv`, `results/cold_cities.csv`, `results/diagnostics.json` and `results/mechanism.json` give the supporting evidence. All experiments ran locally with AI assistance. The supplied brief includes the Loom duration and provides no additional AI or research time policy.
