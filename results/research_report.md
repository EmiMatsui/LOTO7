# LOTO7 prediction experiment

## Conclusion

**No model reliably outperformed random prediction.** After correcting for multiple comparisons, none beat random on matching numbers, log loss or Brier score in the final test period.

- The best model on matches was **Multilayer perceptron** with 1.425 per draw. Random
  tickets average 1.3243. Picking the best of 20 methods
  by luck alone scores at least this well with probability 0.87.
- The lowest log loss belonged to **Uniform random**. On validation the choice
  was **Stacking ensemble**.
- Of 57 tests of models against random, 0 had a raw p below 0.05
  and 0 did after Holm correction.
- Repeating model selection with a faster subset of the models gave a best score of
  1.396 on the real draws and 1.449 on average over 60 simulated
  fair lotteries. 85% of the fair lotteries scored at least as well as the real one.

**What this test could detect.** With 106 test draws, one test has an 80% chance
of detecting a gain of about 0.23 matches per draw. Smaller
effects cannot be ruled out, but nothing here supports one.

## Data

709 draws from 2013-04-05 to 2026-12-25
(0 rows excluded, 0
draw numbers missing).

| Period | Draws | From | To |
|---|---|---|---|
| Training | 496 | 2013-04-05 | 2022-11-11 |
| Validation | 107 | 2022-11-18 | 2024-11-29 |
| Test | 106 | 2024-12-06 | 2026-12-25 |

Sales, prizes, carryover and ball set are published with or after the draw they describe. They are
not used as features.

## Do the draws look random?

0 of 465 tests were significant after Holm correction within their
family. 15 had a raw
p below 0.05; about 23 would be expected by chance.

| Family | Tests | Raw p < 0.05 | After Holm | After BH |
|---|---|---|---|---|
| Autocorrelation of each number and lag | 370 | 13 | 0 | 0 |
| Frequency of each number | 37 | 1 | 0 | 0 |
| Runs test of each number | 37 | 0 | 0 | 0 |
| Whole history | 21 | 1 | 0 | 0 |

| Test | Observed | Expected if fair | p | p (Holm) |
|---|---|---|---|---|
| Number frequencies (chi-squared) | 33.873 | 36.234 | 0.580 | 1.000 |
| Largest number count | 157.000 | 157.096 | 0.508 | 1.000 |
| Smallest number count | 116.000 | 111.982 | 0.439 | 1.000 |
| Pair co-occurrence spread | 598.709 | 645.883 | 0.816 | 1.000 |
| Largest pair count | 38.000 | 38.098 | 0.573 | 1.000 |
| Largest triplet count | 13.000 | 11.834 | 0.205 | 1.000 |
| First half vs second half drift | 20.627 | 22.682 | 0.622 | 1.000 |
| Autocorrelation, lags 1-10 (sum of squares) | 338.407 | 366.567 | 0.850 | 1.000 |
| Runs tests (sum of squared z) | 24.978 | 36.979 | 0.933 | 1.000 |
| Draw-to-draw transitions | 31765.691 | 33532.070 | 0.731 | 1.000 |
| Mean overlap with previous draw | 1.342 | 1.324 | 0.647 | 1.000 |
| Mean sum of numbers | 133.480 | 132.988 | 0.607 | 1.000 |
| Variance of sum of numbers | 664.732 | 663.296 | 0.959 | 1.000 |
| Mean count of odd numbers | 3.587 | 3.596 | 0.848 | 1.000 |
| Mean count of low numbers (1-18) | 3.422 | 3.406 | 0.748 | 1.000 |
| Mean count of consecutive pairs | 1.147 | 1.136 | 0.747 | 1.000 |
| Mean range | 28.278 | 28.500 | 0.229 | 1.000 |
| Mean standard deviation | 9.785 | 9.840 | 0.440 | 1.000 |
| Distribution of overlap with previous draw | 2.871 | 4.000 | 0.580 | 1.000 |
| Bonus number frequencies (chi-squared) | 34.732 | 36.000 | 0.529 | 1.000 |
| Numbers differ between ball sets | 59.588 | 51.235 | 0.020 | 0.430 |

The usual chi-squared test assumes independent picks, but a draw never repeats a number. The
statistic is therefore multiplied by 36/30. On simulated fair data the corrected test gave
5.3% false positives at the 5% level, against
0.5% without the correction.

## Method

1. Features for a draw use earlier draws only. The first 100
   draws serve as history and are never training targets for feature-based models.
2. Settings were tuned with Optuna inside the training period.
3. Validation was predicted walk-forward. It set the calibration, ensemble weights and stacking.
4. The method was frozen (2026-12-26T00:32:32+00:00) before the test period was scored.
5. The test period was predicted walk-forward. Cheap models were refitted for every draw, slower
   ones every 5 to
   20 draws. Features were always up to date.

Feature-based models share one classifier across the 37 numbers, which gives 37 times more rows
than one model per number. The SVM uses the Nystroem approximation to an RBF kernel. The four
neural models are experimental: a few hundred draws is far too little data for them.

The Bayesian model shrinks all numbers equally, so it ranks them exactly like historical frequency.
Their picks differ only where numbers are tied.

## Results on the final test period

Every prediction and every draw has seven numbers, so
**Precision@7 = Recall@7 = matches / 7**.

| Model | Mean matches | 95% CI | Precision@7 | Jaccard | Brier | Log loss | AUROC | PR-AUC | Calibration error | 3+ % | 4+ % | p | p (Holm) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Uniform random | 1.396 | 1.23 to 1.57 | 0.199 | 0.117 | 0.15340 | 0.48505 | 0.500 | 0.189 | 0.0000 | 12.3 | 1.9 |  |  |
| Rank-aggregation ensemble | 1.387 | 1.21 to 1.57 | 0.198 | 0.116 | 0.15340 | 0.48505 | 0.491 | 0.256 | 0.0000 | 14.2 | 0.0 | 0.263 | 1.000 |
| Equal-weight ensemble | 1.283 | 1.09 to 1.47 | 0.183 | 0.108 | 0.15340 | 0.48505 | 0.484 | 0.251 | 0.0000 | 11.3 | 1.9 | 0.690 | 1.000 |
| Transformer | 1.368 | 1.17 to 1.57 | 0.195 | 0.116 | 0.15340 | 0.48505 | 0.504 | 0.274 | 0.0000 | 14.2 | 1.9 | 0.334 | 1.000 |
| GRU | 1.274 | 1.08 to 1.47 | 0.182 | 0.107 | 0.15340 | 0.48505 | 0.488 | 0.256 | 0.0000 | 13.2 | 0.9 | 0.725 | 1.000 |
| LSTM | 1.292 | 1.12 to 1.47 | 0.185 | 0.108 | 0.15340 | 0.48505 | 0.494 | 0.259 | 0.0000 | 10.4 | 0.0 | 0.653 | 1.000 |
| Multilayer perceptron | 1.425 | 1.24 to 1.61 | 0.204 | 0.120 | 0.15340 | 0.48505 | 0.497 | 0.267 | 0.0000 | 16.0 | 1.9 | 0.149 | 1.000 |
| XGBoost | 1.387 | 1.19 to 1.59 | 0.198 | 0.119 | 0.15340 | 0.48505 | 0.502 | 0.265 | 0.0000 | 17.0 | 3.8 | 0.263 | 1.000 |
| LightGBM | 1.321 | 1.13 to 1.51 | 0.189 | 0.111 | 0.15340 | 0.48505 | 0.496 | 0.264 | 0.0000 | 11.3 | 0.9 | 0.533 | 1.000 |
| Random forest | 1.274 | 1.08 to 1.48 | 0.182 | 0.108 | 0.15340 | 0.48505 | 0.487 | 0.253 | 0.0000 | 9.4 | 3.8 | 0.725 | 1.000 |
| Logistic regression | 1.217 | 1.05 to 1.39 | 0.174 | 0.101 | 0.15340 | 0.48505 | 0.489 | 0.247 | 0.0000 | 6.6 | 0.0 | 0.889 | 1.000 |
| Bayesian frequency | 1.208 | 1.04 to 1.39 | 0.173 | 0.100 | 0.15340 | 0.48505 | 0.492 | 0.249 | 0.0000 | 4.7 | 1.9 | 0.908 | 1.000 |
| Recency-weighted frequency | 1.302 | 1.12 to 1.49 | 0.186 | 0.109 | 0.15340 | 0.48505 | 0.491 | 0.253 | 0.0000 | 10.4 | 1.9 | 0.614 | 1.000 |
| Historical frequency | 1.208 | 1.04 to 1.39 | 0.173 | 0.100 | 0.15340 | 0.48505 | 0.492 | 0.249 | 0.0000 | 3.8 | 1.9 | 0.908 | 1.000 |
| Extra trees | 1.330 | 1.15 to 1.52 | 0.190 | 0.111 | 0.15340 | 0.48505 | 0.499 | 0.257 | 0.0000 | 8.5 | 2.8 | 0.492 | 1.000 |
| Diversity-aware ensemble | 1.311 | 1.13 to 1.49 | 0.187 | 0.110 | 0.15340 | 0.48505 | 0.508 | 0.262 | 0.0000 | 9.4 | 0.0 | 0.574 | 1.000 |
| Markov | 1.283 | 1.11 to 1.45 | 0.183 | 0.107 | 0.15340 | 0.48505 | 0.490 | 0.252 | 0.0189 | 8.5 | 1.9 | 0.690 | 1.000 |
| Support vector machine | 1.292 | 1.11 to 1.48 | 0.185 | 0.108 | 0.15340 | 0.48505 | 0.503 | 0.259 | 0.0142 | 10.4 | 0.0 | 0.653 | 1.000 |
| Performance-weighted ensemble | 1.368 | 1.20 to 1.55 | 0.195 | 0.114 | 0.15340 | 0.48505 | 0.501 | 0.258 | 0.0081 | 10.4 | 0.0 | 0.334 | 1.000 |
| Stacking ensemble | 1.217 | 1.05 to 1.40 | 0.174 | 0.101 | 0.15351 | 0.48542 | 0.498 | 0.258 | 0.0166 | 8.5 | 0.0 | 0.889 | 1.000 |

p is one-sided, for more matches than random. Log loss, Brier and calibration error use calibrated
probabilities. AUROC is averaged over draws, where 0.5 is chance.

### Random benchmark

Matches between a random ticket and a fair draw follow Hypergeometric(37, 7, 7).

| Matches | Probability |
|---|---|
| 0 | 0.1977374 |
| 1 | 0.4037139 |
| 2 | 0.2906740 |
| 3 | 0.0931647 |
| 4 | 0.0138022 |
| 5 | 0.0008873 |
| 6 | 0.0000204 |
| 7 | 0.0000001 |

Over 10,000 simulated random backtests, mean matches averaged
1.3243, with 95% between 1.151 and 1.500. For the best of all
20 methods, the 95% range under pure chance is 1.377 to 1.604.

### Calibration

Calibration scales each model's confidence using validation results. A slope of zero means the
model's scores did not help, so its probabilities become 7/37 for every number. Models with zero
slope: Historical frequency, Recency-weighted frequency, Bayesian frequency, Logistic regression, Random forest, Extra trees, XGBoost, LightGBM, Multilayer perceptron, LSTM, GRU, Transformer, Equal-weight ensemble, Rank-aggregation ensemble, Diversity-aware ensemble. Their picks still follow their raw ranking, but carry no measured signal.

### Ensembles

- Performance-weighted: Uniform random 83%, Markov 8%, Support vector machine 9%. Uniform was
  allowed as a member.
- Diversity-aware: Markov, Support vector machine, XGBoost.
- Validation scores for the fitted ensembles are in-sample, so only test results are compared.

### Feature groups

Removing one feature group at a time from three models gave 18 comparisons, of which
1 had a 95% interval excluding zero (not corrected for multiple comparisons). Dropped
groups: none.

## Predictions for draw 710 (expected 2027-01-08)

Trained on draws up to 2026-12-25. Seed 20261225. Stability is the average share of
the seven numbers that stays the same when a model is refitted on a random 90% of draws.

| Model | Numbers | Stability |
|---|---|---|
| Uniform random | 6 10 11 16 32 33 34 | 6% |
| Historical frequency | 9 13 15 30 34 35 36 | 71% |
| Recency-weighted frequency | 9 13 15 22 29 34 36 | 77% |
| Bayesian frequency | 9 13 15 30 34 35 36 | 71% |
| Logistic regression | 12 19 20 21 31 34 37 | 83% |
| Markov | 8 9 13 22 29 30 35 | 69% |
| Random forest | 12 17 21 27 32 33 34 | 63% |
| Extra trees | 6 12 20 21 22 24 34 | 74% |
| XGBoost | 6 12 19 22 24 27 32 | 37% |
| LightGBM | 8 12 17 21 23 25 31 | 63% |
| Support vector machine | 12 19 20 21 31 34 37 | 86% |
| Multilayer perceptron | 2 3 12 21 29 31 34 | 34% |
| LSTM | 3 5 13 17 28 29 33 | 17% |
| GRU | 3 6 8 14 27 32 37 | 14% |
| Transformer | 1 5 7 9 10 17 33 | 17% |
| Equal-weight ensemble | 9 12 15 17 22 31 34 | 80% |
| Performance-weighted ensemble | 8 9 21 22 34 35 36 | 77% |
| Rank-aggregation ensemble | 12 17 21 22 31 34 35 | 77% |
| Stacking ensemble | 7 13 21 23 28 30 33 | 31% |
| Diversity-aware ensemble | 6 12 19 22 24 27 32 | 37% |

A probability in `number_probabilities.csv` is the chance that one number appears, not the chance
that a combination wins. Every combination has the same chance in a fair lottery: 1 in 10,295,472.

## Limitations

- One lottery and one test period of 106 draws.
- The fair-lottery simulation reuses the tuned settings, refits less often, and leaves out random
  forest and the neural models to save time.
- Feature importance describes what a model reacts to. It does not show that a feature affects
  the lottery.
- The expected date of the next draw is inferred from the weekly schedule and past New Year breaks.
- The data comes from one unofficial website and has not been checked against official results.
