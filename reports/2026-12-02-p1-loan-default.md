# Project 1. Loan default prediction: tabular transformer against gradient boosting

Results report, 2 December 2026. Oluwaseun Daniel Fowotade.

## Summary

Gradient boosting beat the tabular transformer on loans originated after the training period, by a small margin that is statistically clear. On 283,026 LendingClub loans issued in 2015, with models trained on 2007 to 2013 loans, gradient boosting reached an AUC of 0.6909 and the transformer 0.6894. The difference is 0.0015, with a 95% bootstrap interval of 0.0006 to 0.0023 in favour of gradient boosting. Both beat logistic regression (0.6770). An equal-weight blend of the two reached 0.6921, a further gain of 0.0012 over gradient boosting alone (interval 0.0008 to 0.0016).

All three models under-predicted the 2015 default rate, because defaults rose after the training period. Ranking held up over time. The level did not.

## Question

Does a tabular transformer predict loan default better than gradient boosting once both are validated out of time, or does the usual result hold that boosting wins on tabular credit data?

## Data

LendingClub accepted-loan file, 2007 to 2018 Q4 (public, CC0).

- 36-month loans issued through December 2015, so every loan had time to reach a final status before the data ends.
- Outcome: charged off (1) against fully paid (0). 2,585 of 621,169 loans were dropped: loans not yet in a final status, and early loans flagged as not meeting credit policy.
- Features: 53 numeric and 7 categorical fields known at origination (income, debt-to-income, FICO, credit history, utilisation, purpose, state, employment length and similar). Nothing recorded after funding is used.
- LendingClub's own grade, sub-grade, interest rate and instalment are left out of the main run, so the models do the underwriting themselves and do not lean on the lender's existing score.

| Split | Issue dates | Loans | Default rate |
|---|---|---|---|
| Train | 2007-06 to 2013-12 | 172,988 | 12.4% |
| Validation (tuning, early stopping) | 2014 | 162,570 | 13.7% |
| Test (scored once) | 2015 | 283,026 | 14.9% |

The split is by time only. No loan from 2014 or 2015 was seen in training.

## Models

- **Logistic regression.** Rank-gauss scaled numerics, missing-value flags, one-hot categoricals. Regularisation strength chosen on validation.
- **Gradient boosting (LightGBM).** 40 random-search trials, early stopping on validation AUC. Best setting: 2,649 trees, 15 leaves, learning rate 0.011.
- **Tabular transformer (FT-Transformer, written from scratch in PyTorch).** Each feature becomes a token; a class token is read out after the transformer layers. 20 random-search trials. Best setting: 2 layers, width 64, 84,353 parameters.

Each of the two main models was then trained with five seeds, and the five predictions were averaged. All preprocessing was fitted on the training period only.

## Results on the 2015 test loans

| Model | AUC | KS | Brier | Log loss | Mean predicted | Actual |
|---|---|---|---|---|---|---|
| Logistic regression | 0.6770 | 0.2579 | 0.1210 | 0.3978 | 12.9% | 14.9% |
| Gradient boosting (5 seeds) | **0.6909** | **0.2753** | **0.1196** | **0.3925** | 13.1% | 14.9% |
| Tabular transformer (5 seeds) | 0.6894 | 0.2729 | 0.1201 | 0.3949 | 12.2% | 14.9% |
| Blend of the two | 0.6921 | 0.2768 | 0.1197 | 0.3928 | 12.6% | 14.9% |

Paired bootstrap on the test set (1,000 resamples):

| Comparison | AUC difference | 95% interval |
|---|---|---|
| Transformer minus gradient boosting | -0.0015 | -0.0023 to -0.0006 |
| Gradient boosting minus logistic regression | +0.0138 | +0.0124 to +0.0152 |
| Blend minus gradient boosting | +0.0012 | +0.0008 to +0.0016 |

Single models, before averaging seeds: gradient boosting 0.6902 to 0.6905, transformer 0.6854 to 0.6872. The transformer gained more from seed averaging (about 0.003) than gradient boosting did (about 0.0005), which closed most of the single-model gap.

### Stability across the test year

| Quarter of issue | Loans | Default rate | Logistic | Gradient boosting | Transformer |
|---|---|---|---|---|---|
| 2015 Q1 | 56,568 | 14.8% | 0.6740 | 0.6844 | 0.6839 |
| 2015 Q2 | 64,222 | 15.4% | 0.6746 | 0.6872 | 0.6864 |
| 2015 Q3 | 73,567 | 14.6% | 0.6795 | 0.6941 | 0.6931 |
| 2015 Q4 | 88,669 | 14.8% | 0.6789 | 0.6950 | 0.6921 |

Gradient boosting led in every quarter. Rank ordering did not decay as the test loans moved further from the training period.

### Calibration

![Calibration on 2015 loans](../results/p1_borrower/calibration.png)

Every model under-predicted. The default rate rose from 12.4% in training to 14.9% in the test year, and a model trained on the earlier period cannot know that. Gradient boosting predicted 13.1% on average, the transformer 12.2%. Expected calibration error was 0.018 for gradient boosting, 0.020 for logistic regression and 0.027 for the transformer. In production this is the part that needs monitoring and periodic recalibration, more than the choice of model family.

### What drives the gradient boosting model

Largest shares of split gain: FICO score (10%), state (8%), annual income (8%), loan purpose (4.5%), loan amount (4%), open-to-buy on bankcards (4%), debt-to-income (3%), accounts opened in the past 24 months (3%).

## Sensitivity: adding LendingClub's own grade and interest rate

The main run withholds the lender's risk assessment. This run adds sub-grade, interest rate and instalment as inputs (55 numeric and 8 categorical fields), with the same splits and a smaller tuning budget (15 gradient boosting trials, 8 transformer trials, five seeds each).

| Model | AUC | KS | Brier | Mean predicted | Actual |
|---|---|---|---|---|---|
| Logistic regression | 0.6919 | 0.2798 | 0.1208 | 11.4% | 14.9% |
| Gradient boosting (5 seeds) | 0.7006 | 0.2885 | 0.1195 | 11.9% | 14.9% |
| Tabular transformer (5 seeds) | 0.7000 | 0.2917 | 0.1208 | 10.3% | 14.9% |
| Blend of the two | 0.7023 | 0.2932 | 0.1199 | 11.1% | 14.9% |

- The lender's pricing adds about one AUC point for every model (gradient boosting 0.6909 to 0.7006). Sub-grade and interest rate became the two most important inputs, at 14.5% and 10.3% of split gain.
- With pricing included, the transformer and gradient boosting cannot be told apart: the difference is -0.0006 with a 95% interval of -0.0014 to +0.0003. The blend again beats gradient boosting alone, by 0.0017 (interval 0.0013 to 0.0021).
- Calibration got worse, not better. Mean predictions fell to 10% to 12% against an actual 14.9%. The relationship between LendingClub's grades and realized default shifted between the training years and 2015, and the models inherited that shift.

Reproduce with `python src/p1_default.py --spec with_pricing --gbm-trials 15 --ftt-trials 8 --seeds 5` (46 minutes). Numbers are in `results/p1_with_pricing/results.json`.

## What this shows, and what it does not

- On this tabular credit problem, tuned gradient boosting remains the better single model. The transformer came within 0.0015 AUC, which is close, at far higher training cost and with worse calibration.
- The two models make partly different errors. Blending them gave a small gain that the bootstrap interval separates from zero.
- An AUC near 0.69 is normal for LendingClub when the lender's own grade and rate are withheld. The sensitivity run above adds them back and reaches 0.70.
- Limits: one lender, one product, one test year. Charged-off against fully paid ignores timing and recovery. The tuning budgets were 40 trials against 20, which favours gradient boosting slightly; the transformer trials were each far more expensive.

## Reproduce

```
python src/download_data.py
python src/p1_default.py --spec borrower --gbm-trials 40 --ftt-trials 20 --seeds 5
```

Run time was 65 minutes on one NVIDIA RTX PRO 4500 (32 GB) with gradient boosting on CPU. Full numbers are in `results/p1_borrower/results.json`.
