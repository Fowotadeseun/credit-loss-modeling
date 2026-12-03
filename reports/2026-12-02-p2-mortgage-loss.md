# Project 2. Mortgage loss prediction: sequence model against gradient boosting on summaries

Results report, 2 December 2026. Oluwaseun Daniel Fowotade.

## Summary

Monthly payment histories improved loss estimates substantially. Reading them as a sequence did not improve on summarising them.

On 1.9 million Fannie Mae mortgages acquired from mid 2007 through 2008, with models trained on 2005 to 2006 acquisitions:

- Adding the first 12 months of payment history to origination data raised the AUC for "any credit loss" from 0.8151 to 0.8370 and raised the share of realized dollar loss found in the riskiest tenth of loans from 42.0% to 48.4%.
- A transformer reading the 12 monthly records as a sequence reached an AUC of 0.8362. Gradient boosting on 17 hand-built summaries of the same months reached 0.8370. The difference is 0.0008 in favour of gradient boosting (95% interval 0.0006 to 0.0010).
- Against gradient boosting fed the raw 12 months flattened into columns, the transformer was level (difference 0.0000, interval -0.0002 to +0.0002).
- The transformer had slightly lower error on the loss amount (RMSE 0.1406 against 0.1409) and over-predicted total loss by less (19% against 30%).
- Every model over-predicted losses on loans acquired in the second half of 2008. Models trained before the crisis could not see the tighter underwriting that followed it.

## Question

Does reading a borrower's month-by-month history as a sequence predict loss better than the same history collapsed into summary features?

## Data

Fannie Mae Single-Family Loan Performance data, acquisition quarters 2005 Q1 to 2008 Q4 (5.3 million loans, about 280 million monthly records).

- **Observation window:** the first 12 monthly performance records of each loan. Per month: delinquency status, balance as a share of the original balance, change in interest rate, modification flag, loan age. Balances are masked in Fannie Mae's first six reports, so the models see a missing flag there.
- **Origination data:** 10 numeric and 7 categorical fields (FICO, LTV, CLTV, DTI, rate, balance, term, state, purpose, occupancy, property type and similar).
- **Outcome:** realized net credit loss after the window, as a share of the original balance. For loans that ended in a third-party sale, short sale, REO disposition or note sale, net loss is balance at removal, plus interest carried while delinquent, plus foreclosure, preservation, recovery, holding and tax costs, minus sale and credit-enhancement proceeds, floored at zero. This follows Fannie Mae's published calculation. Loans that prepaid, matured or are still active have zero loss.
- **Cohort:** loans still on the books after 12 records. Loans that left earlier (492,920) and loans that left through repurchase or a reperforming-loan sale, where no loss is reported (99,531), were dropped; 1,622 loans fall in both groups, so 590,829 were dropped in total. 4,734,565 loans remain.

| Split | Acquisition quarters | Loans | Loans with a loss | Loss as % of original balance |
|---|---|---|---|---|
| Train | 2005 Q1 to 2006 Q4 | 2,337,313 | 6.8% | 3.25% |
| Validation | 2007 Q1 to Q2 | 491,882 | 8.8% | 4.27% |
| Test (scored once) | 2007 Q3 to 2008 Q4 | 1,905,370 | 6.9% | 2.93% |

## Models

Every model is a hurdle model: the probability of any loss, times the expected loss severity given a loss. That keeps the comparison about the inputs and the architecture, not the loss function.

1. **Gradient boosting, origination data only.** Shows what the payment history adds at all.
2. **Gradient boosting on summaries.** Origination data plus 17 summaries of the 12 months: worst delinquency, months delinquent, months since the last delinquency, number of worsenings and cures, balance paydown over the last six months and similar. This is the classical approach.
3. **Gradient boosting on the flattened history.** Origination data plus all 84 raw monthly values as columns. A stronger tabular baseline that needs no feature design.
4. **Sequence transformer (PyTorch).** A class token, one token for origination data and one token per month, with learned positions. Two output heads. Best setting from 8 random-search trials: 2 layers, width 192, 654,146 parameters.

Gradient boosting used 8 random-search trials per input set with early stopping on validation AUC. Each final model was trained with three seeds and averaged. All preprocessing was fitted on the training vintages only.

## Results on the test vintages

| Model | AUC, any loss | KS | RMSE of loss rate | Loss found in riskiest 10% | Loss found in riskiest 20% | Predicted over actual total loss |
|---|---|---|---|---|---|---|
| Gradient boosting, origination only | 0.8151 | 0.479 | 0.1440 | 42.0% | 63.7% | 1.23 |
| Gradient boosting on summaries | **0.8370** | **0.507** | 0.1409 | **48.4%** | **68.5%** | 1.30 |
| Gradient boosting on flattened history | 0.8362 | 0.506 | 0.1410 | 48.3% | 68.3% | 1.30 |
| Sequence transformer | 0.8362 | 0.506 | **0.1406** | 48.2% | 68.4% | **1.19** |
| Blend: transformer and summaries | 0.8376 | 0.508 | 0.1405 | 48.5% | 68.6% | 1.25 |

Paired bootstrap on the test set (300 resamples):

| Comparison | AUC | Loss found in riskiest 10% | RMSE |
|---|---|---|---|
| Transformer minus boosting on summaries | -0.0008 (-0.0010 to -0.0006) | -0.15 points (-0.29 to 0.00) | -0.0003 (-0.0003 to -0.0002) |
| Transformer minus boosting on flattened history | 0.0000 (-0.0002 to +0.0002) | -0.10 points (-0.26 to +0.05) | -0.0004 (-0.0004 to -0.0003) |
| Summaries minus origination only | +0.0219 (+0.0214 to +0.0222) | +6.33 points (+6.08 to +6.59) | -0.0031 (-0.0032 to -0.0030) |

Lower RMSE is better, so the transformer's negative RMSE differences are small wins on the loss amount. Its negative AUC difference is a small loss on ranking.

### Predicted against realized loss, by acquisition quarter

Loss as a percentage of original balance.

| Quarter | Loans | Actual | Boosting on summaries | Sequence transformer |
|---|---|---|---|---|
| 2007 Q3 | 271,261 | 4.31 | 4.35 | 4.03 |
| 2007 Q4 | 341,378 | 4.88 | 5.05 | 4.66 |
| 2008 Q1 | 348,500 | 3.05 | 3.28 | 2.99 |
| 2008 Q2 | 400,162 | 2.04 | 2.85 | 2.61 |
| 2008 Q3 | 279,777 | 2.05 | 4.14 | 3.77 |
| 2008 Q4 | 264,292 | 1.29 | 3.56 | 3.22 |

![Predicted against realized loss by acquisition quarter](../results/p2_loss/loss_by_quarter.png)

Both models were close through early 2008 and then over-predicted by a factor of two to three for late 2008. Ranking also weakened there: AUC fell from about 0.84 to 0.81 for 2008 Q4. Loans acquired after the crisis began were underwritten to tighter standards, and models trained on 2005 to 2006 loans attribute too much risk to them.

### Rank ordering by predicted-loss decile

Mean loss rate in each tenth of test loans, sorted from highest predicted loss to lowest.

| Decile | Boosting on summaries: predicted | Actual | Transformer: predicted | Actual |
|---|---|---|---|---|
| 1 (riskiest) | 21.4% | 16.9% | 20.3% | 16.8% |
| 2 | 8.7% | 6.6% | 8.0% | 6.7% |
| 3 | 4.7% | 4.1% | 4.2% | 4.1% |
| 4 | 2.7% | 2.6% | 2.4% | 2.5% |
| 5 | 1.6% | 1.5% | 1.4% | 1.6% |
| 6 | 0.9% | 0.9% | 0.8% | 0.9% |
| 7 | 0.5% | 0.5% | 0.4% | 0.5% |
| 8 | 0.2% | 0.2% | 0.2% | 0.2% |
| 9 | 0.1% | 0.1% | 0.1% | 0.1% |
| 10 (safest) | 0.0% | 0.0% | 0.0% | 0.0% |

Both models order realized loss monotonically across all ten deciles. The over-prediction sits in the two riskiest deciles.

### What drives the gradient boosting model

Largest shares of split gain in the summaries model: state (28%), FICO (18%), LTV (13%), balance paydown over six months (7%), CLTV (6.5%), original rate (4%), latest balance ratio (4%).

## What this shows, and what it does not

- Twelve months of payment history is worth having: about 2.2 AUC points and 6 points of loss capture over origination data alone.
- With only 12 months and five signals per month, a handful of summaries already carries the information. The transformer matched a tree model given the raw months and fell just short of one given well-chosen summaries. A sequence model has more room to help with longer histories and richer events, such as individual transactions.
- The transformer was better calibrated on total loss (19% over against 30%) and slightly better on the loss amount. Neither is close to usable without recalibration on recent vintages.
- The larger issue for both families is the regime change in late 2008, which no choice of architecture fixed.
- Limits: the loss definition is realized net loss with no discounting. Loans that left through repurchase or reperforming-loan sales are excluded. A lifetime outcome is used, so loans still active today count as zero loss.

## Reproduce

```
python src/download_data.py
python src/p2_prepare.py
python src/p2_loss.py --gbm-trials 8 --seq-trials 8 --seeds 3
```

Run time was 51 minutes on one NVIDIA RTX PRO 4500 (32 GB) with gradient boosting on 12 CPU threads. Full numbers are in `results/p2_loss/results.json`.
