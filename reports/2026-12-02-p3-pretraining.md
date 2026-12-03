# Project 3. Pretraining on payment histories, then fine-tuning

Results report, 2 December 2026. Oluwaseun Daniel Fowotade.

## Summary

Pretraining did not help. A sequence encoder pretrained on 2.3 million unlabelled payment histories, then fine-tuned, was no better than the same architecture trained from scratch at 1% or 100% of the training labels, and was slightly worse at 10%.

| Share of training labels | Labelled loans | From scratch, AUC | Pretrained, AUC | Gradient boosting on summaries, AUC |
|---|---|---|---|---|
| 1% | 23,373 | 0.8232 (0.0028) | 0.8216 (0.0016) | 0.8190 (0.0032) |
| 10% | 233,731 | 0.8312 (0.0015) | 0.8282 (0.0013) | 0.8308 (0.0009) |
| 100% | 2,337,313 | 0.8358 (0.0004) | 0.8357 (0.0007) | 0.8367 (0.0001) |

Mean test AUC for "any credit loss" over three seeds, standard deviation in brackets.

The more useful finding is how little the label budget mattered. With 1% of the labels (about 1,600 loans with a loss) the models reached an AUC of 0.82, against 0.836 with all 2.3 million loans. Label availability cost about 1.3 AUC points across a hundredfold range.

## Question

Does self-supervised pretraining on unlabelled payment sequences improve default and loss prediction, and by how much when labelled data is scarce?

## Design

Same data, cohort, time split and test set as Project 2 (Fannie Mae, train on 2005 to 2006 acquisitions, test on 2007 Q3 to 2008 Q4, 1,905,370 test loans).

- **Pretraining.** The Project 2 encoder (2 layers, width 192) was trained on all 2,337,313 training-vintage histories with no labels. In each history 30% of the months were hidden, and the model predicted the hidden month's delinquency status, balance ratio and rate change from the other months and the origination data. Ten epochs, under three minutes on the GPU.
- **Fine-tuning arms.** The same architecture and hyperparameters, started either from random weights or from the pretrained weights, trained on the hurdle task from Project 2 (probability of any loss, and severity given a loss).
- **Label budgets.** 1%, 10% and 100% of the training loans, drawn at random. The validation set used for early stopping was cut to the same share, so a small label budget stays small everywhere.
- **Seeds.** Three per arm and budget. Both arms saw identical labelled subsets for a given seed.
- **Reference.** Gradient boosting on summaries, with the Project 2 hyperparameters, on the same subsets.

Pretraining used only the training vintages. No test-period loan was seen at any stage before scoring.

## Results

### Did the pretraining task train?

| Measure on held-out validation histories | Value |
|---|---|
| Accuracy on hidden months | 98.98% |
| Accuracy of always guessing "current" | 98.71% |
| Accuracy on hidden months that were delinquent | 28.0% |

The model learned something: it recovered the right delinquency status for 28% of hidden delinquent months, where guessing "current" scores zero. But 98.7% of months are current, so the task is mostly trivial, and there is little structure left to learn that the supervised task does not teach directly.

### Test results, mean over three seeds (standard deviation)

| Labels | Arm | AUC, any loss | RMSE of loss rate | Loss found in riskiest 10% |
|---|---|---|---|---|
| 1% | From scratch | 0.8232 (0.0028) | 0.1424 (0.0003) | 45.3% (0.8) |
| 1% | Pretrained | 0.8216 (0.0016) | 0.1434 (0.0009) | 45.7% (0.8) |
| 1% | Gradient boosting on summaries | 0.8190 (0.0032) | 0.1431 (0.0007) | 45.0% (0.8) |
| 10% | From scratch | 0.8312 (0.0015) | 0.1425 (0.0021) | 47.3% (0.6) |
| 10% | Pretrained | 0.8282 (0.0013) | 0.1429 (0.0003) | 45.8% (0.5) |
| 10% | Gradient boosting on summaries | 0.8308 (0.0009) | 0.1418 (0.0002) | 47.1% (0.3) |
| 100% | From scratch | 0.8358 (0.0004) | 0.1409 (0.0003) | 48.1% (0.4) |
| 100% | Pretrained | 0.8357 (0.0007) | 0.1409 (0.0005) | 48.0% (0.3) |
| 100% | Gradient boosting on summaries | 0.8367 (0.0001) | 0.1410 (0.0000) | 48.3% (0.0) |

![Test AUC by label budget](../results/p3_pretrain/label_curve.png)

### Pretrained minus from scratch

| Labels | Difference in mean AUC | Reading |
|---|---|---|
| 1% | -0.0016 | Within seed noise (standard deviations 0.0016 and 0.0028) |
| 10% | -0.0030 | Pretrained worse in all three seeds |
| 100% | -0.0001 | No difference |

A paired bootstrap on the seed-averaged predictions agrees: no AUC difference at 1% (0.0000, interval -0.0002 to +0.0002), a deficit at 10% (-0.0029, interval -0.0031 to -0.0027) and a negligible one at 100% (-0.0002). At 1%, pretraining did find slightly more loss in the riskiest tenth (+0.43 points, interval +0.28 to +0.61), which is the only place it came out ahead.

### How label availability affected prediction

Going from 100% to 1% of the labels cost the from-scratch transformer 0.0126 AUC and 2.8 points of loss capture. Gradient boosting lost more (0.0177 AUC), so at the smallest budget the transformers were slightly ahead of it and at the largest slightly behind. The differences at 1% are about the size of the seed-to-seed spread.

## What this shows, and what it does not

- For this problem, masked-month pretraining was not worth doing. Twelve months of mostly "current" statuses do not hold enough unlabelled structure to give the encoder a head start.
- Labels were not the bottleneck. Twenty-three thousand labelled loans gave most of the performance of 2.3 million.
- This is one pretraining objective on one short, low-dimensional sequence. It does not show that pretraining fails on longer or richer histories, such as raw account transactions, or with objectives that predict forward in time. Those are the natural next tests.
- The fine-tuning arms shared hyperparameters tuned for training from scratch on all the labels. A lower fine-tuning learning rate might help the pretrained arm at 10%. I did not tune it after seeing these results, since that would be fitting to the test set.

## Reproduce

```
python src/p3_pretrain.py --epochs 10 --seeds 3
```

Requires the Project 2 outputs. Run time was 39 minutes on one NVIDIA RTX PRO 4500 (32 GB). Full numbers, including every seed, are in `results/p3_pretrain/results.json`.
