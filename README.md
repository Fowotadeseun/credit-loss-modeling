# Credit and loss modeling: deep learning against gradient boosting, validated out of time

Three experiments on public lending data. Each asks whether a transformer earns its cost over a tuned gradient boosting baseline when the test loans were originated after the training period.

Oluwaseun Daniel Fowotade, December 2026.

## Results at a glance

| # | Question | Data | Answer |
|---|---|---|---|
| 1 | Does a tabular transformer beat gradient boosting at predicting loan default? | LendingClub, 618,584 loans | No. Gradient boosting 0.6909 AUC, transformer 0.6894, on 283,026 loans issued after training. The gap of 0.0015 has a 95% interval of 0.0006 to 0.0023. Blending the two adds 0.0012. |
| 2 | Do monthly payment histories improve mortgage loss estimates, and does reading them as a sequence beat summarising them? | Fannie Mae, 4.7 million mortgages | Histories help a lot: AUC 0.815 to 0.837, and loss found in the riskiest tenth of loans from 42.0% to 48.4%. A sequence transformer (0.8362) did not beat gradient boosting on summaries (0.8370). |
| 3 | Does pretraining on unlabelled payment histories help, and how much do labels matter? | Same as 2 | Pretraining did not help at 1%, 10% or 100% of labels. Labels were not the bottleneck: 1% of them (23,373 loans) gave an AUC of 0.823 against 0.836 with all 2.3 million. |

In all three, the larger problem was drift between the training and test periods, which no choice of model fixed. Default rates rose between LendingClub's training and test years, and post-crisis mortgages lost far less than models trained on pre-crisis loans predicted.

Full write-ups, with every table and the limits of each result:

- [Project 1. Loan default prediction](reports/2026-12-02-p1-loan-default.md)
- [Project 2. Mortgage loss prediction](reports/2026-12-02-p2-mortgage-loss.md)
- [Project 3. Pretraining, then fine-tuning](reports/2026-12-02-p3-pretraining.md)

![Predicted against realized mortgage loss](results/p2_loss/loss_by_quarter.png)

## Rules every experiment follows

- **Time splits only.** Train on earlier originations, tune on the next period, score the last period once. No random split across time.
- **A real baseline.** Gradient boosting gets its own hyperparameter search. Logistic regression is the floor.
- **No leakage.** Only fields known at origination, or inside a fixed observation window, are used. Preprocessing is fitted on the training period.
- **Uncertainty is reported.** Several seeds per model, and paired bootstrap intervals on the differences that matter.
- **Results are reported as found**, including the two where the deep learning model lost and the one where pretraining did nothing.

## Layout

```
src/
  download_data.py   fetch both datasets from the Hugging Face Hub
  common.py          metrics: AUC, KS, calibration, paired bootstrap
  p1_default.py      project 1: logistic regression, LightGBM, FT-Transformer
  p2_prepare.py      build 12-month sequences and realized net loss from Fannie Mae records
  seqdata.py         splits, summary features, sequence transformer, loss metrics
  p2_loss.py         project 2: hurdle models for mortgage loss
  p3_pretrain.py     project 3: masked-month pretraining and label-budget study
  make_figures.py    figures from saved results
reports/             dated results reports
results/             result files (JSON) and figures
```

## Reproduce

```
python -m venv .venv
.venv/bin/pip install -r requirements.txt     # on Windows: .venv\Scripts\pip
python src/download_data.py                   # about 4.5 GB
python src/p1_default.py --spec borrower --gbm-trials 40 --ftt-trials 20 --seeds 5
python src/p2_prepare.py
python src/p2_loss.py --gbm-trials 8 --seq-trials 8 --seeds 3
python src/p3_pretrain.py --epochs 10 --seeds 3
python src/make_figures.py
```

The transformer runs expect a CUDA GPU. Total run time was about 2 hours 40 minutes on one NVIDIA RTX PRO 4500 (32 GB), with gradient boosting on CPU.

## Data

- **LendingClub accepted loans, 2007 to 2018 Q4.** Public, CC0. Mirror: `codesignal/lending-club-loan-accepted` on the Hugging Face Hub.
- **Fannie Mae Single-Family Loan Performance data**, acquisition quarters 2005 Q1 to 2008 Q4. Mirror: `Alej0909/fannie-mae-loan-performance-raw`. The original source is Fannie Mae's Data Dynamics portal, and its terms of use apply.

No data is stored in this repository.
