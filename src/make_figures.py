"""Draw the report figures for projects 2 and 3 from the saved result files."""
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, GREY = "#1f77b4", "#ff7f0e", "#555555"


def p2_by_quarter():
    r = json.load(open("results/p2_loss/results.json"))["models"]
    qs = list(r["gbm_summaries"]["test"]["by_quarter"])
    actual = [r["gbm_summaries"]["test"]["by_quarter"][q]["actual_loss_pct_of_balance"] for q in qs]
    gbm = [r["gbm_summaries"]["test"]["by_quarter"][q]["pred_loss_pct_of_balance"] for q in qs]
    seq = [r["seq_transformer"]["test"]["by_quarter"][q]["pred_loss_pct_of_balance"] for q in qs]
    x = np.arange(len(qs))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    ax.bar(x, actual, 0.55, color="#cfcfcf", label="Actual")
    ax.plot(x, gbm, marker="o", color=ORANGE, label="Gradient boosting on summaries")
    ax.plot(x, seq, marker="s", color=BLUE, label="Sequence transformer")
    ax.set_xticks(x, [q[:4] + " " + q[4:] for q in qs])
    ax.set_ylabel("Net loss, % of original balance")
    ax.set_xlabel("Acquisition quarter (test vintages)")
    ax.set_title("Predicted against realized mortgage loss")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/p2_loss/loss_by_quarter.png", dpi=160)


def p3_label_curve():
    r = json.load(open("results/p3_pretrain/results.json"))["summary"]
    fr = sorted(r, key=float)
    x = np.arange(len(fr))
    fig, ax = plt.subplots(figsize=(6.4, 4))
    for arm, lab, c, m in [("scratch", "Transformer from scratch", BLUE, "s"),
                           ("pretrained", "Transformer, pretrained", "#2ca02c", "o"),
                           ("gbm_summaries", "Gradient boosting on summaries", ORANGE, "^")]:
        mu = [r[f][arm]["auc_event"]["mean"] for f in fr]
        sd = [r[f][arm]["auc_event"]["sd"] for f in fr]
        ax.errorbar(x, mu, yerr=sd, marker=m, color=c, capsize=3, label=lab)
    ax.set_xticks(x, [f"{float(f):.0%}" for f in fr])
    ax.set_xlabel("Share of training labels used")
    ax.set_ylabel("Test AUC, any credit loss")
    ax.set_title("Label budget and pretraining (mean and SD over 3 seeds)")
    ax.legend(frameon=False, loc="lower right")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig("results/p3_pretrain/label_curve.png", dpi=160)


if __name__ == "__main__":
    p2_by_quarter()
    p3_label_curve()
    print("figures written")
