"""Project 1. Loan default prediction on LendingClub: logistic regression, gradient
boosting and a tabular transformer, compared on loans originated after the training period.

Usage: python src/p1_default.py [--spec borrower|with_pricing] [--gbm-trials 40] [--ftt-trials 20]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from common import binary_report, paired_bootstrap_auc, reliability, save_json, set_seed

DATA = "data/lendingclub/accepted_2007_to_2018Q4.csv"

# Known at origination. Nothing recorded after funding is used.
NUM = [
    "loan_amnt", "annual_inc", "dti", "delinq_2yrs", "fico_range_low", "inq_last_6mths",
    "mths_since_last_delinq", "mths_since_last_record", "open_acc", "pub_rec", "revol_bal",
    "revol_util", "total_acc", "collections_12_mths_ex_med", "mths_since_last_major_derog",
    "acc_now_delinq", "tot_coll_amt", "tot_cur_bal", "total_rev_hi_lim", "acc_open_past_24mths",
    "avg_cur_bal", "bc_open_to_buy", "bc_util", "chargeoff_within_12_mths", "delinq_amnt",
    "mo_sin_old_il_acct", "mo_sin_old_rev_tl_op", "mo_sin_rcnt_rev_tl_op", "mo_sin_rcnt_tl",
    "mort_acc", "mths_since_recent_bc", "mths_since_recent_inq", "num_accts_ever_120_pd",
    "num_actv_bc_tl", "num_actv_rev_tl", "num_bc_sats", "num_bc_tl", "num_il_tl",
    "num_op_rev_tl", "num_rev_accts", "num_rev_tl_bal_gt_0", "num_sats", "num_tl_90g_dpd_24m",
    "num_tl_op_past_12m", "pct_tl_nvr_dlq", "percent_bc_gt_75", "pub_rec_bankruptcies",
    "tax_liens", "tot_hi_cred_lim", "total_bal_ex_mort", "total_bc_limit",
    "total_il_high_credit_limit",
]
CAT = ["emp_length", "home_ownership", "verification_status", "purpose", "addr_state",
       "initial_list_status", "application_type"]
# LendingClub's own risk assessment. Left out of the main run so the models do the underwriting.
PRICING_NUM = ["int_rate", "installment"]
PRICING_CAT = ["sub_grade"]


def load(spec: str):
    num, cat = list(NUM), list(CAT)
    if spec == "with_pricing":
        num += PRICING_NUM
        cat += PRICING_CAT
    cols = sorted(set(num + cat + ["issue_d", "term", "loan_status", "earliest_cr_line"]))
    df = pd.read_csv(DATA, usecols=cols, low_memory=False)
    df = df.dropna(subset=["issue_d"])
    df["issue"] = pd.to_datetime(df["issue_d"], format="%b-%Y")
    df = df[(df["term"].str.strip() == "36 months") & (df["issue"].dt.year <= 2015)]
    n_all = len(df)
    df = df[df["loan_status"].isin(["Fully Paid", "Charged Off"])].copy()
    n_final = len(df)
    df["y"] = (df["loan_status"] == "Charged Off").astype(np.int8)
    ecl = pd.to_datetime(df["earliest_cr_line"], format="%b-%Y", errors="coerce")
    df["credit_hist_months"] = (df["issue"] - ecl).dt.days / 30.44
    num.append("credit_hist_months")
    for c in num:
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(np.float32)
    for c in cat:
        df[c] = df[c].astype("object").where(df[c].notna(), "missing").astype(str)
    yr = df["issue"].dt.year
    parts = {"train": df[yr <= 2013], "val": df[yr == 2014], "test": df[yr == 2015]}
    info = {"rows_36m_through_2015": n_all, "rows_final_status": n_final,
            "dropped_not_final_or_policy_exception": n_all - n_final}
    for k, d in parts.items():
        info[k] = {"n": len(d), "default_rate": float(d["y"].mean()),
                   "from": str(d["issue"].min().date()), "to": str(d["issue"].max().date())}
    return parts, num, cat, info


# ---------------------------------------------------------------- preprocessing
class Prep:
    """Fit on the training period only. Median impute, missing flags, rank-gauss scaling."""

    def __init__(self, num, cat):
        self.num, self.cat = num, cat

    def fit(self, d):
        from sklearn.preprocessing import QuantileTransformer

        self.med = d[self.num].median()
        self.flag_cols = [c for c in self.num if d[c].isna().mean() > 0.001]
        self.qt = QuantileTransformer(n_quantiles=1000, output_distribution="normal", random_state=0)
        self.qt.fit(d[self.num].fillna(self.med).values)
        self.levels = {}
        for c in self.cat:
            vc = d[c].value_counts()
            self.levels[c] = {v: i + 1 for i, v in enumerate(vc[vc >= 20].index)}  # 0 = other/unseen
        return self

    def transform(self, d):
        x = self.qt.transform(d[self.num].fillna(self.med).values).astype(np.float32)
        flags = d[self.flag_cols].isna().values.astype(np.float32)
        xn = np.hstack([x, flags])
        xc = np.stack([d[c].map(self.levels[c]).fillna(0).astype(np.int64).values for c in self.cat], 1)
        return xn, xc

    @property
    def cards(self):
        return [len(self.levels[c]) + 1 for c in self.cat]


# ---------------------------------------------------------------- models
def run_logit(prep, tr, va, te):
    from sklearn.linear_model import LogisticRegression

    def design(d):
        xn, xc = prep.transform(d)
        oh = [np.eye(k, dtype=np.float32)[xc[:, j]] for j, k in enumerate(prep.cards)]
        return np.hstack([xn] + oh)

    Xtr, Xva, Xte = design(tr), design(va), design(te)
    best = None
    for C in [0.003, 0.01, 0.03, 0.1, 1.0]:
        m = LogisticRegression(C=C, max_iter=2000).fit(Xtr, tr["y"].values)
        a = binary_report(va["y"].values, m.predict_proba(Xva)[:, 1])["auc"]
        if best is None or a > best[0]:
            best = (a, C, m)
    return best[2].predict_proba(Xte)[:, 1], {"C": best[1], "val_auc": best[0]}


def gbm_frames(tr, va, te, num, cat):
    out = []
    for d in (tr, va, te):
        X = d[num + cat].copy()
        for c in cat:
            X[c] = pd.Categorical(X[c], categories=sorted(tr[c].unique()))
        out.append(X)
    return out


def run_gbm(tr, va, te, num, cat, trials, seeds):
    import lightgbm as lgb

    Xtr, Xva, Xte = gbm_frames(tr, va, te, num, cat)
    ytr, yva = tr["y"].values, va["y"].values
    rng = np.random.default_rng(0)
    best, log = None, []
    for t in range(trials):
        p = {
            "objective": "binary", "verbosity": -1, "n_estimators": 4000,
            "learning_rate": float(10 ** rng.uniform(-2.0, -1.0)),
            "num_leaves": int(rng.choice([7, 15, 31, 63, 127])),
            "min_child_samples": int(rng.choice([20, 50, 100, 200, 400])),
            "subsample": float(rng.uniform(0.6, 1.0)), "subsample_freq": 1,
            "colsample_bytree": float(rng.uniform(0.3, 1.0)),
            "reg_lambda": float(10 ** rng.uniform(-2, 2)),
            "reg_alpha": float(10 ** rng.uniform(-3, 1)),
            "cat_smooth": float(rng.choice([10, 30, 100])),
            "max_cat_to_onehot": 8, "random_state": 0, "n_jobs": 16,
        }
        m = lgb.LGBMClassifier(**p).fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc",
                                        callbacks=[lgb.early_stopping(100, verbose=False)])
        a = m.best_score_["valid_0"]["auc"]
        log.append({"trial": t, "val_auc": a, "best_iter": m.best_iteration_})
        if best is None or a > best[0]:
            best = (a, p, m.best_iteration_)
        print(f"[gbm] trial {t} val_auc {a:.5f} best so far {best[0]:.5f}", flush=True)
    _, p, it = best
    preds, imp = [], None
    for s in seeds:
        q = dict(p, n_estimators=it, random_state=s)
        m = lgb.LGBMClassifier(**q).fit(Xtr, ytr)
        preds.append(m.predict_proba(Xte)[:, 1])
        if imp is None:
            g = m.booster_.feature_importance("gain")
            imp = sorted(zip(m.booster_.feature_name(), (g / g.sum()).tolist()), key=lambda z: -z[1])[:15]
    return preds, {"params": p, "best_iter": it, "val_auc": best[0], "trials": log, "top_gain": imp}


class FTTransformer(nn.Module):
    """Feature tokenizer plus transformer (Gorishniy et al., 2021), written from scratch."""

    def __init__(self, n_num, cards, d=128, layers=3, heads=8, drop=0.1, ff_mult=2):
        super().__init__()
        self.w = nn.Parameter(torch.randn(n_num, d) * 0.02)
        self.b = nn.Parameter(torch.zeros(n_num, d))
        self.emb = nn.ModuleList([nn.Embedding(c, d) for c in cards])
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, d * ff_mult, drop, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.head = nn.Sequential(nn.LayerNorm(d), nn.ReLU(), nn.Linear(d, 1))

    def forward(self, xn, xc):
        tok = xn.unsqueeze(-1) * self.w + self.b
        cat = torch.stack([e(xc[:, j]) for j, e in enumerate(self.emb)], 1)
        x = torch.cat([self.cls.expand(len(xn), -1, -1), tok, cat], 1)
        return self.head(self.enc(x)[:, 0]).squeeze(-1)


def predict_ftt(model, xn, xc, dev, bs=4096):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        for i in range(0, len(xn), bs):
            out.append(torch.sigmoid(model(xn[i:i + bs].to(dev), xc[i:i + bs].to(dev)).float()).cpu())
    return torch.cat(out).numpy()


def train_ftt(cfg, data, cards, dev, seed, max_epochs=25, patience=4, fixed_epochs=None):
    (xn_tr, xc_tr, y_tr), (xn_va, xc_va, y_va) = data
    set_seed(seed)
    model = FTTransformer(xn_tr.shape[1], cards, cfg["d"], cfg["layers"], 8, cfg["drop"]).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    n, bs = len(xn_tr), cfg["bs"]
    total = (fixed_epochs or max_epochs) * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=total, pct_start=0.1)
    lossf = nn.BCEWithLogitsLoss()
    best, best_state, bad, step = (-1, 0), None, 0, 0
    for ep in range(fixed_epochs or max_epochs):
        model.train()
        perm = torch.randperm(n, device=xn_tr.device)
        for i in range(0, n - bs + 1, bs):
            idx = perm[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = lossf(model(xn_tr[idx].to(dev), xc_tr[idx].to(dev)).float(), y_tr[idx].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total - 1:
                sched.step()
            step += 1
        if fixed_epochs:
            continue
        a = binary_report(y_va.cpu().numpy(), predict_ftt(model, xn_va, xc_va, dev))["auc"]
        if a > best[0]:
            best, bad = (a, ep + 1), 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, best


def run_ftt(prep, tr, va, te, trials, seeds, dev):
    def tens(d):
        xn, xc = prep.transform(d)
        return (torch.tensor(xn).to(dev), torch.tensor(xc).to(dev),
                torch.tensor(d["y"].values, dtype=torch.float32).to(dev))

    dtr, dva, dte = tens(tr), tens(va), tens(te)
    rng = np.random.default_rng(1)
    best, log = None, []
    for t in range(trials):
        cfg = {"d": int(rng.choice([64, 128, 192])), "layers": int(rng.choice([2, 3, 4])),
               "drop": float(rng.choice([0.0, 0.1, 0.2])), "lr": float(10 ** rng.uniform(-4, -2.7)),
               "wd": float(10 ** rng.uniform(-6, -2)), "bs": int(rng.choice([512, 1024, 2048]))}
        t0 = time.time()
        _, (a, ep) = train_ftt(cfg, (dtr, dva), prep.cards, dev, seed=0)
        log.append({"trial": t, "val_auc": a, "epochs": ep, **cfg})
        if best is None or a > best[0]:
            best = (a, cfg, ep)
        print(f"[ftt] trial {t} val_auc {a:.5f} ep {ep} {time.time() - t0:.0f}s best {best[0]:.5f} {cfg}", flush=True)
    _, cfg, _ = best
    preds, vals = [], []
    for s in seeds:
        model, (a, ep) = train_ftt(cfg, (dtr, dva), prep.cards, dev, seed=s)
        vals.append(a)
        preds.append(predict_ftt(model, dte[0], dte[1], dev))
        print(f"[ftt] seed {s} val_auc {a:.5f} ep {ep}", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    return preds, {"config": cfg, "val_auc_search": best[0], "val_auc_seeds": vals, "trials": log, "params": n_par}


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="borrower", choices=["borrower", "with_pricing"])
    ap.add_argument("--gbm-trials", type=int, default=40)
    ap.add_argument("--ftt-trials", type=int, default=20)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    out = f"results/p1_{a.spec}"
    os.makedirs(out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = list(range(a.seeds))
    t0 = time.time()

    parts, num, cat, info = load(a.spec)
    tr, va, te = parts["train"], parts["val"], parts["test"]
    yte = te["y"].values
    print(info, flush=True)
    prep = Prep(num, cat).fit(tr)
    res = {"spec": a.spec, "data": info, "n_numeric": len(num), "n_categorical": len(cat),
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "models": {}}

    p_lr, meta = run_logit(prep, tr, va, te)
    res["models"]["logistic"] = {"test": binary_report(yte, p_lr), "meta": meta}
    print("logit", res["models"]["logistic"]["test"], flush=True)

    gbm_preds, meta = run_gbm(tr, va, te, num, cat, a.gbm_trials, seeds)
    p_gbm = np.mean(gbm_preds, 0)
    res["models"]["gbm"] = {"test": binary_report(yte, p_gbm), "meta": meta,
                            "single_seed_auc": [binary_report(yte, p)["auc"] for p in gbm_preds]}
    print("gbm", res["models"]["gbm"]["test"], flush=True)

    ftt_preds, meta = run_ftt(prep, tr, va, te, a.ftt_trials, seeds, dev)
    p_ftt = np.mean(ftt_preds, 0)
    res["models"]["ftt"] = {"test": binary_report(yte, p_ftt), "meta": meta,
                            "single_seed_auc": [binary_report(yte, p)["auc"] for p in ftt_preds]}
    print("ftt", res["models"]["ftt"]["test"], flush=True)

    p_blend = (p_gbm + p_ftt) / 2
    res["models"]["blend_gbm_ftt"] = {"test": binary_report(yte, p_blend)}
    res["auc_diff"] = {
        "ftt_minus_gbm": paired_bootstrap_auc(yte, p_ftt, p_gbm),
        "gbm_minus_logistic": paired_bootstrap_auc(yte, p_gbm, p_lr),
        "blend_minus_gbm": paired_bootstrap_auc(yte, p_blend, p_gbm),
    }
    q = te["issue"].dt.quarter.values
    res["auc_by_test_quarter"] = {
        f"2015Q{k}": {"n": int((q == k).sum()), "default_rate": float(yte[q == k].mean()),
                      **{m: binary_report(yte[q == k], p[q == k])["auc"]
                         for m, p in [("logistic", p_lr), ("gbm", p_gbm), ("ftt", p_ftt)]}}
        for k in (1, 2, 3, 4)}
    res["reliability"] = {m: reliability(yte, p) for m, p in [("logistic", p_lr), ("gbm", p_gbm), ("ftt", p_ftt)]}
    res["minutes"] = (time.time() - t0) / 60
    save_json(res, f"{out}/results.json")
    np.savez_compressed(f"{out}/test_preds.npz", y=yte, logistic=p_lr, gbm=p_gbm, ftt=p_ftt)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5.2, 5))
    for m, lab in [("logistic", "Logistic regression"), ("gbm", "Gradient boosting"), ("ftt", "Tabular transformer")]:
        r = res["reliability"][m]
        ax.plot([x[0] for x in r], [x[1] for x in r], marker="o", ms=4, label=lab)
    lim = max(max(x[1] for x in res["reliability"]["gbm"]), max(x[0] for x in res["reliability"]["gbm"])) * 1.1
    ax.plot([0, lim], [0, lim], color="grey", lw=1, ls="--")
    ax.set_xlabel("Predicted default rate (decile mean)")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration on 2015 loans (trained on 2007 to 2013)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(f"{out}/calibration.png", dpi=160)
    print("done", res["minutes"], "min", flush=True)


if __name__ == "__main__":
    main()
