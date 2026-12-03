"""Project 2. Mortgage loss prediction on Fannie Mae loans.

Question: do the first 12 monthly payment records improve loss estimates when read as a sequence,
compared with gradient boosting on summaries of the same 12 months?

Every model is a hurdle model: P(any credit loss) times expected severity given a loss.
Train on 2005 to 2006 acquisitions, tune on 2007 H1, test once on 2007 H2 to 2008.

Usage: python src/p2_loss.py [--gbm-trials 8] [--seq-trials 8] [--seeds 3]
"""
import argparse
import os
import time

import numpy as np
import torch

from common import fast_auc, save_json
from seqdata import (STATIC_CAT, STATIC_NUM, LossModel, SeqEncoder, StaticPrep, load_split, loss_report,
                     paired_bootstrap, predict_loss, summary_features, to_tensors, train_loss_model)

OUT = os.environ.get("P2_OUT", "results/p2_loss")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def tree_matrix(d, prep, kind):
    """Static features for trees: raw numerics (NaN kept) plus integer-coded categoricals."""
    xn = d["static_num"]
    _, xc = prep.transform(d)
    names = STATIC_NUM + STATIC_CAT
    blocks = [xn, xc.astype(np.float32)]
    if kind == "summaries":
        s, sn = summary_features(d["seq"])
        blocks.append(s)
        names = names + sn
    elif kind == "flat":
        f = d["seq"].reshape(len(xn), -1)
        blocks.append(f)
        names = names + [f"m{t}_{c}" for t in range(d["seq"].shape[1]) for c in
                         ["delinq", "delinq_unknown", "upb_ratio", "upb_missing", "rate_delta", "modified", "loan_age"]]
    return np.hstack(blocks), names


def run_gbm(kind, tr, va, te, prep, trials, seeds):
    import lightgbm as lgb

    Xtr, names = tree_matrix(tr, prep, kind)
    Xva, _ = tree_matrix(va, prep, kind)
    Xte, _ = tree_matrix(te, prep, kind)
    cat_idx = list(range(len(STATIC_NUM), len(STATIC_NUM) + len(STATIC_CAT)))
    rng = np.random.default_rng(0)
    best = None
    for t in range(trials):
        p = {"objective": "binary", "verbosity": -1, "n_estimators": 3000, "learning_rate": 0.05,
             "num_leaves": int(rng.choice([31, 63, 127, 255])),
             "min_child_samples": int(rng.choice([50, 100, 200, 500])),
             "subsample": float(rng.uniform(0.6, 1.0)), "subsample_freq": 1,
             "colsample_bytree": float(rng.uniform(0.4, 1.0)),
             "reg_lambda": float(10 ** rng.uniform(-1, 2)), "random_state": 0,
             "n_jobs": int(os.environ.get("N_JOBS", 12))}
        m = lgb.LGBMClassifier(**p).fit(Xtr, tr["event"], eval_set=[(Xva, va["event"])], eval_metric="auc",
                                        categorical_feature=cat_idx,
                                        callbacks=[lgb.early_stopping(50, verbose=False)])
        a = m.best_score_["valid_0"]["auc"]
        log(f"[gbm {kind}] trial {t} val_auc {a:.5f} it {m.best_iteration_}")
        if best is None or a > best[0]:
            best = (a, p, m.best_iteration_)
    _, p, it = best
    pos_tr, pos_va = tr["event"] > 0, va["event"] > 0
    ps, ss, imp = [], [], None
    for s in seeds:
        clf = lgb.LGBMClassifier(**dict(p, n_estimators=it, random_state=s)).fit(
            Xtr, tr["event"], categorical_feature=cat_idx)
        reg = lgb.LGBMRegressor(**dict(p, objective="regression", n_estimators=2000, random_state=s)).fit(
            Xtr[pos_tr], tr["loss_rate"][pos_tr], eval_set=[(Xva[pos_va], va["loss_rate"][pos_va])],
            categorical_feature=cat_idx, callbacks=[lgb.early_stopping(50, verbose=False)])
        ps.append(clf.predict_proba(Xte)[:, 1])
        ss.append(np.clip(reg.predict(Xte), 0, None))
        if imp is None:
            g = clf.booster_.feature_importance("gain")
            imp = sorted(zip(names, (g / g.sum()).tolist()), key=lambda z: -z[1])[:12]
    p_event, sev = np.mean(ps, 0), np.mean(ss, 0)
    return (p_event, p_event * sev), {"val_auc": best[0], "params": p, "best_iter": it, "top_gain": imp,
                                      "n_features": len(names)}


def run_seq(tr_t, va_t, te_t, prep, trials, seeds, n_static):
    rng = np.random.default_rng(1)
    best, trial_log = None, []
    for t in range(trials):
        cfg = {"d": int(rng.choice([64, 128, 192])), "layers": int(rng.choice([2, 3, 4])),
               "drop": float(rng.choice([0.0, 0.1])), "lr": float(10 ** rng.uniform(-3.5, -2.7)),
               "wd": float(10 ** rng.uniform(-5, -2)), "bs": int(rng.choice([2048, 4096])),
               "sev_w": float(rng.choice([1.0, 5.0, 20.0]))}
        model = LossModel(SeqEncoder(n_static, prep.cards, d=cfg["d"], layers=cfg["layers"], drop=cfg["drop"])
                          ).to(tr_t["seq"].device)
        t0 = time.time()
        a, ep = train_loss_model(model, tr_t, va_t, cfg, seed=0)
        trial_log.append({"trial": t, "val_auc": a, "epochs": ep, **cfg})
        if best is None or a > best[0]:
            best = (a, cfg)
        log(f"[seq] trial {t} val_auc {a:.5f} ep {ep} {time.time() - t0:.0f}s {cfg}")
    cfg = best[1]
    ps, ss, vals = [], [], []
    for s in seeds:
        model = LossModel(SeqEncoder(n_static, prep.cards, d=cfg["d"], layers=cfg["layers"], drop=cfg["drop"])
                          ).to(tr_t["seq"].device)
        a, ep = train_loss_model(model, tr_t, va_t, cfg, seed=s)
        p, sv = predict_loss(model, te_t)
        ps.append(p), ss.append(sv), vals.append(a)
        log(f"[seq] seed {s} val_auc {a:.5f} ep {ep}")
    p_event, sev = np.mean(ps, 0), np.mean(ss, 0)
    n_par = sum(x.numel() for x in model.parameters())
    return (p_event, p_event * sev), {"config": cfg, "val_auc_seeds": vals, "trials": trial_log, "params": n_par}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gbm-trials", type=int, default=8)
    ap.add_argument("--seq-trials", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = list(range(a.seeds))
    t0 = time.time()

    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    prep = StaticPrep().fit(tr)
    res = {"data": {k: {"n": int(len(d["event"])), "loss_event_rate": float(d["event"].mean()),
                        "loss_pct_of_balance": float(100 * (d["loss_rate"] * d["orig_upb"]).sum() / d["orig_upb"].sum())}
                    for k, d in [("train", tr), ("val", va), ("test", te)]},
           "device": torch.cuda.get_device_name(0) if dev == "cuda" else "cpu", "models": {}}
    log(res["data"])

    preds = {}
    for kind in ["static", "summaries", "flat"]:
        preds[f"gbm_{kind}"], meta = run_gbm(kind, tr, va, te, prep, a.gbm_trials, seeds)
        res["models"][f"gbm_{kind}"] = {"test": loss_report(te, *preds[f"gbm_{kind}"]), "meta": meta}
        log(kind, {k: v for k, v in res["models"][f"gbm_{kind}"]["test"].items() if not isinstance(v, (list, dict))})
        save_json(res, f"{OUT}/results.json")

    tr_t, va_t, te_t = (to_tensors(d, prep, dev) for d in (tr, va, te))
    n_static = tr_t["xn"].shape[1]
    preds["seq_transformer"], meta = run_seq(tr_t, va_t, te_t, prep, a.seq_trials, seeds, n_static)
    res["models"]["seq_transformer"] = {"test": loss_report(te, *preds["seq_transformer"]), "meta": meta}
    log("seq", {k: v for k, v in res["models"]["seq_transformer"]["test"].items() if not isinstance(v, (list, dict))})

    blend = tuple((x + y) / 2 for x, y in zip(preds["seq_transformer"], preds["gbm_summaries"]))
    res["models"]["blend_seq_gbm_summaries"] = {"test": loss_report(te, *blend)}
    res["differences"] = {
        "seq_minus_gbm_summaries": paired_bootstrap(te, preds["seq_transformer"], preds["gbm_summaries"]),
        "seq_minus_gbm_flat": paired_bootstrap(te, preds["seq_transformer"], preds["gbm_flat"]),
        "gbm_summaries_minus_gbm_static": paired_bootstrap(te, preds["gbm_summaries"], preds["gbm_static"]),
    }
    res["minutes"] = (time.time() - t0) / 60
    save_json(res, f"{OUT}/results.json")
    np.savez_compressed(f"{OUT}/test_preds.npz", event=te["event"], loss_rate=te["loss_rate"], orig_upb=te["orig_upb"],
                        quarter=te["quarter"], **{f"{k}_p": v[0] for k, v in preds.items()},
                        **{f"{k}_el": v[1] for k, v in preds.items()})
    save_json({"config": res["models"]["seq_transformer"]["meta"]["config"]}, f"{OUT}/best_seq_config.json")
    log("done", round(res["minutes"], 1), "min")


if __name__ == "__main__":
    main()
