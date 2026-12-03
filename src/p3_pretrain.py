"""Project 3. Pretraining on payment histories, then fine-tuning.

Question: does self-supervised pretraining on unlabelled payment histories help default and loss
prediction, and how does the answer change with 1%, 10% and 100% of the training labels?

Pretraining uses the training vintages only, with no labels: hide 30% of the months and predict them.
The same architecture is then trained from scratch and fine-tuned from the pretrained weights on
identical labelled subsets, with three seeds per arm. Gradient boosting on summaries is run on the
same subsets as a reference.

Usage: python src/p3_pretrain.py [--epochs 10] [--seeds 3]
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn

from common import fast_auc, save_json
from seqdata import (STATIC_CAT, STATIC_NUM, LossModel, SeqEncoder, StaticPrep, load_split, loss_report,
                     paired_bootstrap, predict_loss, summary_features, to_tensors, train_loss_model)

OUT = os.environ.get("P3_OUT", "results/p3_pretrain")
P2 = os.environ.get("P2_OUT", "results/p2_loss")
FRACTIONS = [0.01, 0.10, 1.00]
N_DQ = 7  # delinquency status 0..6 (6 means six or more months past due)


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Pretrainer(nn.Module):
    def __init__(self, enc):
        super().__init__()
        self.enc = enc
        self.dq = nn.Linear(enc.d, N_DQ)
        self.cont = nn.Linear(enc.d, 2)  # balance ratio, rate change

    def forward(self, seq, xn, xc, mask):
        h = self.enc(seq, xn, xc, mask)[:, 2:]
        return self.dq(h), self.cont(h)


def masked_loss(model, seq, xn, xc, rate=0.3):
    mask = torch.rand(seq.shape[:2], device=seq.device) < rate
    mask[torch.arange(len(seq), device=seq.device), torch.randint(0, seq.shape[1], (len(seq),), device=seq.device)] = True
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=seq.is_cuda):
        dq_logit, cont = model(seq, xn, xc, mask)
    tgt = seq[:, :, 0].long()[mask]
    ce = nn.functional.cross_entropy(dq_logit.float()[mask], tgt)
    mse = ((cont.float()[mask] - seq[:, :, [2, 4]][mask]) ** 2).mean()
    acc = (dq_logit.float()[mask].argmax(-1) == tgt).float().mean()
    dq = tgt > 0  # months that were actually delinquent: the hard part of the task
    acc_dq = (dq_logit.float()[mask].argmax(-1)[dq] == tgt[dq]).float().mean().item() if dq.any() else float("nan")
    return ce + mse, ce.item(), mse.item(), acc.item(), (tgt == 0).float().mean().item(), acc_dq


def pretrain(enc, tr, va, cfg, epochs):
    model = Pretrainer(enc).to(tr["seq"].device)
    n, bs = len(tr["seq"]), 4096
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    total = epochs * (n // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=total, pct_start=0.05)
    hist, step = [], 0
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n, device=tr["seq"].device)
        for i in range(0, (n // bs) * bs, bs):
            b = perm[i:i + bs]
            loss, *_ = masked_loss(model, tr["seq"][b], tr["xn"][b], tr["xc"][b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total - 1:
                sched.step()
            step += 1
        model.eval()
        torch.manual_seed(123)
        agg = []
        with torch.no_grad():
            for i in range(0, len(va["seq"]), 16384):
                _, ce, mse, acc, base, acc_dq = masked_loss(model, va["seq"][i:i + 16384], va["xn"][i:i + 16384], va["xc"][i:i + 16384])
                agg.append((ce, mse, acc, base, acc_dq))
        ce, mse, acc, base, acc_dq = np.nanmean(agg, 0)
        hist.append({"epoch": ep + 1, "val_ce": ce, "val_mse": mse, "val_masked_month_acc": acc,
                     "always_current_baseline_acc": base, "val_acc_on_delinquent_months": acc_dq})
        log(f"[pretrain] epoch {ep + 1} val ce {ce:.4f} mse {mse:.5f} masked-month accuracy {acc:.4f} "
            f"(always-current baseline {base:.4f}), on delinquent months {acc_dq:.4f}")
    return hist


def gbm_reference(tr, va, te, prep, idx, va_idx, params, seed):
    import lightgbm as lgb

    def X(d, ix=None):
        _, xc = prep.transform(d)
        m = np.hstack([d["static_num"], xc.astype(np.float32), summary_features(d["seq"])[0]])
        return m if ix is None else m[ix]

    cat_idx = list(range(len(STATIC_NUM), len(STATIC_NUM) + len(STATIC_CAT)))
    Xtr, Xva, Xte = X(tr, idx), X(va, va_idx), X(te)
    ytr, yva = tr["event"][idx], va["event"][va_idx]
    p = dict(params, n_estimators=3000, random_state=seed, min_child_samples=min(params["min_child_samples"], max(5, len(idx) // 200)))
    clf = lgb.LGBMClassifier(**p).fit(Xtr, ytr, eval_set=[(Xva, yva)], eval_metric="auc", categorical_feature=cat_idx,
                                      callbacks=[lgb.early_stopping(50, verbose=False)])
    pe = clf.predict_proba(Xte)[:, 1]
    pos, posv = ytr > 0, yva > 0
    reg = lgb.LGBMRegressor(**dict(p, objective="regression")).fit(
        Xtr[pos], tr["loss_rate"][idx][pos], eval_set=[(Xva[posv], va["loss_rate"][va_idx][posv])],
        categorical_feature=cat_idx, callbacks=[lgb.early_stopping(50, verbose=False)])
    return pe, pe * np.clip(reg.predict(Xte), 0, None)


def slim(rep):
    return {k: v for k, v in rep.items() if not isinstance(v, (list, dict))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    dev = "cuda"
    t0 = time.time()

    cfg = json.load(open(f"{P2}/best_seq_config.json"))["config"]
    gbm_params = json.load(open(f"{P2}/results.json"))["models"]["gbm_summaries"]["meta"]["params"]
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    prep = StaticPrep().fit(tr)
    tr_t, va_t, te_t = (to_tensors(d, prep, dev) for d in (tr, va, te))
    n_static = tr_t["xn"].shape[1]

    def new_encoder():
        return SeqEncoder(n_static, prep.cards, d=cfg["d"], layers=cfg["layers"], drop=cfg["drop"])

    torch.manual_seed(0)
    enc = new_encoder()
    hist = pretrain(enc, tr_t, va_t, cfg, a.epochs)
    pre_state = {k: v.detach().clone() for k, v in enc.state_dict().items()}
    torch.save(pre_state, f"{OUT}/pretrained_encoder.pt")
    res = {"config": cfg, "pretraining": {"epochs": a.epochs, "sequences": int(len(tr["event"])), "history": hist,
                                          "minutes": (time.time() - t0) / 60}, "runs": [], "summary": {}}

    preds = {}
    for frac in FRACTIONS:
        for seed in range(a.seeds):
            rng = np.random.default_rng(1000 + seed)
            n_tr, n_va = len(tr["event"]), len(va["event"])
            idx = np.sort(rng.choice(n_tr, int(round(frac * n_tr)), replace=False)) if frac < 1 else np.arange(n_tr)
            va_idx = np.sort(rng.choice(n_va, int(round(frac * n_va)), replace=False)) if frac < 1 else np.arange(n_va)
            kw = {} if frac == 1 else {"max_epochs": 30, "patience": 5}
            for arm in ["scratch", "pretrained"]:
                torch.manual_seed(seed)
                e = new_encoder()
                if arm == "pretrained":
                    e.load_state_dict(pre_state)
                model = LossModel(e).to(dev)
                ts = time.time()
                va_auc, ep = train_loss_model(model, tr_t, va_t, cfg, seed, idx=idx, va_idx=va_idx, **kw)
                p, sv = predict_loss(model, te_t)
                rep = slim(loss_report(te, p, p * sv))
                res["runs"].append({"fraction": frac, "seed": seed, "arm": arm, "labels": int(len(idx)),
                                    "label_events": int(tr["event"][idx].sum()), "val_auc": va_auc, "epochs": ep, **rep})
                preds.setdefault((frac, arm), []).append((p, p * sv))
                log(f"frac {frac} seed {seed} {arm}: test auc {rep['auc_event']:.4f} rmse {rep['rmse']:.5f} "
                    f"top10 {rep['loss_captured_top_10pct']:.4f} ep {ep} {time.time() - ts:.0f}s")
            p, el = gbm_reference(tr, va, te, prep, idx, va_idx, gbm_params, seed)
            rep = slim(loss_report(te, p, el))
            res["runs"].append({"fraction": frac, "seed": seed, "arm": "gbm_summaries", "labels": int(len(idx)), **rep})
            preds.setdefault((frac, "gbm_summaries"), []).append((p, el))
            log(f"frac {frac} seed {seed} gbm_summaries: test auc {rep['auc_event']:.4f} rmse {rep['rmse']:.5f} top10 {rep['loss_captured_top_10pct']:.4f}")
            save_json(res, f"{OUT}/results.json")

    for frac in FRACTIONS:
        s = {}
        for arm in ["scratch", "pretrained", "gbm_summaries"]:
            runs = [r for r in res["runs"] if r["fraction"] == frac and r["arm"] == arm]
            s[arm] = {m: {"mean": float(np.mean([r[m] for r in runs])), "sd": float(np.std([r[m] for r in runs], ddof=1))}
                      for m in ["auc_event", "rmse", "loss_captured_top_10pct", "spearman"]}
        avg = {arm: tuple(np.mean([x[j] for x in preds[(frac, arm)]], 0) for j in (0, 1))
               for arm in ["scratch", "pretrained", "gbm_summaries"]}
        s["seed_averaged_pretrained_minus_scratch"] = paired_bootstrap(te, avg["pretrained"], avg["scratch"], n_boot=200)
        s["seed_averaged_pretrained_minus_gbm"] = paired_bootstrap(te, avg["pretrained"], avg["gbm_summaries"], n_boot=200)
        res["summary"][str(frac)] = s
        log(frac, json.dumps(s, default=float)[:600])
    res["minutes"] = (time.time() - t0) / 60
    save_json(res, f"{OUT}/results.json")
    log("done", round(res["minutes"], 1), "min")


if __name__ == "__main__":
    main()
