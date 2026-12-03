"""Data loading, time splits, features and the sequence model shared by projects 2 and 3."""
import os

import numpy as np
import torch
import torch.nn as nn

from common import fast_auc, ks_stat

PREP = "data/fnma_prepared"
SPLITS = {
    "train": [f"{y}Q{q}" for y in (2005, 2006) for q in (1, 2, 3, 4)],
    "val": ["2007Q1", "2007Q2"],
    "test": ["2007Q3", "2007Q4", "2008Q1", "2008Q2", "2008Q3", "2008Q4"],
}
SEQ_FEATURES = ["delinq", "delinq_unknown", "upb_ratio", "upb_missing", "rate_delta", "modified", "loan_age"]
STATIC_NUM = ["orig_rate", "orig_upb", "term", "ltv", "cltv", "n_borrowers", "dti", "fico", "mi_pct", "n_units"]
STATIC_CAT = ["channel", "first_time_buyer", "purpose", "property_type", "occupancy", "state", "amortization"]


def load_split(name: str) -> dict:
    parts = []
    for q in SPLITS[name]:
        z = np.load(f"{PREP}/{q}.npz", allow_pickle=False)
        d = {k: z[k] for k in z.files}
        d["quarter"] = np.array([q] * len(d["loss_rate"]))
        parts.append(d)
    out = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    frac = float(os.environ.get("SMOKE_FRAC", 1))
    if frac < 1:  # quick end-to-end check on a random subset of loans
        keep = np.random.default_rng(0).random(len(out["loss_rate"])) < frac
        out = {k: v[keep] for k, v in out.items()}
    out["event"] = (out["loss_rate"] > 0).astype(np.float32)
    return out


class StaticPrep:
    """Fit on training vintages only."""

    def fit(self, d):
        x = d["static_num"].copy()
        x[:, 1] = np.log(x[:, 1])
        self.med = np.nanmedian(x, 0)
        self.flag = np.where(np.isnan(x).mean(0) > 0.001)[0]
        xi = np.where(np.isnan(x), self.med, x)
        self.mu, self.sd = xi.mean(0), xi.std(0) + 1e-6
        self.levels = []
        for j in range(d["static_cat"].shape[1]):
            v, c = np.unique(d["static_cat"][:, j], return_counts=True)
            self.levels.append({a: i + 1 for i, a in enumerate(v[c >= 50])})
        return self

    def transform(self, d):
        x = d["static_num"].copy()
        x[:, 1] = np.log(x[:, 1])
        miss = np.isnan(x)
        xi = (np.where(miss, self.med, x) - self.mu) / self.sd
        xn = np.hstack([xi, miss[:, self.flag]]).astype(np.float32)
        xc = np.stack([np.array([lv.get(a, 0) for a in d["static_cat"][:, j]], dtype=np.int64)
                       for j, lv in enumerate(self.levels)], 1)
        return xn, xc

    @property
    def cards(self):
        return [len(lv) + 1 for lv in self.levels]


def summary_features(seq: np.ndarray):
    """Hand-built summaries of the 12-month window, the classical way to feed history to a tree model."""
    dq, unk = seq[:, :, 0], seq[:, :, 1]
    upb, upb_miss = seq[:, :, 2], seq[:, :, 3]
    T = seq.shape[1]
    idx = np.arange(T)[None, :]
    is_dq = dq >= 1
    last_dq_month = np.where(is_dq, idx, -1).max(1)
    first_dq_month = np.where(is_dq, idx, T).min(1)
    cols = {
        "dq_max": dq.max(1),
        "dq_months_1plus": is_dq.sum(1),
        "dq_months_2plus": (dq >= 2).sum(1),
        "dq_last": dq[:, -1],
        "dq_last3_max": dq[:, -3:].max(1),
        "dq_months_since_last": np.where(last_dq_month >= 0, T - 1 - last_dq_month, T),
        "dq_first_month": first_dq_month,
        "dq_worsenings": (np.diff(dq, axis=1) > 0).sum(1),
        "dq_cures": (np.diff(dq, axis=1) < 0).sum(1),
        "dq_unknown_months": unk.sum(1),
        "upb_last": upb[:, -1],
        "upb_paydown_6m": np.where((upb_miss[:, 6] == 0) & (upb_miss[:, -1] == 0), upb[:, 6] - upb[:, -1], np.nan),
        "upb_missing_months": upb_miss.sum(1),
        "rate_delta_last": seq[:, -1, 4],
        "rate_delta_absmax": np.abs(seq[:, :, 4]).max(1),
        "modified_any": seq[:, :, 5].max(1),
        "loan_age_first": seq[:, 0, 6],
    }
    return np.stack(list(cols.values()), 1).astype(np.float32), list(cols)


class SeqEncoder(nn.Module):
    """Transformer over [CLS, static token, 12 monthly tokens]."""

    def __init__(self, n_static, cards, n_feat=len(SEQ_FEATURES), T=12, d=128, layers=3, heads=8, drop=0.1):
        super().__init__()
        self.month = nn.Linear(n_feat, d)
        self.pos = nn.Parameter(torch.randn(1, T, d) * 0.02)
        self.mask_tok = nn.Parameter(torch.randn(d) * 0.02)
        self.stat = nn.Sequential(nn.Linear(n_static, d), nn.GELU(), nn.Linear(d, d))
        self.emb = nn.ModuleList([nn.Embedding(c, d) for c in cards])
        self.cls = nn.Parameter(torch.randn(1, 1, d) * 0.02)
        layer = nn.TransformerEncoderLayer(d, heads, d * 2, drop, activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers)
        self.norm = nn.LayerNorm(d)
        self.d, self.T = d, T

    def forward(self, seq, xn, xc, mask=None):
        m = self.month(seq)
        if mask is not None:
            m = torch.where(mask.unsqueeze(-1), self.mask_tok.to(m.dtype), m)
        m = m + self.pos
        s = self.stat(xn) + sum(e(xc[:, j]) for j, e in enumerate(self.emb))
        x = torch.cat([self.cls.expand(len(seq), -1, -1), s.unsqueeze(1), m], 1)
        return self.norm(self.enc(x))  # [:, 0] pooled, [:, 2:] months


class LossModel(nn.Module):
    """Hurdle model: probability of any credit loss, and loss severity given a loss."""

    def __init__(self, enc: SeqEncoder):
        super().__init__()
        self.enc = enc
        self.event = nn.Linear(enc.d, 1)
        self.sev = nn.Linear(enc.d, 1)

    def forward(self, seq, xn, xc):
        h = self.enc(seq, xn, xc)[:, 0]
        return self.event(h).squeeze(-1), nn.functional.softplus(self.sev(h).squeeze(-1))


def to_tensors(d, prep, dev):
    xn, xc = prep.transform(d)
    return {"seq": torch.tensor(d["seq"]).to(dev), "xn": torch.tensor(xn).to(dev), "xc": torch.tensor(xc).to(dev),
            "event": torch.tensor(d["event"]).to(dev), "loss": torch.tensor(d["loss_rate"]).to(dev)}


@torch.no_grad()
def predict_loss(model, t, bs=16384):
    model.eval()
    ps, ss = [], []
    for i in range(0, len(t["seq"]), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=t["seq"].is_cuda):
            lo, sv = model(t["seq"][i:i + bs], t["xn"][i:i + bs], t["xc"][i:i + bs])
        ps.append(torch.sigmoid(lo.float()).cpu())
        ss.append(sv.float().cpu())
    return torch.cat(ps).numpy(), torch.cat(ss).numpy()


def train_loss_model(model, tr, va, cfg, seed, idx=None, va_idx=None, max_epochs=12, patience=3, log=None):
    """Train the hurdle model. `idx` restricts training to a labelled subset (project 3)."""
    torch.manual_seed(seed)
    dev = tr["seq"].device
    idx = torch.arange(len(tr["seq"]), device=dev) if idx is None else torch.as_tensor(idx, device=dev)
    n = len(idx)
    bs = cfg["bs"] if n >= 500_000 else (512 if n >= 100_000 else 256)
    steps_per_epoch = max(1, n // bs)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["wd"])
    total = max_epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["lr"], total_steps=total, pct_start=0.1)
    bce = nn.BCEWithLogitsLoss()
    yv = va["event"].cpu().numpy()
    if va_idx is not None:
        va = {k: v[torch.as_tensor(va_idx, device=dev)] for k, v in va.items()}
        yv = va["event"].cpu().numpy()
    best, state, bad, step = (-1.0, 0), None, 0, 0
    for ep in range(max_epochs):
        model.train()
        perm = idx[torch.randperm(n, device=dev)]
        for i in range(0, steps_per_epoch * bs, bs):
            b = perm[i:i + bs]
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                lo, sv = model(tr["seq"][b], tr["xn"][b], tr["xc"][b])
            y, L = tr["event"][b], tr["loss"][b]
            loss = bce(lo.float(), y)
            pos = y > 0
            if pos.any():
                loss = loss + cfg["sev_w"] * ((sv.float()[pos] - L[pos]) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step < total - 1:
                sched.step()
            step += 1
        p, _ = predict_loss(model, va)
        a = fast_auc(yv, p)
        if log:
            log(f"  epoch {ep + 1} val_auc {a:.5f}")
        if a > best[0]:
            best, bad = (a, ep + 1), 0
            state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    model.load_state_dict(state)
    return best


# ------------------------------------------------------------------ evaluation
def loss_report(d, p_event, exp_loss) -> dict:
    """Metrics for an expected-loss prediction (share of original balance)."""
    from scipy.stats import spearmanr

    y, L, bal = d["event"], d["loss_rate"], d["orig_upb"]
    dollars = L * bal
    order = np.argsort(-exp_loss)
    cum = np.cumsum(dollars[order]) / dollars.sum()
    n = len(L)
    deciles = np.array_split(order, 10)
    out = {
        "auc_event": fast_auc(y, p_event),
        "ks_event": ks_stat(y, p_event),
        "rmse": float(np.sqrt(np.mean((exp_loss - L) ** 2))),
        "mae": float(np.mean(np.abs(exp_loss - L))),
        "spearman": float(spearmanr(exp_loss, L).statistic),
        "loss_captured_top_10pct": float(cum[n // 10 - 1]),
        "loss_captured_top_20pct": float(cum[n // 5 - 1]),
        "cap_auc": float(cum.mean()),
        "pred_total_over_actual": float((exp_loss * bal).sum() / dollars.sum()),
        "decile_table": [{"decile": i + 1, "pred_loss_rate": float(exp_loss[ix].mean()),
                          "actual_loss_rate": float(L[ix].mean())} for i, ix in enumerate(deciles)],
    }
    out["by_quarter"] = {}
    for q in np.unique(d["quarter"]):
        m = d["quarter"] == q
        out["by_quarter"][str(q)] = {
            "n": int(m.sum()), "actual_loss_pct_of_balance": float(100 * dollars[m].sum() / bal[m].sum()),
            "pred_loss_pct_of_balance": float(100 * (exp_loss[m] * bal[m]).sum() / bal[m].sum()),
            "auc_event": fast_auc(y[m], p_event[m])}
    return out


def paired_bootstrap(d, a, b, n_boot=300, seed=0) -> dict:
    """a and b are (p_event, exp_loss) pairs. Returns intervals for a minus b."""
    rng = np.random.default_rng(seed)
    y, L, bal = d["event"], d["loss_rate"], d["orig_upb"]
    n = len(y)

    def stats(i, p, e):
        dollars = L[i] * bal[i]
        o = np.argsort(-e[i])
        cap = dollars[o][: n // 10].sum() / dollars.sum()
        return fast_auc(y[i], p[i]), cap, np.sqrt(np.mean((e[i] - L[i]) ** 2))

    diffs = np.empty((n_boot, 3))
    for k in range(n_boot):
        i = rng.integers(0, n, n)
        diffs[k] = np.subtract(stats(i, *a), stats(i, *b))
    full = np.subtract(stats(np.arange(n), *a), stats(np.arange(n), *b))
    return {name: {"diff": float(full[j]), "ci_low": float(np.quantile(diffs[:, j], 0.025)),
                   "ci_high": float(np.quantile(diffs[:, j], 0.975))}
            for j, name in enumerate(["auc_event", "loss_captured_top_10pct", "rmse"])}
