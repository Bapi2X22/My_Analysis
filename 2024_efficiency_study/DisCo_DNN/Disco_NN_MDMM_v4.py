"""
Parametric Double-DisCo (PyTorch), one-mass-per-batch training.

    input (n_features, incl. mass_point)
      -> non-mass features: FIXED standardisation (mean/std from the train split, stored as buffers)
         mass_point:        (m - m_mean) / m_std
      -> Linear(200)+ReLU -> LayerNorm
      -> head 1: Linear(200)+ReLU -> Dropout -> Linear(1)+Sigmoid
      -> head 2: Linear(200)+ReLU -> Dropout -> Linear(1)+Sigmoid
    output: scores (batch, 2) = [s1, s2]

Why no BatchNorm: every training batch has a single mass hypothesis, so batch statistics would be
those of one mass while the eval-mode running averages mix all masses. Fixed standardisation and
LayerNorm are batch independent, so train and eval behave identically.

Batches (MassBatcher): one mass hypothesis m per batch.
    - n_bkg random background events (mass_point set to m) + the signal events of mass m
    - signal weights rescaled inside the batch so sum(w_sig) == sum(w_bkg)
    - DisCo and closure are evaluated on the whole background of the batch (one mass), no grouping
    - `accum` batches (distinct masses) are accumulated before every optimiser step, so a step is
      not pulled towards a single mass; an epoch = `passes` passes over all masses in random order.

Loss: MDMM (default)  min BCE  s.t. L_DisCo <= eps_disco, L_closure <= eps_closure
      or "fixed" weighted sum (lambda_bce=1, lambda_disco=10, lambda_closure=1).

Label convention: y = 1 signal, y = 0 background.  This script is parametric only (needs mass_point).
"""
import argparse
import copy
import datetime
import inspect
import os
import platform
import random
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, LogNorm

N_HIDDEN = 200
EPS = 1e-8
BCE_EPS = 1e-6      # 1 - 1e-8 == 1.0 in float32, so the old clamp did nothing at the upper end

output_dir = os.environ.get("DNN_OUTPUT_DIR", os.path.join(os.getcwd(), "Model_output"))
os.makedirs(output_dir, exist_ok=True)


# --------------------------------------------------------------------------
# Event weights
# --------------------------------------------------------------------------
def preprocess_weights(y, w):
    """Negative-weight treatment (|w| rescaled to keep the class total) + global sig/bkg equalisation.
    The per-mass sig/bkg balance is imposed batch by batch in MassBatcher."""
    y = torch.as_tensor(y).double()
    w = torch.as_tensor(w).double().clone()
    sig, bkg = y == 1, y == 0
    for m in (sig, bkg):
        orig_sum = w[m].sum()
        w[m] = w[m].abs()
        w[m] = w[m] * (orig_sum / w[m].sum())
    w[sig] = w[sig] * (w[bkg].sum() / w[sig].sum())
    print(f"sum w (sig) = {w[sig].sum().item():.6g} | sum w (bkg) = {w[bkg].sum().item():.6g}")
    return w.float()


def set_seed(seed=42, deterministic=True):
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class DoubleDisCo(nn.Module):
    def __init__(self, n_features, mass_col, n_hidden=N_HIDDEN, dropout=0.2, m_mean=36.0, m_std=15.0):
        super().__init__()
        self.mass_col, self.m_mean, self.m_std = int(mass_col), float(m_mean), float(m_std)
        other = [i for i in range(n_features) if i != mass_col]
        self.register_buffer("other_idx", torch.tensor(other, dtype=torch.long), persistent=False)
        self.register_buffer("x_mean", torch.zeros(n_features - 1))     # set from the train split
        self.register_buffer("x_std", torch.ones(n_features - 1))
        self.pre_disc_0 = nn.Linear(n_features, n_hidden)
        self.pre_disc_1 = nn.LayerNorm(n_hidden)

        self.disc_1 = nn.Linear(n_hidden, n_hidden)
        self.dropout_3 = nn.Dropout(dropout)
        self.disc_2 = nn.Linear(n_hidden, 1)
        self.disc_3 = nn.Linear(n_hidden, n_hidden)
        self.dropout_4 = nn.Dropout(dropout)
        self.disc_4 = nn.Linear(n_hidden, 1)

    @torch.no_grad()
    def set_norm(self, X_train):
        Xo = X_train[:, self.other_idx.cpu()]
        self.x_mean.copy_(Xo.mean(0))
        self.x_std.copy_(Xo.std(0).clamp_min(1e-6))

    def forward(self, x):
        m = ((x[:, self.mass_col] - self.m_mean) / self.m_std)[:, None]
        z = (x[:, self.other_idx] - self.x_mean) / self.x_std
        x = torch.cat([z, m], dim=1)
        x = F.relu(self.pre_disc_0(x))
        x = self.pre_disc_1(x)
        s1 = torch.sigmoid(self.disc_2(self.dropout_3(F.relu(self.disc_1(x)))))
        s2 = torch.sigmoid(self.disc_4(self.dropout_4(F.relu(self.disc_3(x)))))
        return torch.cat([s1, s2], dim=1)


# --------------------------------------------------------------------------
# One-mass-per-batch sampler
# --------------------------------------------------------------------------
class MassBatcher:
    """Batches with a single mass hypothesis. shuffle=False gives a fixed, reproducible set (validation)."""

    def __init__(self, X, y, w, idx, mass_col, masses, n_bkg, n_sig, accum=4, passes=1,
                 seed=0, device="cpu", shuffle=True):
        self.X, self.y, self.w = X.to(device), y.to(device), w.to(device)
        self.mass_col, self.masses = mass_col, masses
        self.n_bkg, self.n_sig, self.accum, self.passes = n_bkg, n_sig, accum, passes
        self.device, self.shuffle = device, shuffle
        yi, mi = y[idx], X[idx, mass_col]
        self.bkg = idx[yi == 0]
        self.sig = [idx[(yi == 1) & (mi == m)] for m in masses]      # exact float match
        self.g = torch.Generator().manual_seed(seed)

    def _pick(self, ix, n):
        if self.shuffle:
            return ix[torch.randperm(len(ix), generator=self.g)[:n]]
        return ix[:n]

    def batch(self, k):
        ib = torch.cat([self._pick(self.bkg, self.n_bkg), self._pick(self.sig[k], self.n_sig)]).to(self.device)
        xb = self.X[ib].clone()
        xb[:, self.mass_col] = float(self.masses[k])                # the whole batch has mass m
        yb, wb = self.y[ib], self.w[ib].clone()
        sg = yb == 1
        wb[sg] *= wb[~sg].sum() / (wb[sg].sum() + EPS)               # sum w_sig == sum w_bkg in the batch
        return xb, yb, wb

    def epoch(self):
        """Yields lists of mass indices; one optimiser step per list."""
        n = len(self.masses)
        for _ in range(self.passes):
            order = torch.randperm(n, generator=self.g) if self.shuffle else torch.arange(n)
            for i in range(0, n, self.accum):
                yield order[i:i + self.accum].tolist()


# --------------------------------------------------------------------------
# Loss terms
# --------------------------------------------------------------------------
def bce_loss(scores, y, w=None):
    """Weighted BCE of each head vs the label, summed over the two heads."""
    s = scores.clamp(BCE_EPS, 1.0 - BCE_EPS)
    y2 = y[:, None].expand_as(s)
    bce = F.binary_cross_entropy(s, y2, reduction="none")
    if w is None:
        return bce.mean(dim=0).sum()
    return ((bce * w[:, None]).sum(dim=0) / (w.sum() + EPS)).sum()


def _centered_dist(x, w):
    a = (x[:, None] - x[None, :]).abs()
    row = (a * w[None, :]).sum(dim=1)
    col = (a * w[:, None]).sum(dim=0)
    tot = (a * w[:, None] * w[None, :]).sum()
    return a - row[:, None] - col[None, :] + tot


def distance_corr_sq(x, y, w=None):
    """Differentiable weighted squared distance correlation."""
    if w is None:
        w = torch.ones_like(x)
    w = w / (w.sum() + EPS)
    A, B = _centered_dist(x, w), _centered_dist(y, w)
    ww = w[:, None] * w[None, :]
    dcov_xy = (ww * A * B).sum()
    dcov_xx = (ww * A * A).sum()
    dcov_yy = (ww * B * B).sum()
    return dcov_xy / (torch.sqrt(dcov_xx * dcov_yy) + EPS)


def disco_loss(scores, y, w=None):
    bkg = y == 0
    if bkg.sum() <= 2:
        return scores.sum() * 0.0
    wb = None if w is None else w[bkg]
    return distance_corr_sq(scores[bkg, 0], scores[bkg, 1], wb)


def closure_from_edges(d1, d2, bw, b1, b2, k=100.0):
    a1 = torch.sigmoid(k * (d1 - b1))
    a2 = torch.sigmoid(k * (d2 - b2))
    nA = (bw * a1 * a2).sum()
    nB = (bw * a1 * (1 - a2)).sum()
    nC = (bw * (1 - a1) * a2).sum()
    nD = (bw * (1 - a1) * (1 - a2)).sum()
    r = (nA * nD - nB * nC) / (nA * nD + nB * nC + EPS)
    return torch.atanh(r.clamp(-0.99, 0.99))


class ClosureLoss:
    """ABCD non-closure on background, random seeded bin edges redrawn every call.
    q_high lowered to 0.9: with ~4000 bkg events the corner region then still holds ~40 events."""

    def __init__(self, b_low=0.1, b_high=0.9, steepness=100.0, use_abs=True, seed=42,
                 edge_mode="quantile", q_low=0.5, q_high=0.9, n_pairs=4):
        self.b_low, self.b_high, self.q_low, self.q_high = b_low, b_high, q_low, q_high
        self.k, self.use_abs, self.seed = steepness, use_abs, seed
        self.edge_mode, self.n_pairs = edge_mode, n_pairs
        self._gen = None

    def _generator(self, device):
        if self._gen is None or self._gen.device != device:
            self._gen = torch.Generator(device=device)
            self._gen.manual_seed(self.seed)
        return self._gen

    def reset(self):
        self._gen = None

    def __call__(self, scores, y, w=None):
        bkg = y == 0
        if bkg.sum() < 20:
            return scores.sum() * 0.0
        bw = bkg.float() if w is None else bkg.float() * w
        d1, d2 = scores[:, 0], scores[:, 1]
        r = torch.rand(self.n_pairs, 2, generator=self._generator(scores.device), device=scores.device)
        if self.edge_mode == "quantile":
            q = self.q_low + (self.q_high - self.q_low) * r
            b1 = torch.quantile(d1[bkg].detach(), q[:, 0])
            b2 = torch.quantile(d2[bkg].detach(), q[:, 1])
        else:
            b = self.b_low + (self.b_high - self.b_low) * r
            b1, b2 = b[:, 0], b[:, 1]
        ratios = torch.stack([closure_from_edges(d1, d2, bw, b1[i], b2[i], self.k)
                              for i in range(self.n_pairs)])
        return ratios.abs().mean() if self.use_abs else ratios.mean()


class DisCoTotalLoss:
    """Fixed-weight total loss (adaptive mode kept for experiments only)."""

    def __init__(self, lambda_bce=1.0, r_disco=0.01, r_closure=0.1, adaptive=True,
                 lambda_disco=None, lambda_closure=None, ema=0.98, lam_max=1e5,
                 b_low=0.1, b_high=0.9, seed=42, closure_kw=None):
        self.lambda_bce, self.r_disco, self.r_closure = lambda_bce, r_disco, r_closure
        self.adaptive = adaptive
        self.lambda_disco, self.lambda_closure = lambda_disco, lambda_closure
        self.ema, self.lam_max = ema, lam_max
        self.avg = None
        self.closure = ClosureLoss(b_low, b_high, seed=seed, **(closure_kw or {}))
        if not adaptive:
            assert lambda_disco is not None and lambda_closure is not None

    def to(self, device):
        return self

    def _update_avg(self, vals):
        self.avg = list(vals) if self.avg is None else \
            [self.ema * a + (1 - self.ema) * v for a, v in zip(self.avg, vals)]

    def _lambdas(self):
        if not self.adaptive:
            return self.lambda_disco, self.lambda_closure
        a_bce, a_disco, a_clos = self.avg
        return (min(self.r_disco * self.lambda_bce * a_bce / (a_disco + EPS), self.lam_max),
                min(self.r_closure * self.lambda_bce * a_bce / (a_clos + EPS), self.lam_max))

    def __call__(self, scores, y, w=None, update=True, mass=None):      # `mass` accepted: fixes the TypeError
        l_bce, l_disco, l_clos = bce_loss(scores, y, w), disco_loss(scores, y, w), self.closure(scores, y, w)
        vals = (l_bce.item(), l_disco.item(), l_clos.item())
        if self.adaptive and (update or self.avg is None):
            self._update_avg(vals)
        lam_d, lam_c = self._lambdas()
        total = self.lambda_bce * l_bce + lam_d * l_disco + lam_c * l_clos
        denom = self.lambda_bce * vals[0] + EPS
        return total, {"bce": vals[0], "disco": vals[1], "closure": vals[2],
                       "lam_disco": lam_d, "lam_closure": lam_c,
                       "ratio_disco": lam_d * vals[1] / denom, "ratio_closure": lam_c * vals[2] / denom}


class MDMMLoss:
    """min lambda_bce*BCE  s.t.  L_DisCo <= eps_disco, L_closure <= eps_closure  (package `mdmm`).
    Each batch has one mass, so the constraint functions act on the whole batch background.
    Multipliers get their own (larger) learning rate and are trained by ascent (negative lr).
    CHECK your installed mdmm: MaxConstraint must be one-sided (clamp or slack); otherwise it acts as
    an equality constraint and the multiplier oscillates."""

    def __init__(self, lambda_bce=1.0, eps_disco=0.01, eps_closure=0.1,
                 scale_disco=None, scale_closure=None, damping_disco=None, damping_closure=None,
                 b_low=0.1, b_high=0.9, seed=42, closure_kw=None):
        try:
            from mdmm import mdmm
        except ImportError as e:
            raise ImportError("method='mdmm' needs the mdmm package: pip install mdmm") from e
        self.lambda_bce = lambda_bce
        self.eps = {"disco": eps_disco, "closure": eps_closure}
        self.closure = ClosureLoss(b_low, b_high, seed=seed, **(closure_kw or {}))
        self._ctx = {}
        self.module = mdmm.MDMM([
            mdmm.MaxConstraint(lambda: disco_loss(self._ctx["scores"], self._ctx["y"], self._ctx["w"]),
                               eps_disco, scale=scale_disco or 1.0 / eps_disco, damping=damping_disco or 1.0),
            mdmm.MaxConstraint(lambda: self.closure(self._ctx["scores"], self._ctx["y"], self._ctx["w"]),
                               eps_closure, scale=scale_closure or 1.0 / eps_closure, damping=damping_closure or 1.0),
        ])

    def to(self, device):
        self.module.to(device)
        return self

    def make_optimizer(self, params, lr=1e-3, lambda_lr=0.05, optimizer=torch.optim.Adamax):
        lambdas = [c.lmbda for c in self.module]
        slacks = [c.slack for c in self.module if hasattr(c, "slack")]
        groups = [{"params": list(params), "lr": lr}, {"params": lambdas, "lr": -lambda_lr}]
        if slacks:
            groups.append({"params": slacks, "lr": lr})
        return optimizer(groups)

    def __call__(self, scores, y, w=None, update=True, mass=None):
        self._ctx = {"scores": scores, "y": y, "w": w}
        l_bce = bce_loss(scores, y, w)
        ret = self.module(self.lambda_bce * l_bce)
        return ret.value, {"bce": l_bce.item(),
                           "disco": ret.fn_values[0].item(), "closure": ret.fn_values[1].item(),
                           "lam_disco": self.module[0].lmbda.item(), "lam_closure": self.module[1].lmbda.item()}

    def monitor_value(self, val, tol=1.5):
        viol = (max(0.0, val["disco"] - tol * self.eps["disco"]) / self.eps["disco"]
                + max(0.0, val["closure"] - tol * self.eps["closure"]) / self.eps["closure"])
        return val["bce"] if viol == 0.0 else 1e3 + viol


# --------------------------------------------------------------------------
# Split, inference, constraint evaluation
# --------------------------------------------------------------------------
def split_indices(y, seed=42, fracs=(0.6, 0.2, 0.2)):
    """Stratified (by class) seeded train/val/test split."""
    assert abs(sum(fracs) - 1.0) < 1e-6
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    for cls in (0, 1):
        idx = rng.permutation(np.where(y == cls)[0])
        n_tr, n_va = int(fracs[0] * len(idx)), int(fracs[1] * len(idx))
        parts["train"].append(idx[:n_tr])
        parts["val"].append(idx[n_tr:n_tr + n_va])
        parts["test"].append(idx[n_tr + n_va:])
    return {k: torch.from_numpy(rng.permutation(np.concatenate(v))) for k, v in parts.items()}


@torch.no_grad()
def predict(model, X, batch_size=16384):
    device = next(model.parameters()).device
    model.eval()
    X = torch.as_tensor(X, dtype=torch.float32)
    return torch.cat([model(X[i:i + batch_size].to(device)).cpu() for i in range(0, len(X), batch_size)]).numpy()


@torch.no_grad()
def evaluate_constraints(model, X, y, w, mass_col, masses, max_bkg=12000, max_disco=4000,
                         grid=(0.5, 0.7, 0.9, 0.95), k=100.0):
    """Constraint values on background only, one pass per mass hypothesis (as in inference)."""
    bkg = (y == 0).nonzero().squeeze(1)[:max_bkg]
    Xb, wb = X[bkg].clone(), w[bkg]
    dis, clo = [], []
    for m in masses:
        Xb[:, mass_col] = float(m)
        s = torch.as_tensor(predict(model, Xb))
        s1, s2 = s[:, 0], s[:, 1]
        dis.append(distance_corr_sq(s1[:max_disco], s2[:max_disco], wb[:max_disco]).item())
        c = []
        for q1 in grid:
            for q2 in grid:
                b1, b2 = torch.quantile(s1, q1), torch.quantile(s2, q2)
                c.append(abs(closure_from_edges(s1, s2, wb, b1, b2, k).item()))
        clo.append(float(np.mean(c)))
    return {"disco": float(np.mean(dis)), "closure": float(np.mean(clo)),
            "disco_max": float(np.max(dis)), "closure_max": float(np.max(clo))}


# --------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------
def train_epoch(model, batcher, loss_fn, opt):
    model.train()
    sums, n = {}, 0
    for chunk in batcher.epoch():
        opt.zero_grad(set_to_none=True)
        for k in chunk:                                   # distinct masses, gradients accumulated
            xb, yb, wb = batcher.batch(k)
            loss, parts = loss_fn(model(xb), yb, wb, update=True)
            (loss / len(chunk)).backward()
            for key, v in {"total": loss.item(), **parts}.items():
                sums[key] = sums.get(key, 0.0) + v
            n += 1
        opt.step()
    return {k: v / max(n, 1) for k, v in sums.items()}


@torch.no_grad()
def val_epoch(model, batcher, loss_fn):
    model.eval()
    sums, n = {}, 0
    for k in range(len(batcher.masses)):
        xb, yb, wb = batcher.batch(k)
        loss, parts = loss_fn(model(xb), yb, wb, update=False)
        for key, v in {"total": loss.item(), **parts}.items():
            sums[key] = sums.get(key, 0.0) + v
        n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


def train(X, y, w, mass_col, masses, seed=42, max_epochs=800, patience=50, min_epochs=30, min_delta=1e-4,
          n_bkg=4096, n_sig=4096, accum=4, passes=3, val_bkg=4096, lr=1e-3, lambda_lr=0.05,
          fracs=(0.6, 0.2, 0.2), lambda_bce=1.0, lambda_disco=10.0, lambda_closure=1.0,
          adaptive=False, r_disco=0.1, r_closure=0.01,
          method="mdmm", eps_disco=0.01, eps_closure=0.05,
          scale_disco=None, scale_closure=None, damping_disco=5.0, damping_closure=5.0,
          closure_kw=None, b_low=0.1, b_high=0.9, dropout=0.2, monitor="auto",
          ckpt_path="double_disco_best.pt", m_mean=36.0, m_std=15.0):
    # every argument of train() (except the big tensors) goes into the run-info file
    hparams = {k: (v.tolist() if hasattr(v, "tolist") else v)
               for k, v in locals().items() if k not in ("X", "y", "w")}
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    w = preprocess_weights(y, w)
    idx = split_indices(y.numpy(), seed, fracs)
    for k, v in idx.items():
        print(f"{k:5s}: {len(v):8d} events (sig {int((y[v] == 1).sum())}, bkg {int((y[v] == 0).sum())})")

    model = DoubleDisCo(X.shape[1], mass_col, dropout=dropout, m_mean=m_mean, m_std=m_std)
    model.set_norm(X[idx["train"]])
    model = model.to(device)

    train_b = MassBatcher(X, y, w, idx["train"], mass_col, masses, n_bkg, n_sig, accum, passes, seed, device, True)
    val_b = MassBatcher(X, y, w, idx["val"], mass_col, masses, val_bkg, 10**9, accum, 1, seed + 1, device, False)
    print("train bkg per batch:", min(n_bkg, len(train_b.bkg)), "| train sig per mass:",
          [len(s) for s in train_b.sig])

    if method == "mdmm":
        loss_fn = MDMMLoss(lambda_bce, eps_disco, eps_closure, scale_disco, scale_closure,
                           damping_disco, damping_closure, b_low=b_low, b_high=b_high,
                           seed=seed, closure_kw=closure_kw).to(device)
        opt = loss_fn.make_optimizer(model.parameters(), lr=lr, lambda_lr=lambda_lr)
    elif method == "fixed":
        loss_fn = DisCoTotalLoss(lambda_bce, r_disco, r_closure, adaptive, lambda_disco, lambda_closure,
                                 b_low=b_low, b_high=b_high, seed=seed, closure_kw=closure_kw)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError("method must be 'mdmm' or 'fixed'")

    def monitor_value(va):
        if monitor == "auto":
            return loss_fn.monitor_value(va) if method == "mdmm" else va["total"]
        return va[monitor]

    history = {"train": [], "val": []}
    best_val, best_epoch, best_state, bad = float("inf"), 0, None, 0
    Xv, yv, wv = X[idx["val"]], y[idx["val"]], w[idx["val"]]

    for ep in range(1, max_epochs + 1):
        tr = train_epoch(model, train_b, loss_fn, opt)
        va = val_epoch(model, val_b, loss_fn)
        va.update(evaluate_constraints(model, Xv, yv, wv, mass_col, masses))   # deterministic constraint values
        history["train"].append(tr)
        history["val"].append(va)
        print(f"epoch {ep:3d} | train {tr['total']:.4f} (bce {tr['bce']:.4f} disco {tr['disco']:.5f} "
              f"clos {tr['closure']:.4f}) | val {va['total']:.4f} (bce {va['bce']:.4f} "
              f"disco {va['disco']:.5f} clos {va['closure']:.4f}) | "
              f"lam_disco {tr['lam_disco']:.3g} lam_clos {tr['lam_closure']:.3g}"
              + (f" | contribution/BCE: disco {tr['ratio_disco']:.4f} clos {tr['ratio_closure']:.4f}"
                 if "ratio_disco" in tr else ""), flush=True)

        mval = monitor_value(va)
        if best_state is None or mval < best_val - min_delta:
            best_val, best_epoch, bad = mval, ep, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"state_dict": best_state, "n_features": X.shape[1], "epoch": ep,
                        "mass_col": mass_col, "m_mean": m_mean, "m_std": m_std}, ckpt_path)
        else:
            bad += 1
            if bad >= patience and ep >= min_epochs:
                print(f"Early stopping at epoch {ep} (best epoch {best_epoch}, monitor {best_val:.4f})")
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    return model, history, {"X": X, "y": y, "w": w, "idx": idx, "hparams": hparams, "device": str(device)}


# --------------------------------------------------------------------------
# Per-mass evaluation helpers (inference = one pass per mass, bkg mass fixed to that mass)
# --------------------------------------------------------------------------
def eval_by_mass(model, X, y, w, idx, masses, mass_col):
    Xs, ys_, ws_ = X[idx], y[idx], w[idx]
    out = {}
    for m in masses:
        sel = (ys_ == 0) | ((ys_ == 1) & (Xs[:, mass_col] == m))
        xm = Xs[sel].clone()
        xm[:, mass_col] = float(m)
        out[float(m)] = (predict(model, xm), ys_[sel].numpy(), ws_[sel].numpy())
    return out


def combine(by_mass):
    """Stack all masses; every bkg event appears once per mass, so its weight is divided by n_masses."""
    n = len(by_mass)
    S, Y, W = [], [], []
    for s, yy, ww in by_mass.values():
        ww = ww.copy()
        ww[yy == 0] /= n
        S.append(s); Y.append(yy); W.append(ww)
    return np.concatenate(S), np.concatenate(Y), np.concatenate(W)


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def weighted_roc(y, score, w):
    order = np.argsort(-score, kind="stable")
    y, w = y[order], w[order]
    tpr = np.concatenate([[0.0], np.cumsum(w * (y == 1)) / (w * (y == 1)).sum()])
    fpr = np.concatenate([[0.0], np.cumsum(w * (y == 0)) / (w * (y == 0)).sum()])
    return fpr, tpr, float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))


def plot_losses(history, path):
    ep = np.arange(1, len(history["train"]) + 1)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, key, title in zip(axs.ravel(), ["total", "bce", "disco", "closure"],
                              ["Total loss", "BCE", "DisCo (dCorr$^2$)", "Closure"]):
        ax.plot(ep, [h[key] for h in history["train"]], label="train")
        ax.plot(ep, [h[key] for h in history["val"]], label="validation")
        ax.axvline(history["best_epoch"], color="gray", ls="--", lw=1, label="best epoch")
        ax.set_title(title); ax.grid(alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("epoch")
    axs[0, 0].legend(); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_multipliers(history, path, eps=None):
    ep = np.arange(1, len(history["train"]) + 1)
    fig, axs = plt.subplots(1, 3, figsize=(15, 4))
    axs[0].plot(ep, [h["lam_disco"] for h in history["train"]], label="lambda_DisCo")
    axs[0].plot(ep, [h["lam_closure"] for h in history["train"]], label="lambda_closure")
    axs[0].set_title("Lagrange multipliers"); axs[0].legend()
    for ax, key, title in ((axs[1], "disco", "DisCo constraint"), (axs[2], "closure", "Closure constraint")):
        ax.plot(ep, [h[key] for h in history["train"]], label="train")
        ax.plot(ep, [h[key] for h in history["val"]], label="validation")
        if eps is not None:
            ax.axhline(eps[key], color="k", ls="--", lw=1, label="epsilon")
        ax.axvline(history["best_epoch"], color="gray", ls=":", lw=1)
        ax.set_yscale("log"); ax.set_title(title); ax.legend()
    for ax in axs:
        ax.set_xlabel("epoch"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_roc(preds, y, w, path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    colors = {0: "tab:blue", 1: "tab:red"}
    for split, ls in (("test", "-"), ("train", "--")):
        for j, name in enumerate(["DNN1", "DNN2"]):
            fpr, tpr, auc = weighted_roc(y[split], preds[split][:, j], w[split])
            ax.plot(fpr, tpr, ls=ls, color=colors[j], label=f"{name} {split} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Background efficiency (FPR)"); ax.set_ylabel("Signal efficiency (TPR)")
    ax.set_title("ROC (weighted, all masses)"); ax.legend(loc="lower right"); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_dnn_plane(scores, y, w, path, bins=50, title_extra=""):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
    for ax, cls, title in zip(axs, (0, 1), ("Background", "Signal")):
        m = y == cls
        h, xe, ye = np.histogram2d(scores[m, 0], scores[m, 1], bins=bins, range=[[0, 1], [0, 1]], weights=w[m])
        pc = ax.pcolormesh(xe, ye, np.ma.masked_less_equal(h, 0).T, norm=LogNorm(), cmap="viridis")
        fig.colorbar(pc, ax=ax, label="weighted events")
        ax.set_title(f"{title} (test set){title_extra}"); ax.set_xlabel("DNN1 score")
    axs[0].set_ylabel("DNN2 score"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_closure_scan(scores, y, w, grid, path, cls=0, title_extra=""):
    m = y == cls
    x1, x2, ww = scores[m, 0], scores[m, 1], w[m]
    w2 = ww ** 2
    n = len(grid)
    ratio, signif = np.full((n, n), np.nan), np.full((n, n), np.nan)
    for i, cx in enumerate(grid):
        for j, cy in enumerate(grid):
            lo1, lo2 = x1 < cx, x2 < cy
            regs = {"A": lo1 & lo2, "B": ~lo1 & lo2, "C": lo1 & ~lo2, "D": ~lo1 & ~lo2}
            N = {k: ww[s].sum() for k, s in regs.items()}
            E = {k: np.sqrt(w2[s].sum()) for k, s in regs.items()}
            if min(N.values()) <= 0:
                continue
            Dp = N["B"] * N["C"] / N["A"]
            eDp = Dp * np.sqrt((E["B"] / N["B"]) ** 2 + (E["C"] / N["C"]) ** 2 + (E["A"] / N["A"]) ** 2)
            ratio[i, j] = N["D"] / Dp
            signif[i, j] = (N["D"] - Dp) / np.hypot(E["D"], eDp)
    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.4), sharex=True, sharey=True)
    pc0 = axs[0].pcolormesh(grid, grid, np.ma.masked_invalid(ratio).T, shading="nearest", cmap="RdBu_r",
                            norm=TwoSlopeNorm(vcenter=1.0, vmin=0.7, vmax=1.3))
    fig.colorbar(pc0, ax=axs[0], label="D_obs / D_pred"); axs[0].set_title("ABCD closure vs cuts" + title_extra)
    pc1 = axs[1].pcolormesh(grid, grid, np.ma.masked_invalid(signif).T, shading="nearest", cmap="RdBu_r",
                            norm=TwoSlopeNorm(vcenter=0.0, vmin=-3, vmax=3))
    fig.colorbar(pc1, ax=axs[1], label="(D_obs - D_pred) / sigma"); axs[1].set_title("Non-closure significance")
    for ax in axs:
        ax.set_xlabel("DNN1 cut")
    axs[0].set_ylabel("DNN2 cut"); fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def weighted_corr(a, b, w):
    w = w / w.sum()
    ma, mb = (w * a).sum(), (w * b).sum()
    return (w * (a - ma) * (b - mb)).sum() / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())


# --------------------------------------------------------------------------
# Run-info dump
# --------------------------------------------------------------------------
def _git_state():
    try:
        d = os.path.dirname(os.path.abspath(__file__))
        c = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=d,
                                    stderr=subprocess.DEVNULL).decode().strip()
        dirty = subprocess.check_output(["git", "status", "--porcelain"], cwd=d,
                                        stderr=subprocess.DEVNULL).decode().strip()
        return c + (" (+ uncommitted changes)" if dirty else "")
    except Exception:
        return "n/a (not a git repo)"


def dump_run_info(path, args, features, masses, model, history, data, input_files,
                  per_mass_rows=None, train_seconds=None):
    """Write everything needed to reproduce / identify this sample's training to a text file:
    command line, environment, inputs, features + normalisation, split and weight sums,
    all train() hyperparameters, loss/closure settings, architecture, training outcome, per-mass results."""
    hp = data["hparams"]
    L = []

    def sec(title):
        L.extend(["", "=" * 78, title, "=" * 78])

    def kv(k, v):
        L.append(f"{k:28s}: {v}")

    sec("RUN")
    kv("date (local)", datetime.datetime.now().isoformat(timespec="seconds"))
    kv("command", " ".join(sys.argv))
    kv("script", os.path.abspath(__file__))
    kv("git commit", _git_state())
    kv("output dir", os.path.dirname(os.path.abspath(path)))
    for k, v in sorted(vars(args).items()):
        kv(f"arg --{k}", v)
    if train_seconds is not None:
        kv("training time", f"{train_seconds / 60:.1f} min")

    sec("ENVIRONMENT")
    kv("python", sys.version.split()[0])
    kv("platform", platform.platform())
    kv("torch", torch.__version__)
    kv("numpy", np.__version__)
    try:
        from importlib.metadata import version
        kv("mdmm", version("mdmm"))
    except Exception:
        kv("mdmm", "n/a")
    kv("device", data.get("device"))
    if torch.cuda.is_available():
        kv("gpu", torch.cuda.get_device_name(0))
    kv("deterministic algorithms", torch.are_deterministic_algorithms_enabled())

    sec("INPUT")
    for k, v in input_files.items():
        kv(k, v)
    kv("n events total", len(data["y"]))
    kv("mass_point column", f"{model.mass_col} ({features[model.mass_col]})")
    kv("signal masses", [float(m) for m in masses])
    kv("mass normalisation", f"(m - {model.m_mean:.6g}) / {model.m_std:.6g}")

    sec("SPLIT (processed weights: neg-weight fix + global sig/bkg equalisation)")
    L.append(f"{'split':6s} {'n_sig':>9s} {'n_bkg':>9s} {'sum_w_sig':>13s} {'sum_w_bkg':>13s}")
    for split, idx in data["idx"].items():
        yy, ww = data["y"][idx], data["w"][idx]
        L.append(f"{split:6s} {int((yy == 1).sum()):9d} {int((yy == 0).sum()):9d} "
                 f"{ww[yy == 1].sum().item():13.6g} {ww[yy == 0].sum().item():13.6g}")
    kv("split fractions (tr/val/test)", hp.get("fracs"))
    kv("split seed", hp.get("seed"))

    sec("FEATURES (standardisation fixed from the train split)")
    other = model.other_idx.cpu().tolist()
    mean, std = model.x_mean.cpu().numpy(), model.x_std.cpu().numpy()
    pos = {i: j for j, i in enumerate(other)}
    L.append(f"{'idx':>3s}  {'name':32s} {'mean':>12s} {'std':>12s}")
    for i, f in enumerate(features):
        if i == model.mass_col:
            L.append(f"{i:3d}  {f:32s} {'(mass input: see mass normalisation)':>25s}")
        else:
            L.append(f"{i:3d}  {f:32s} {mean[pos[i]]:12.5g} {std[pos[i]]:12.5g}")

    sec("HYPERPARAMETERS (all arguments of train())")
    for k in sorted(hp):
        kv(k, hp[k])

    sec("LOSS / CLOSURE SETTINGS")
    cl = {k: p.default for k, p in inspect.signature(ClosureLoss.__init__).parameters.items() if k != "self"}
    cl.update(hp.get("closure_kw") or {})
    cl["seed"] = hp.get("seed")
    for k in ("b_low", "b_high"):
        cl[k] = hp.get(k, cl.get(k))
    for k, v in sorted(cl.items()):
        kv(f"closure.{k}", v)
    kv("bce clamp (BCE_EPS)", BCE_EPS)
    if hp.get("method") == "mdmm":
        kv("constraint disco", f"dCorr^2 <= {hp['eps_disco']} (damping {hp['damping_disco']}, "
                               f"scale {hp['scale_disco'] or 1.0 / hp['eps_disco']})")
        kv("constraint closure", f"|atanh ratio| <= {hp['eps_closure']} (damping {hp['damping_closure']}, "
                                 f"scale {hp['scale_closure'] or 1.0 / hp['eps_closure']})")
        kv("optimizer", f"Adamax, lr={hp['lr']}, lambda_lr={hp['lambda_lr']} (ascent)")
    else:
        kv("weights", f"bce {hp['lambda_bce']}, disco {hp['lambda_disco']}, closure {hp['lambda_closure']} "
                      f"(adaptive={hp['adaptive']})")
        kv("optimizer", f"Adam, lr={hp['lr']}")

    sec("BATCHING")
    kv("one mass per batch", True)
    kv("bkg / sig per batch", f"{hp['n_bkg']} / max {hp['n_sig']}")
    kv("masses accumulated per step", hp["accum"])
    kv("passes over masses per epoch", hp["passes"])
    kv("steps per epoch", hp["passes"] * int(np.ceil(len(masses) / hp["accum"])))
    kv("val bkg events per mass", hp["val_bkg"])

    sec("MODEL")
    L.append(str(model))
    kv("n parameters", sum(p.numel() for p in model.parameters()))
    kv("dropout", hp["dropout"])

    sec("TRAINING OUTCOME")
    be = history["best_epoch"]
    kv("epochs run", len(history["train"]))
    kv("best epoch", be)
    kv("early stopping", f"patience {hp['patience']}, min_epochs {hp['min_epochs']}, min_delta {hp['min_delta']}, "
                         f"monitor {hp['monitor']}")
    for name, h in (("train", history["train"][be - 1]), ("val", history["val"][be - 1])):
        kv(f"{name} @best epoch", ", ".join(f"{k} {v:.5g}" for k, v in h.items()))

    if per_mass_rows:
        sec("PER-MASS TEST SUMMARY (bkg mass_point fixed to m)")
        cols = list(per_mass_rows[0].keys())
        L.append(" ".join(f"{c:>12s}" for c in cols))
        for r in per_mass_rows:
            L.append(" ".join(f"{r[c]:12.5g}" for c in cols))

    with open(path, "w") as f:
        f.write("\n".join(L).lstrip("\n") + "\n")
    print(f"Run info written to {path}")


# --------------------------------------------------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--method", type=str, default="mdmm", choices=["mdmm", "fixed"])
    parser.add_argument("--max_epochs", type=int, default=800)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--n_bkg", type=int, default=4096, help="bkg events per batch (all of one mass)")
    parser.add_argument("--n_sig", type=int, default=4096, help="max signal events per batch (one mass)")
    parser.add_argument("--accum", type=int, default=4, help="masses accumulated per optimiser step")
    parser.add_argument("--passes", type=int, default=3, help="passes over all masses per epoch")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--lambda_lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eps_disco", type=float, default=0.01)
    parser.add_argument("--eps_closure", type=float, default=0.05)
    parser.add_argument("--model_ext", type=str, default="v0")
    args = parser.parse_args()

    model_dir = os.path.join(output_dir, f"double_disco_{args.method}_{args.model_ext}")
    os.makedirs(model_dir, exist_ok=True)

    BKG_FILE = "Torch_Input/bkg_Resolved_parametric.pt"
    SIG_FILE = "Torch_Input/sig_Resolved_parametric.pt"
    bkg = torch.load(BKG_FILE)
    sig = torch.load(SIG_FILE)
    assert bkg["features"] == sig["features"], "signal/background feature order differs"
    features = bkg["features"]
    X = torch.cat([bkg["X"], sig["X"]]).float()
    y = torch.cat([torch.zeros(len(bkg["X"])), torch.ones(len(sig["X"]))])
    w = torch.cat([bkg["w"], sig["w"]]).float()
    print(f"X {tuple(X.shape)} | bkg {len(bkg['X'])} | sig {len(sig['X'])} | {len(features)} features")

    mass_col = features.index("mass_point")
    masses = torch.unique(sig["X"][:, mass_col])
    m_mean, m_std = float(masses.mean()), float(masses.std())
    print("signal masses:", masses.tolist())

    t0 = time.time()
    model, history, data = train(
        X, y, w, mass_col, masses, seed=args.seed, max_epochs=args.max_epochs, patience=args.patience,
        n_bkg=args.n_bkg, n_sig=args.n_sig, accum=args.accum, passes=args.passes,
        lr=args.lr, lambda_lr=args.lambda_lr, method=args.method, m_mean=m_mean, m_std=m_std,
        eps_disco=args.eps_disco, eps_closure=args.eps_closure,
        ckpt_path=os.path.join(model_dir, f"double_disco_best_{args.method}.pt"))

    train_seconds = time.time() - t0
    torch.save({"state_dict": model.state_dict(), "features": features, "n_features": X.shape[1],
                "best_epoch": history["best_epoch"], "mass_col": mass_col, "m_mean": m_mean,
                "m_std": m_std, "masses": masses},
               os.path.join(model_dir, "double_disco.pt"))

    # ---- inference: one pass per mass, bkg mass_point fixed to that mass
    by_mass, preds, ys, ws = {}, {}, {}, {}
    for split, idx in data["idx"].items():
        by_mass[split] = eval_by_mass(model, data["X"], data["y"], data["w"], idx, masses, mass_col)
        preds[split], ys[split], ws[split] = combine(by_mass[split])

    tag = args.method
    plot_losses(history, os.path.join(model_dir, f"loss_curves_{tag}.png"))
    plot_multipliers(history, os.path.join(model_dir, f"multipliers_{tag}.png"),
                     eps={"disco": args.eps_disco, "closure": args.eps_closure})
    plot_roc(preds, ys, ws, os.path.join(model_dir, f"roc_{tag}.png"))
    plot_dnn_plane(preds["test"], ys["test"], ws["test"], os.path.join(model_dir, f"dnn1_dnn2_plane_{tag}.png"),
                   title_extra=" - all masses")

    scan_dir = os.path.join(model_dir, "closure_scan")
    os.makedirs(scan_dir, exist_ok=True)
    grid = np.linspace(0.1, 0.9, 10)
    rows = []
    print("\nper-mass test summary (bkg mass_point fixed to m):")
    print(f"{'m':>8s} {'AUC1':>7s} {'AUC2':>7s} {'corr(bkg)':>10s} {'dCorr2(bkg)':>12s}")
    for m, (s, yy, ww) in by_mass["test"].items():
        b = yy == 0
        a1 = weighted_roc(yy, s[:, 0], ww)[2]
        a2 = weighted_roc(yy, s[:, 1], ww)[2]
        c = weighted_corr(s[b, 0], s[b, 1], ww[b])
        n = min(4000, int(b.sum()))
        d = distance_corr_sq(torch.tensor(s[b, 0][:n]), torch.tensor(s[b, 1][:n]), torch.tensor(ww[b][:n])).item()
        print(f"{m:8g} {a1:7.4f} {a2:7.4f} {c:10.4f} {d:12.5f}")
        rows.append({"mass": m, "AUC_DNN1": a1, "AUC_DNN2": a2, "corr_bkg": float(c), "dCorr2_bkg": d})
        plot_closure_scan(s, yy, ww, grid, os.path.join(scan_dir, f"closure_scan_m{m:g}_{tag}.png"),
                          title_extra=f" (m={m:g})")
    dump_run_info(os.path.join(model_dir, "run_info.txt"), args, features, masses, model, history, data,
                  input_files={"bkg file": BKG_FILE, "sig file": SIG_FILE},
                  per_mass_rows=rows, train_seconds=train_seconds)
    print(f"\nSaved plots, run_info.txt and double_disco.pt in {model_dir}")