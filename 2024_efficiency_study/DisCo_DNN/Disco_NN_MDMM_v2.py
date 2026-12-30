"""
Double-DisCo network in PyTorch (no mass-regression branch), fully seeded.

    input (74) -> BatchNorm (normData)
               -> Linear(200)+ReLU (pre_disc_0) -> BatchNorm (pre_disc_1)
               -> head 1: Linear(200)+ReLU (disc_1) -> Dropout (dropout_3) -> Linear(1)+Sigmoid (disc_2)
               -> head 2: Linear(200)+ReLU (disc_3) -> Dropout (dropout_4) -> Linear(1)+Sigmoid (disc_4)
    output: scores (batch, 2) = [s1, s2]

All three terms are weighted by the per-event weight (evt_wgt) after the
negative-weight treatment and signal/background equalisation (see preprocess_weights).

Loss = lambda_bce * L_BCE + lambda_disco * L_DisCo + lambda_closure * L_closure

L_BCE is summed over the two heads (so it lies in (0, 2*lambda_bce) for a bounded BCE).
Two ways to combine the losses (train(method=...)):
  "mdmm"  (default) Modified Differential Method of Multipliers via the `mdmm` package
          (pip install mdmm): minimise BCE subject to L_DisCo <= eps_disco and
          L_closure <= eps_closure. The multipliers are learned, so no hand-tuned lambda
          for the constraint terms is needed (see MDMMLoss).
  "fixed" Weighted sum with the paper's Table 1 values.

Fixed-method hyperparameters from Table 1 of the paper:
    lambda_bce = 1, lambda_disco = 10, lambda_closure = 1
which at convergence give contributions lambda*L of roughly  BCE ~ 1, DisCo ~ 0.1, closure ~ 0.01.
The optimal values depend on batch size and learning rate, so check the printed
contribution/BCE columns and tune. (adaptive=True, which forces the ratios at every step,
is still available but does NOT work well: it removes the penalty when the scores correlate.)
with RANDOM ABCD bin edges (B1, B2) redrawn every batch from a dedicated,
seeded generator, so the whole run is reproducible.

Label convention: y = 1 signal, y = 0 background.
"""
import copy
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import argparse
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.colors import LogNorm
import datetime
import inspect
import platform
import subprocess
import sys

N_FEATURES = 20
N_HIDDEN = 200
EPS = 1e-8

output_dir = os.environ.get(
    "DNN_OUTPUT_DIR",
    os.path.join(os.getcwd(), "Model_output")
)

# output_dir = "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/DisCo_DNN/Model_output/"
os.makedirs(output_dir, exist_ok=True)

# --------------------------------------------------------------------------
# Event weights: negative-weight treatment + signal/background equalisation
# --------------------------------------------------------------------------
def preprocess_weights(y, w):
    """Same logic as the original pandas code, vectorised.

    1. Negative weights: take |w| and rescale so the class total is unchanged
       (sum_orig / sum_abs), separately for signal and background.
    2. Equalise: scale the signal weights so  sum(w_sig) == sum(w_bkg).

    y : (N,) labels (1 = signal, 0 = bkg),  w : (N,) raw evt_wgt.  Returns new w (N,).
    """
    y = torch.as_tensor(y).double()
    w = torch.as_tensor(w).double().clone()
    sig, bkg = y == 1, y == 0

    for m in (sig, bkg):
        orig_sum = w[m].sum()
        w[m] = w[m].abs()
        w[m] = w[m] * (orig_sum / w[m].sum())

    w[sig] = w[sig] * (w[bkg].sum() / w[sig].sum())     # sum_sig == sum_bkg
    print(f"sum w (sig) = {w[sig].sum().item():.6g} | sum w (bkg) = {w[bkg].sum().item():.6g}")
    return w.float()


# --------------------------------------------------------------------------
# Reproducibility
# --------------------------------------------------------------------------
def set_seed(seed: int = 42, deterministic: bool = True):
    """Fix every RNG (Python, NumPy, torch CPU/CUDA) and request deterministic kernels."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"   # needed for deterministic cuBLAS
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.use_deterministic_algorithms(True)


def seed_worker(worker_id):
    """Seed DataLoader workers (only matters if num_workers > 0)."""
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# --------------------------------------------------------------------------
# Model
# --------------------------------------------------------------------------
class DoubleDisCo(nn.Module):
    def __init__(self, n_features=N_FEATURES, n_hidden=N_HIDDEN, dropout=0.2):
        super().__init__()
        self.normData = nn.BatchNorm1d(n_features)
        self.pre_disc_0 = nn.Linear(n_features, n_hidden)
        self.pre_disc_1 = nn.BatchNorm1d(n_hidden)

        # network 1
        self.disc_1 = nn.Linear(n_hidden, n_hidden)
        self.dropout_3 = nn.Dropout(dropout)
        self.disc_2 = nn.Linear(n_hidden, 1)
        # network 2 (identical structure, independent weights)
        self.disc_3 = nn.Linear(n_hidden, n_hidden)
        self.dropout_4 = nn.Dropout(dropout)
        self.disc_4 = nn.Linear(n_hidden, 1)

    def forward(self, x):
        x = self.normData(x)
        x = F.relu(self.pre_disc_0(x))
        x = self.pre_disc_1(x)

        h1 = self.dropout_3(F.relu(self.disc_1(x)))
        s1 = torch.sigmoid(self.disc_2(h1))
        h2 = self.dropout_4(F.relu(self.disc_3(x)))
        s2 = torch.sigmoid(self.disc_4(h2))
        return torch.cat([s1, s2], dim=1)       # (batch, 2)


# --------------------------------------------------------------------------
# Loss terms
# --------------------------------------------------------------------------
def bce_loss(scores, y, w=None):
    """Primary loss: weighted BCE of each head's score vs the true label.
    scores (B,2), y (B,), w (B,) event weights.
    Summed over the two heads: a network outputting 0.5 everywhere gives 2*ln2 = 1.386."""
    s = scores.clamp(EPS, 1.0 - EPS)
    y2 = y[:, None].expand_as(s)
    bce = F.binary_cross_entropy(s, y2, reduction="none")       # (B, 2)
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
    """Differentiable (squared) weighted distance correlation (DisCo)."""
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
    """Decorrelate s1 and s2 on background events only (weighted)."""
    bkg = y == 0
    if bkg.sum() <= 2:
        return scores.sum() * 0.0
    wb = None if w is None else w[bkg]
    return distance_corr_sq(scores[bkg, 0], scores[bkg, 1], wb)


def closure_from_edges(d1, d2, bw, b1, b2, k=100.0):
    """Soft ABCD non-closure ratio (signed) for one pair of bin edges (b1, b2).

        N_A = sum bw s(k(D1-B1)) s(k(D2-B2))    N_B = sum bw s(k(D1-B1)) s(k(B2-D2))
        N_C = sum bw s(k(B1-D1)) s(k(D2-B2))    N_D = sum bw s(k(B1-D1)) s(k(B2-D2))
        ratio = (N_A N_D - N_B N_C) / (N_A N_D + N_B N_C)
    """
    a1 = torch.sigmoid(k * (d1 - b1))
    a2 = torch.sigmoid(k * (d2 - b2))
    nA = (bw * a1 * a2).sum()
    nB = (bw * a1 * (1 - a2)).sum()
    nC = (bw * (1 - a1) * a2).sum()
    nD = (bw * (1 - a1) * (1 - a2)).sum()
    r = (nA * nD - nB * nC) / (nA * nD + nB * nC + EPS)
    return torch.atanh(r.clamp(-0.99, 0.99)) 
    # return (nA * nD - nB * nC) / (nA * nD + nB * nC + EPS)


class ClosureLoss:
    """ABCD non-closure on background with RANDOM bin edges redrawn every call (batch).

    The edges come from a dedicated seeded torch.Generator (reproducible), and the loss is
    the mean of |ratio| over `n_pairs` random edge pairs per call (less noise than one pair).

    edge_mode="quantile" (default): B1, B2 are quantiles q ~ U(q_low, q_high) of the background
        scores in the batch. Every region is then guaranteed to hold a sizeable number of events
        (>= q_low^2 ... ~4 % of the background for q in [0.2, 0.8]) wherever the score
        distribution sits. This matters a lot: with uniform edges on [0.1, 0.9] and scores
        squeezed into 0.3-0.7, one region often has only a handful of events, the ratio is
        pure statistical noise (0 to 1 from batch to batch), and it cannot be minimised.
    edge_mode="uniform": B1, B2 ~ U(b_low, b_high) in score space (literal random edges).

    use_abs=True takes |ratio| so that minimising goes to 0 (the signed ratio would go to -1).
    """

    def __init__(self, b_low=0.1, b_high=0.9, steepness=100.0, use_abs=True, seed=42,
                 edge_mode="quantile", q_low=0.5, q_high=0.97, n_pairs=4):
        self.b_low, self.b_high = b_low, b_high
        self.q_low, self.q_high = q_low, q_high
        self.k, self.use_abs, self.seed = steepness, use_abs, seed
        self.edge_mode, self.n_pairs = edge_mode, n_pairs
        self._gen = None

    def _generator(self, device):
        if self._gen is None or self._gen.device != device:
            self._gen = torch.Generator(device=device)
            self._gen.manual_seed(self.seed)
        return self._gen

    def reset(self):
        """Restart the bin-edge sequence (e.g. before re-running for exact repeatability)."""
        self._gen = None

    def __call__(self, scores, y, w=None):
        bkg = y == 0
        if bkg.sum() < 20:
            return scores.sum() * 0.0
        bw = bkg.float() if w is None else bkg.float() * w     # weighted background counts
        d1, d2 = scores[:, 0], scores[:, 1]
        r = torch.rand(self.n_pairs, 2, generator=self._generator(scores.device),
                       device=scores.device)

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
    """Total loss with the DisCo and closure strengths set by target contribution ratios.

    adaptive=True (experimental, not recommended): lambda_disco and lambda_closure are chosen so that
        lambda_disco*L_DisCo     = r_disco   * lambda_bce * L_BCE
        lambda_closure*L_closure = r_closure * lambda_bce * L_BCE     (r_closure = 1/10)
    using exponential moving averages (EMA) of the three losses, which are only updated
    during training. The lambdas are treated as constants (no gradient through them), and
    validation uses the lambdas frozen from training.

    adaptive=False (default in train): use the fixed lambda_disco / lambda_closure you pass in.
    """

    def __init__(self, lambda_bce=1.0, r_disco=0.01, r_closure=0.1, adaptive=True,
                 lambda_disco=None, lambda_closure=None, ema=0.98, lam_max=1e5,
                 b_low=0.1, b_high=0.9, seed=42, closure_kw=None):
        self.lambda_bce, self.r_disco, self.r_closure = lambda_bce, r_disco, r_closure
        self.adaptive = adaptive
        self.lambda_disco, self.lambda_closure = lambda_disco, lambda_closure
        self.ema, self.lam_max = ema, lam_max
        self.avg = None                                  # EMA of (bce, disco, closure)
        self.closure = ClosureLoss(b_low, b_high, seed=seed, **(closure_kw or {}))
        if not adaptive:
            assert lambda_disco is not None and lambda_closure is not None, \
                "adaptive=False needs lambda_disco and lambda_closure"

    def _update_avg(self, vals):
        if self.avg is None:
            self.avg = list(vals)
        else:
            self.avg = [self.ema * a + (1 - self.ema) * v for a, v in zip(self.avg, vals)]

    def _lambdas(self):
        if not self.adaptive:
            return self.lambda_disco, self.lambda_closure
        a_bce, a_disco, a_clos = self.avg
        lam_d = min(self.r_disco * self.lambda_bce * a_bce / (a_disco + EPS), self.lam_max)
        lam_c = min(self.r_closure * self.lambda_bce * a_bce / (a_clos + EPS), self.lam_max)
        return lam_d, lam_c

    def __call__(self, scores, y, w=None, update=True):
        l_bce = bce_loss(scores, y, w)
        l_disco = disco_loss(scores, y, w)
        l_clos = self.closure(scores, y, w)
        vals = (l_bce.item(), l_disco.item(), l_clos.item())

        if self.adaptive and (update or self.avg is None):
            self._update_avg(vals)
        lam_d, lam_c = self._lambdas()

        total = self.lambda_bce * l_bce + lam_d * l_disco + lam_c * l_clos
        denom = self.lambda_bce * vals[0] + EPS
        return total, {"bce": vals[0], "disco": vals[1], "closure": vals[2],
                       "lam_disco": lam_d, "lam_closure": lam_c,
                       "ratio_disco": lam_d * vals[1] / denom,
                       "ratio_closure": lam_c * vals[2] / denom}


class MDMMLoss:
    """Constrained training with the `mdmm` package (crowsonkb/mdmm).

        minimise  lambda_bce * L_BCE
        s.t.      L_DisCo   <= eps_disco        (mdmm.MaxConstraint, with slack variable)
                  L_closure <= eps_closure      (mdmm.MaxConstraint, with slack variable)

    mdmm builds   L_BCE + sum_c  scale_c * ( lmbda_c * inf_c + damping_c * inf_c^2 / 2 ),
    with inf_c = max - fn - slack^2 (0 when the constraint is just satisfied). The Lagrange
    multipliers lmbda_c are trained by gradient ASCENT (negative learning rate in the optimiser
    param group), the slacks and the network weights by descent.

    Normalisation: scale = 1/eps and damping = 1 (the package default) by default, so the terms are
        lmbda * u + (eps/2) * u^2,   with u = inf / eps  (relative violation),
    i.e. the multiplier does the work and the damping is a weak stabiliser. NOTE: with
    damping = 1/eps the damping term becomes u^2/2, which is huge for a noisy constraint
    (u = 5 gives 12.5, far above the BCE) and made the network squeeze its scores in an earlier
    run. Raise `damping_*` only if a constraint oscillates around its limit.
    For this package a NEGATIVE lmbda means the constraint is active and pushing the term down.

    The package's make_optimizer() uses ONE learning rate for weights and multipliers. With
    Adam-type optimisers a multiplier moves by ~lr per step, which is very slow with only a few
    steps per epoch, so make_optimizer() below builds the same three param groups but with a
    separate (larger) `lambda_lr` for the multipliers.
    """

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
        self._ctx = {}                       # current batch, read by the constraint functions

        def f_disco():
            c = self._ctx
            return disco_loss(c["scores"], c["y"], c["w"])

        def f_closure():
            c = self._ctx
            return self.closure(c["scores"], c["y"], c["w"])

        self.module = mdmm.MDMM([
            mdmm.MaxConstraint(f_disco, eps_disco,
                               scale=scale_disco or 1.0 / eps_disco,
                               damping=damping_disco or 1.0),
            mdmm.MaxConstraint(f_closure, eps_closure,
                               scale=scale_closure or 1.0 / eps_closure,
                               damping=damping_closure or 1.0),
        ])

    def to(self, device):
        self.module.to(device)               # multipliers / slacks must live on the model's device
        return self

    def make_optimizer(self, params, lr=1e-3, lambda_lr=0.05, optimizer=torch.optim.Adamax):
        """Same param groups as mdmm.MDMM.make_optimizer, but separate lr for the multipliers."""
        lambdas = [c.lmbda for c in self.module]
        slacks = [c.slack for c in self.module if hasattr(c, "slack")]
        return optimizer([{"params": list(params), "lr": lr},
                          {"params": lambdas, "lr": -lambda_lr},     # ascent
                          {"params": slacks, "lr": lr}])

    def __call__(self, scores, y, w=None, update=True):
        self._ctx = {"scores": scores, "y": y, "w": w}
        l_bce = bce_loss(scores, y, w)
        ret = self.module(self.lambda_bce * l_bce)        # BCE + constraint terms
        return ret.value, {"bce": l_bce.item(),
                           "disco": ret.fn_values[0].item(),
                           "closure": ret.fn_values[1].item(),
                           "lam_disco": self.module[0].lmbda.item(),
                           "lam_closure": self.module[1].lmbda.item()}

    def monitor_value(self, val, tol=1.5):
        """Early-stopping score: the validation BCE if both constraints are satisfied
        (within tolerance `tol` x eps, since the batch estimates are noisy), otherwise
        a large number plus the relative violation."""
        viol = (max(0.0, val["disco"] - tol * self.eps["disco"]) / self.eps["disco"]
                + max(0.0, val["closure"] - tol * self.eps["closure"]) / self.eps["closure"])
        return val["bce"] if viol == 0.0 else 1e3 + viol


# --------------------------------------------------------------------------
# Data split (stratified 60 / 20 / 20, seeded)
# --------------------------------------------------------------------------
def split_indices(y, seed=42, fracs=(0.6, 0.2, 0.2)):
    """Stratified train/val/test split so signal and bkg fractions are the same in each."""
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


# --------------------------------------------------------------------------
# Training (dynamic number of epochs with early stopping)
# --------------------------------------------------------------------------
def make_loader(X, y, w, batch_size, shuffle, seed):
    g = torch.Generator()
    g.manual_seed(seed)
    ds = TensorDataset(X, y, w)
    # drop_last for training keeps batches large (DisCo needs enough bkg per batch)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=shuffle,
                      generator=g, worker_init_fn=seed_worker)


def run_epoch(model, loader, loss_fn, device, optimizer=None):
    train_mode = optimizer is not None
    model.train(train_mode)
    sums, n = {}, 0
    with torch.set_grad_enabled(train_mode):
        for xb, yb, wb in loader:
            xb, yb, wb = xb.to(device), yb.to(device), wb.to(device)
            scores = model(xb)
            loss, parts = loss_fn(scores, yb, wb, update=train_mode)
            if train_mode:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            parts = {"total": loss.item(), **parts}
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


def train(X, y, w=None, seed=42, max_epochs=300, patience=50, min_epochs=30, min_delta=1e-4,
          batch_size=2048, lr=1e-3, fracs=(0.6, 0.2, 0.2),
          lambda_bce=1.0, lambda_disco=10.0, lambda_closure=1.0,
          adaptive=False, r_disco=0.1, r_closure=0.01,
          method="mdmm", eps_disco=0.01, eps_closure=0.05,
          scale_disco=None, scale_closure=None, damping_disco=5.0, damping_closure=5.0,
          lambda_lr=0.05, closure_kw=None,
          b_low=0.1, b_high=0.9, dropout=0.2, monitor="auto",
          ckpt_path="double_disco_best_mdmm.pt"):
    """Train with early stopping on the validation total loss.

    method="mdmm": minimise BCE subject to L_DisCo <= eps_disco and L_closure <= eps_closure
    with learned Lagrange multipliers (see MDMMLoss). method="fixed": weighted sum.
    monitor="auto": MDMM -> validation BCE among epochs that satisfy the constraints;
    fixed -> validation total loss. "total" / "bce" force a plain quantity.

    Fixed loss strengths from Table 1 of the paper: lambda_bce=1, lambda_disco=10,
    lambda_closure=1 (expected contributions lambda*L ~ 1, 0.1, 0.01 respectively).
    The adaptive ratio mode (adaptive=True, r_disco / r_closure) is kept for experiments only.
    `monitor` is the validation quantity for early stopping ("total" or "bce").

    Training stops when the val loss has not improved by more than `min_delta` for
    `patience` consecutive epochs (never before `min_epochs`, or at `max_epochs`). The best-epoch weights are restored.
    Returns (model, history, data) where data holds the processed tensors and the split.
    """
    set_seed(seed)                      # must come BEFORE building the model
    hparams = {k: v for k, v in locals().items() if k not in ("X", "y", "w")}
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    X = torch.as_tensor(X, dtype=torch.float32)
    y = torch.as_tensor(y, dtype=torch.float32)
    # negative-weight treatment + sig/bkg equalisation (once, on the full set)
    w = torch.ones(len(X)) if w is None else preprocess_weights(y, w)

    idx = split_indices(y.numpy(), seed, fracs)
    for k, v in idx.items():
        print(f"{k:5s}: {len(v):8d} events (sig {int((y[v] == 1).sum())}, bkg {int((y[v] == 0).sum())})")
    train_loader = make_loader(X[idx["train"]], y[idx["train"]], w[idx["train"]], batch_size, True, seed)
    val_loader = make_loader(X[idx["val"]], y[idx["val"]], w[idx["val"]], batch_size, False, seed)

    model = DoubleDisCo(X.shape[1], dropout=dropout).to(device)
    if method == "mdmm":
        loss_fn = MDMMLoss(lambda_bce, eps_disco, eps_closure, scale_disco, scale_closure,
                           damping_disco, damping_closure,
                           b_low=b_low, b_high=b_high, seed=seed, closure_kw=closure_kw).to(device)
        opt = loss_fn.make_optimizer(model.parameters(), lr=lr, lambda_lr=lambda_lr)
    elif method == "fixed":
        loss_fn = DisCoTotalLoss(lambda_bce, r_disco, r_closure, adaptive, lambda_disco,
                                 lambda_closure, b_low=b_low, b_high=b_high, seed=seed,
                                 closure_kw=closure_kw)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
    else:
        raise ValueError("method must be 'mdmm' or 'fixed'")

    def monitor_value(va):
        if monitor == "auto":
            return loss_fn.monitor_value(va) if method == "mdmm" else va["total"]
        return va[monitor]

    history = {"train": [], "val": []}
    best_val, best_epoch, best_state, bad = float("inf"), 0, None, 0

    for ep in range(1, max_epochs + 1):
        tr = run_epoch(model, train_loader, loss_fn, device, opt)
        va = run_epoch(model, val_loader, loss_fn, device)
        # Deterministic constraint values on the whole validation set replace the noisy
        # per-batch averages (random edges, small last batch) for printing, plots and stopping.
        va.update(evaluate_constraints(model, X[idx["val"]], y[idx["val"]], w[idx["val"]]))
        history["train"].append(tr)
        history["val"].append(va)
        print(f"epoch {ep:3d} | train {tr['total']:.4f} (bce {tr['bce']:.4f} disco {tr['disco']:.5f} "
              f"clos {tr['closure']:.4f}) | val {va['total']:.4f} (bce {va['bce']:.4f} "
              f"disco {va['disco']:.5f} clos {va['closure']:.4f}) | "
              f"lam_disco {tr['lam_disco']:.3g} lam_clos {tr['lam_closure']:.3g}"
              + (f" | contribution/BCE: disco {tr['ratio_disco']:.4f} clos {tr['ratio_closure']:.4f}"
                 if "ratio_disco" in tr else ""))

        mval = monitor_value(va)
        if mval < best_val - min_delta:
            best_val, best_epoch, bad = mval, ep, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"state_dict": best_state, "n_features": X.shape[1], "epoch": ep}, ckpt_path)
        else:
            bad += 1
            if bad >= patience and ep >= min_epochs:
                print(f"Early stopping at epoch {ep} (best epoch {best_epoch}, val {best_val:.4f})")
                break

    model.load_state_dict(best_state)           # restore the best epoch
    history["best_epoch"] = best_epoch
    # data = {"X": X, "y": y, "w": w, "idx": idx}
    data = {"X": X, "y": y, "w": w, "idx": idx, "hparams": hparams, "device": str(device)}
    return model, history, data


# --------------------------------------------------------------------------
# Inference
# --------------------------------------------------------------------------
@torch.no_grad()
def predict(model, X, batch_size=16384):
    """Return numpy array (N, 2) = [DNN1, DNN2] scores. Uses eval mode (no dropout)."""
    device = next(model.parameters()).device
    model.eval()
    X = torch.as_tensor(X, dtype=torch.float32)
    out = [model(X[i:i + batch_size].to(device)).cpu() for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy()


@torch.no_grad()
def evaluate_constraints(model, X, y, w, max_bkg=12000, grid=(0.5, 0.7, 0.9, 0.95), k=100.0):
    """Deterministic constraint values on a whole set (used for monitoring / early stopping).

    DisCo: distance correlation of (DNN1, DNN2) on (up to max_bkg) background events.
    Closure: mean |non-closure| over a FIXED grid of background-score quantile edges.
    Unlike the per-batch training losses this does not depend on batch composition or on
    random bin edges, so it is a stable quantity to compare epochs with."""
    s = torch.as_tensor(predict(model, X))
    bkg = (y == 0).nonzero().squeeze(1)[:max_bkg]
    s1, s2, wb = s[bkg, 0], s[bkg, 1], w[bkg]
    disco = distance_corr_sq(s1, s2, wb).item()
    clos = []
    for q1 in grid:
        for q2 in grid:
            b1, b2 = torch.quantile(s1, q1), torch.quantile(s2, q2)
            clos.append(abs(closure_from_edges(s1, s2, wb, b1, b2, k).item()))
    return {"disco": disco, "closure": float(np.mean(clos))}


# --------------------------------------------------------------------------
# Plots
# --------------------------------------------------------------------------
def weighted_roc(y, score, w):
    """Weighted ROC: returns fpr, tpr, auc (signal = positive class)."""
    order = np.argsort(-score, kind="stable")
    y, w = y[order], w[order]
    tps = np.cumsum(w * (y == 1))
    fps = np.cumsum(w * (y == 0))
    tpr = np.concatenate([[0.0], tps / tps[-1]])
    fpr = np.concatenate([[0.0], fps / fps[-1]])
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2.0))
    return fpr, tpr, auc


def plot_losses(history, path="loss_curves.png"):

    ep = np.arange(1, len(history["train"]) + 1)
    fig, axs = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    for ax, key, title in zip(axs.ravel(), ["total", "bce", "disco", "closure"],
                              ["Total loss", "BCE", "DisCo (dCorr$^2$)", "Closure"]):
        ax.plot(ep, [h[key] for h in history["train"]], label="train")
        ax.plot(ep, [h[key] for h in history["val"]], label="validation")
        ax.axvline(history["best_epoch"], color="gray", ls="--", lw=1, label="best epoch")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    for ax in axs[1]:
        ax.set_xlabel("epoch")
    axs[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_multipliers(history, path="multipliers.png", eps=None):
    """Lagrange multipliers (MDMM) and constraint values per epoch."""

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


def plot_roc(preds, y, w, path="roc.png"):
    """preds: dict split -> scores (N,2); y, w: dict split -> arrays. Test solid, train dashed."""

    fig, ax = plt.subplots(figsize=(6.5, 6))
    colors = {0: "tab:blue", 1: "tab:red"}
    for split, ls in (("test", "-"), ("train", "--")):
        for j, name in enumerate(["DNN1", "DNN2"]):
            fpr, tpr, auc = weighted_roc(y[split], preds[split][:, j], w[split])
            ax.plot(fpr, tpr, ls=ls, color=colors[j], label=f"{name} {split} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], color="gray", lw=0.8, ls=":")
    ax.set_xlabel("Background efficiency (FPR)")
    ax.set_ylabel("Signal efficiency (TPR)")
    ax.set_title("ROC (weighted)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_dnn_plane(scores, y, w, path="dnn1_dnn2_plane.png", bins=50):
    """Weighted DNN1 vs DNN2 plane for signal and background (no ABCD boundaries)."""

    fig, axs = plt.subplots(1, 2, figsize=(12, 5.2), sharex=True, sharey=True)
    for ax, cls, title in zip(axs, (0, 1), ("Background", "Signal")):
        m = y == cls
        h, xe, ye = np.histogram2d(scores[m, 0], scores[m, 1], bins=bins,
                                   range=[[0, 1], [0, 1]], weights=w[m])
        h = np.ma.masked_less_equal(h, 0)
        pc = ax.pcolormesh(xe, ye, h.T, norm=LogNorm(), cmap="viridis")
        fig.colorbar(pc, ax=ax, label="weighted events")
        ax.set_title(f"{title} (test set)")
        ax.set_xlabel("DNN1 score")
    axs[0].set_ylabel("DNN2 score")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_closure_scan(scores, y, w, grid=None, cls=0, path="closure_scan.png"):
    """
    Scan ABCD cut pairs (cx on DNN1, cy on DNN2) and map the closure D_obs / (B*C/A).
    Left : closure ratio (1 = perfect)
    Right: non-closure significance (D - D_pred) / sqrt(eD^2 + eDpred^2)
    Cells where any of A, B, C, D is empty are masked.
    """

    if grid is None:
        grid = np.linspace(0.3, 0.95, 14)
    m = y == cls
    x1, x2, ww = scores[m, 0], scores[m, 1], w[m]
    w2 = ww**2
    n = len(grid)
    ratio = np.full((n, n), np.nan)
    signif = np.full((n, n), np.nan)

    for i, cx in enumerate(grid):
        for j, cy in enumerate(grid):
            lo1, lo2 = x1 < cx, x2 < cy
            regs = {"A": lo1 & lo2, "B": ~lo1 & lo2, "C": lo1 & ~lo2, "D": ~lo1 & ~lo2}
            N = {k: ww[s].sum() for k, s in regs.items()}
            E = {k: np.sqrt(w2[s].sum()) for k, s in regs.items()}
            if min(N.values()) <= 0:
                continue
            Dp = N["B"] * N["C"] / N["A"]
            eDp = Dp * np.sqrt((E["B"]/N["B"])**2 + (E["C"]/N["C"])**2 + (E["A"]/N["A"])**2)
            ratio[i, j] = N["D"] / Dp
            signif[i, j] = (N["D"] - Dp) / np.hypot(E["D"], eDp)

    fig, axs = plt.subplots(1, 2, figsize=(12.5, 5.4), sharex=True, sharey=True)
    pc0 = axs[0].pcolormesh(grid, grid, np.ma.masked_invalid(ratio).T, shading="nearest",
                            cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=1.0, vmin=0.7, vmax=1.3))
    fig.colorbar(pc0, ax=axs[0], label="A_obs / A_pred")
    axs[0].set_title("ABCD closure vs cuts")
    pc1 = axs[1].pcolormesh(grid, grid, np.ma.masked_invalid(signif).T, shading="nearest",
                            cmap="RdBu_r", norm=TwoSlopeNorm(vcenter=0.0, vmin=-3, vmax=3))
    fig.colorbar(pc1, ax=axs[1], label="(A_obs − A_pred) / σ")
    axs[1].set_title("Non-closure significance")
    for ax in axs:
        ax.set_xlabel("DNN1 cut")
    axs[0].set_ylabel("DNN2 cut")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return grid, ratio, signif


def weighted_corr(a, b, w):
    w = w / w.sum()
    ma, mb = (w * a).sum(), (w * b).sum()
    cov = (w * (a - ma) * (b - mb)).sum()
    return cov / np.sqrt((w * (a - ma) ** 2).sum() * (w * (b - mb) ** 2).sum())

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


def dump_run_info(path, args, features, model, history, data, input_files,
                  per_mass_rows=None, train_seconds=None):
    """Write what is needed to identify / reproduce a training run to a text file."""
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
    kv("device", data["device"])
    if data["device"].startswith("cuda"):
        kv("gpu", torch.cuda.get_device_name(0))

    sec("INPUT")
    for k, v in input_files.items():
        kv(k, v)
    kv("n events total", len(data["y"]))

    sec("SPLIT (processed weights: neg-weight fix + sig/bkg equalisation)")
    L.append(f"{'split':6s} {'n_sig':>9s} {'n_bkg':>9s} {'sum_w_sig':>13s} {'sum_w_bkg':>13s}")
    for split, idx in data["idx"].items():
        yy, ww = data["y"][idx], data["w"][idx]
        L.append(f"{split:6s} {int((yy == 1).sum()):9d} {int((yy == 0).sum()):9d} "
                 f"{ww[yy == 1].sum().item():13.6g} {ww[yy == 0].sum().item():13.6g}")

    sec("FEATURES (input BatchNorm running statistics, best epoch)")
    mean = model.normData.running_mean.cpu().numpy()
    std = np.sqrt(model.normData.running_var.cpu().numpy())
    L.append(f"{'idx':>3s}  {'name':32s} {'mean':>12s} {'std':>12s}")
    for i, f in enumerate(features):
        L.append(f"{i:3d}  {f:32s} {mean[i]:12.5g} {std[i]:12.5g}")

    sec("HYPERPARAMETERS (arguments of train())")
    for k in sorted(hp):
        kv(k, hp[k])

    sec("LOSS / CLOSURE SETTINGS")
    cl = {k: p.default for k, p in inspect.signature(ClosureLoss.__init__).parameters.items()
          if k != "self"}
    cl.update({k: hp[k] for k in ("b_low", "b_high", "seed")})
    cl.update(hp["closure_kw"] or {})
    for k, v in sorted(cl.items()):
        kv(f"closure.{k}", v)
    kv("bce clamp (EPS)", EPS)
    if hp["method"] == "mdmm":
        for name in ("disco", "closure"):
            eps = hp[f"eps_{name}"]
            kv(f"constraint {name}", f"<= {eps} (damping {hp[f'damping_{name}']}, "
                                     f"scale {hp[f'scale_{name}'] or 1.0 / eps})")
        kv("optimizer", f"Adamax, lr={hp['lr']}, lambda_lr={hp['lambda_lr']} (ascent)")
    else:
        kv("weights", f"bce {hp['lambda_bce']}, disco {hp['lambda_disco']}, "
                      f"closure {hp['lambda_closure']} (adaptive={hp['adaptive']})")
        kv("optimizer", f"Adam, lr={hp['lr']}")

    sec("MODEL")
    L.append(str(model))
    kv("n parameters", sum(p.numel() for p in model.parameters()))

    sec("TRAINING OUTCOME")
    be = history["best_epoch"]
    kv("epochs run", len(history["train"]))
    kv("best epoch", be)
    for name in ("train", "val"):
        h = history[name][be - 1]
        kv(f"{name} @best epoch", ", ".join(f"{k} {v:.5g}" for k, v in h.items()))
    if hp["method"] == "mdmm":
        va = history["val"][be - 1]
        for name in ("disco", "closure"):       # same 1.5 x eps tolerance as monitor_value
            ok = va[name] <= 1.5 * hp[f"eps_{name}"]
            kv(f"val {name} within 1.5 eps", "yes" if ok else "NO")

    if per_mass_rows:
        sec("PER-MASS TEST SUMMARY (bkg mass fixed to m)")
        cols = list(per_mass_rows[0].keys())
        L.append(" ".join(f"{c:>12s}" for c in cols))
        for r in per_mass_rows:
            L.append(" ".join(f"{r[c]:12.5g}" for c in cols))

    with open(path, "w") as f:
        f.write("\n".join(L).lstrip("\n") + "\n")
    print(f"Run info written to {path}")


if __name__ == "__main__":
    argparse = argparse.ArgumentParser()
    argparse.add_argument("--method", type=str, default="mdmm", choices=["mdmm", "fixed"],
                          help="training method: mdmm (default) or fixed weighted sum")
    argparse.add_argument("--max_epochs", type=int, default=800, help="max epochs (default 500)")
    argparse.add_argument("--patience", type=int, default=50, help="early stopping patience (default 50)")
    argparse.add_argument("--batch_size", type=int, default=4096, help="batch size (default 4096)")
    argparse.add_argument("--seed", type=int, default=42, help="random seed (default 42)")
    argparse.add_argument("--eps_disco", type=float, default=0.01, help="DisCo constraint (default 0.01)")
    argparse.add_argument("--eps_closure", type=float, default=0.05, help="Closure constraint (default 0.05)")
    argparse.add_argument("--model_ext", type=str, default="v0", help="model filename extension (default v0)")
    args = argparse.parse_args()
    model_dir = os.path.join(output_dir, f"double_disco_{args.method}_{args.model_ext}")
    os.makedirs(model_dir, exist_ok=True)
    SEED = args.seed
    BKG_FILE = "Torch_Input/bkg_Resolved_parametric_m_hyp.pt"      # torch.save({"X", "w", "features"}, ...)
    SIG_FILE = "Torch_Input/sig_Resolved_parametric_m_hyp.pt"

    bkg = torch.load(BKG_FILE)
    sig = torch.load(SIG_FILE)
    assert bkg["features"] == sig["features"], "signal/background feature order differs"
    features = bkg["features"]

    # labels: 0 = background, 1 = signal
    X = torch.cat([bkg["X"], sig["X"]]).float()
    y = torch.cat([torch.zeros(len(bkg["X"])), torch.ones(len(sig["X"]))])
    w = torch.cat([bkg["w"], sig["w"]]).float()      # raw evt_wgt; train() preprocesses them
    print(f"X {tuple(X.shape)} | bkg {len(bkg['X'])} | sig {len(sig['X'])} | {len(features)} features")

    # 60 / 20 / 20 split, up to 200 epochs, stops when val loss stalls for 15 epochs.
    # method="mdmm" (default): min BCE s.t. dCorr^2 <= eps_disco, closure <= eps_closure.
    # Use method="fixed" for the paper's weighted sum (lambda_bce=1, lambda_disco=10, lambda_closure=1).
    method = args.method  # or "fixed" for the weighted sum
    t0 = time.time()
    model, history, data = train(X, y, w, seed=SEED, max_epochs=args.max_epochs, patience=args.patience,
                                 batch_size=args.batch_size, method = method, eps_disco=args.eps_disco, eps_closure=args.eps_closure,
                                 ckpt_path=os.path.join(model_dir, f"double_disco_best_{method}.pt"))

    train_seconds = time.time() - t0
    # final model (best epoch) + metadata
    torch.save({"state_dict": model.state_dict(), "features": features,
                "n_features": X.shape[1], "best_epoch": history["best_epoch"]}, model_dir + "/double_disco.pt")

    # ---- inference on every split (processed weights: neg-weight fix + sig/bkg equalised)
    preds, ys, ws = {}, {}, {}
    for split, idx in data["idx"].items():
        preds[split] = predict(model, data["X"][idx])
        ys[split] = data["y"][idx].numpy()
        ws[split] = data["w"][idx].numpy()

    # plot_losses(history, "loss_curves.png")
    # plot_multipliers(history, "multipliers.png", eps={"disco": 0.01, "closure": 0.1})
    # plot_roc(preds, ys, ws, "roc.png")
    # plot_dnn_plane(preds["test"], ys["test"], ws["test"], "dnn1_dnn2_plane.png")

    if method == "mdmm":
        plot_losses(history, os.path.join(model_dir, "loss_curves_mdmm.png"))
        plot_multipliers(history, os.path.join(model_dir, "multipliers_mdmm.png"), eps={"disco": args.eps_disco, "closure": args.eps_closure})
        plot_roc(preds, ys, ws, os.path.join(model_dir, "roc_mdmm.png"))
        plot_dnn_plane(preds["test"], ys["test"], ws["test"], os.path.join(model_dir, "dnn1_dnn2_plane_mdmm.png"))
        plot_closure_scan(preds["test"], ys["test"], ws["test"], grid = np.linspace(0.1, 0.9, 10), path=os.path.join(model_dir, "closure_scan_mdmm.png"))
    else:
        plot_losses(history, os.path.join(model_dir, "loss_curves_fixed.png"))
        plot_multipliers(history, os.path.join(model_dir, "multipliers_fixed.png"), eps={"disco": args.eps_disco, "closure": args.eps_closure})
        plot_roc(preds, ys, ws, os.path.join(model_dir, "roc_fixed.png"))
        plot_dnn_plane(preds["test"], ys["test"], ws["test"], os.path.join(model_dir, "dnn1_dnn2_plane_fixed.png"))
        plot_closure_scan(preds["test"], ys["test"], ws["test"], grid = np.linspace(0.1, 0.9, 10), path=os.path.join(model_dir, "closure_scan_fixed.png"))

    bk = ys["test"] == 0
    print("test bkg weighted linear correlation(DNN1, DNN2):",
          round(float(weighted_corr(preds["test"][bk, 0], preds["test"][bk, 1], ws["test"][bk])), 4))
    for j, name in enumerate(["DNN1", "DNN2"]):
        print(f"{name} test AUC:", round(weighted_roc(ys["test"], preds["test"][:, j], ws["test"])[2], 4))
    # masses = [12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
    # dump_run_info(os.path.join(model_dir, "run_info.txt"), args, features, masses, model, history, data,
    #               input_files={"bkg file": BKG_FILE, "sig file": SIG_FILE},
    #               per_mass_rows=rows, train_seconds=train_seconds)
    dump_run_info(os.path.join(model_dir, "run_info.txt"), args, features, model, history, data,
                  input_files={"bkg file": BKG_FILE, "sig file": SIG_FILE}, train_seconds=train_seconds)
    print("Saved: loss_curves.png, multipliers.png, roc.png, dnn1_dnn2_plane.png, double_disco.pt")