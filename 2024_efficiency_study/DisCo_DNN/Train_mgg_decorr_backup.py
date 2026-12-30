# """
# Double-DisCo + decorrelation of DNN1 and DNN2 from m_gg (background, 10-70 GeV).

# Put this next to your training script. BASE is its module name (file name without .py),
# default "Disco_NN_MDMM_v2"; override with:  BASE=my_script python train_mgg_decorr.py ...

# The input .pt files need one extra key: "Mgg" (N,), row-aligned with "X".

# Constraints (MDMM):  disco(s1,s2) <= eps_disco, closure <= eps_closure,
#                      disco(s1,mgg) <= eps_mass, disco(s2,mgg) <= eps_mass
# If --mass_feature is an input, the m_gg terms are evaluated with ALL background set to
# one mass hypothesis (random per batch, all of them in validation), as at inference.
# """
# import argparse
# import copy
# import importlib
# import os
# import time

# import matplotlib
# matplotlib.use("Agg")
# import matplotlib.pyplot as plt
# import numpy as np
# import torch
# from mdmm import mdmm
# from torch.utils.data import DataLoader, TensorDataset

# B = importlib.import_module(os.environ.get("BASE", "Disco_NN_MDMM_v2"))


# class MassMDMMLoss(B.MDMMLoss):
#     def __init__(self, eps_disco, eps_closure, eps_mass, damping=5.0, seed=42):
#         super().__init__(1.0, eps_disco, eps_closure, seed=seed)
#         self.eps.update(mass1=eps_mass, mass2=eps_mass)
#         fns = {
#             "disco": lambda: B.disco_loss(self._ctx["scores"], self._ctx["y"], self._ctx["w"]),
#             "closure": lambda: self.closure(self._ctx["scores"], self._ctx["y"], self._ctx["w"]),
#             "mass1": lambda: self._ctx["pen"][0],
#             "mass2": lambda: self._ctx["pen"][1],
#         }
#         self.module = mdmm.MDMM([
#             mdmm.MaxConstraint(f, self.eps[k], scale=1.0 / self.eps[k], damping=damping)
#             for k, f in fns.items()])

#     def __call__(self, scores, y, w, pen):
#         self._ctx = {"scores": scores, "y": y, "w": w, "pen": pen}
#         bce = B.bce_loss(scores, y, w)
#         ret = self.module(bce)
#         parts = {"total": ret.value.item(), "bce": bce.item()}
#         for i, k in enumerate(["disco", "closure", "mass1", "mass2"]):
#             parts[k] = ret.fn_values[i].item()
#             parts[f"lam_{k}"] = self.module[i].lmbda.item()
#         return ret.value, parts

#     def monitor_value(self, val, tol=1.5):
#         viol = sum(max(0.0, val[k] - tol * e) / e for k, e in self.eps.items())
#         return val["bce"] if viol == 0.0 else 1e3 + viol


# def mass_penalty(model, x, yb, wb, mb, mcol, masses, window, gen):
#     """dCorr^2 of (s1, mgg) and (s2, mgg) on background inside the m_gg window."""
#     sel = (yb == 0) & (mb >= window[0]) & (mb <= window[1])
#     if sel.sum() < 50:
#         return x.new_zeros(2)
#     xs = x[sel].clone()
#     if mcol is not None:
#         xs[:, mcol] = masses[torch.randint(len(masses), (1,), generator=gen).item()]
#     was_training = model.training
#     model.eval()                  # no dropout, BatchNorm statistics not updated
#     s = model(xs)
#     model.train(was_training)
#     return torch.stack([B.distance_corr_sq(s[:, j], mb[sel], wb[sel]) for j in (0, 1)])


# def mass_table(model, X, y, w, mgg, mcol, masses, window, max_bkg=4000):
#     """Per mass hypothesis: [dcorr2(s1,mgg), dcorr2(s2,mgg)] on background."""
#     sel = ((y == 0) & (mgg >= window[0]) & (mgg <= window[1])).nonzero().squeeze(1)[:max_bkg]
#     rows = []
#     for m in (masses if mcol is not None else [None]):
#         x = X[sel].clone()
#         if m is not None:
#             x[:, mcol] = m
#         s = torch.as_tensor(B.predict(model, x))
#         rows.append([B.distance_corr_sq(s[:, j], mgg[sel], w[sel]).item() for j in (0, 1)])
#     return np.array(rows)


# def run_epoch(model, loader, loss_fn, device, mcol, masses, window, gen, opt=None):
#     train_mode = opt is not None
#     model.train(train_mode)
#     sums, n = {}, 0
#     with torch.set_grad_enabled(train_mode):
#         for xb, yb, wb, mb in loader:
#             xb, yb, wb, mb = (t.to(device) for t in (xb, yb, wb, mb))
#             scores = model(xb)
#             pen = mass_penalty(model, xb, yb, wb, mb, mcol, masses, window, gen)
#             loss, parts = loss_fn(scores, yb, wb, pen)
#             if train_mode:
#                 opt.zero_grad(set_to_none=True)
#                 loss.backward()
#                 opt.step()
#             for k, v in parts.items():
#                 sums[k] = sums.get(k, 0.0) + v
#             n += 1
#     return {k: v / max(n, 1) for k, v in sums.items()}


# def load(path):
#     d = torch.load(path)
#     if "Mgg" not in d:
#         raise KeyError(f"{path} has no 'Mgg' key: add m_gg when you build the file")
#     assert len(d["Mgg"]) == len(d["X"]), "mgg and X are not row-aligned"
#     return d


# def main():
#     p = argparse.ArgumentParser()
#     p.add_argument("--bkg", default="Torch_Input/bkg_Resolved_parametric_mgg.pt")
#     p.add_argument("--sig", default="Torch_Input/sig_Resolved_parametric_mgg.pt")
#     p.add_argument("--mass_feature", default="mass_point", help="'none' for non-parametric")
#     p.add_argument("--drop_features", nargs="*", default=[])
#     p.add_argument("--mgg_range", nargs=2, type=float, default=[10.0, 70.0])
#     p.add_argument("--eps_disco", type=float, default=0.01)
#     p.add_argument("--eps_closure", type=float, default=0.05)
#     p.add_argument("--eps_mass", type=float, default=0.01)
#     p.add_argument("--max_epochs", type=int, default=800)
#     p.add_argument("--patience", type=int, default=50)
#     p.add_argument("--batch_size", type=int, default=4096)
#     p.add_argument("--lr", type=float, default=1e-3)
#     p.add_argument("--lambda_lr", type=float, default=0.05)
#     p.add_argument("--seed", type=int, default=42)
#     p.add_argument("--model_ext", default="mgg_v0")
#     args = p.parse_args()

#     B.set_seed(args.seed)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     model_dir = os.path.join(B.output_dir, f"double_disco_mdmm_{args.model_ext}")
#     os.makedirs(model_dir, exist_ok=True)

#     bkg, sig = load(args.bkg), load(args.sig)
#     assert bkg["features"] == sig["features"], "signal/background feature order differs"
#     all_features = list(bkg["features"])
#     unknown = set(args.drop_features) - set(all_features)
#     assert not unknown, f"unknown features to drop: {unknown}"
#     keep = [i for i, f in enumerate(all_features) if f not in args.drop_features]
#     features = [all_features[i] for i in keep]
#     for f in features:
#         if "mgg" in f.lower():
#             print(f"WARNING: input '{f}' looks like it uses m_gg; consider --drop_features {f}")

#     X = torch.cat([bkg["X"], sig["X"]]).float()[:, keep]
#     y = torch.cat([torch.zeros(len(bkg["X"])), torch.ones(len(sig["X"]))])
#     w = B.preprocess_weights(y, torch.cat([bkg["w"], sig["w"]]).float())
#     mgg = torch.cat([torch.as_tensor(bkg["Mgg"]), torch.as_tensor(sig["Mgg"])]).float()

#     mcol, masses = None, []
#     if args.mass_feature.lower() != "none":
#         if args.mass_feature not in features:
#             raise ValueError(f"'{args.mass_feature}' not in features: {features}")
#         mcol = features.index(args.mass_feature)
#         masses = torch.unique(X[y == 1, mcol]).tolist()
#         assert len(masses) <= 30, "mass feature should take discrete values"
#         print("mass hypotheses:", masses)

#     idx = B.split_indices(y.numpy(), args.seed)
#     loaders = {}
#     for name in ("train", "val"):
#         i = idx[name]
#         loaders[name] = DataLoader(
#             TensorDataset(X[i], y[i], w[i], mgg[i]), batch_size=args.batch_size,
#             shuffle=name == "train", drop_last=name == "train",
#             generator=torch.Generator().manual_seed(args.seed))

#     model = B.DoubleDisCo(X.shape[1]).to(device)
#     loss_fn = MassMDMMLoss(args.eps_disco, args.eps_closure, args.eps_mass,
#                            seed=args.seed).to(device)
#     opt = loss_fn.make_optimizer(model.parameters(), lr=args.lr, lambda_lr=args.lambda_lr)
#     gen = torch.Generator().manual_seed(args.seed)
#     window = args.mgg_range
#     va_i = idx["val"]

#     history = {"train": [], "val": []}
#     best, best_epoch, best_state, bad = float("inf"), 0, None, 0
#     t0 = time.time()
#     for ep in range(1, args.max_epochs + 1):
#         tr = run_epoch(model, loaders["train"], loss_fn, device, mcol, masses, window, gen, opt)
#         va = run_epoch(model, loaders["val"], loss_fn, device, mcol, masses, window, gen)
#         va.update(B.evaluate_constraints(model, X[va_i], y[va_i], w[va_i]))
#         tab = mass_table(model, X[va_i], y[va_i], w[va_i], mgg[va_i], mcol, masses, window)
#         va["mass1"], va["mass2"] = (float(v) for v in tab.mean(axis=0))
#         history["train"].append(tr)
#         history["val"].append(va)
#         print(f"epoch {ep:3d} | val bce {va['bce']:.4f} disco {va['disco']:.5f} "
#               f"clos {va['closure']:.4f} mgg1 {va['mass1']:.5f} mgg2 {va['mass2']:.5f} | "
#               f"lam_mgg {tr['lam_mass1']:.3g} {tr['lam_mass2']:.3g}")

#         value = loss_fn.monitor_value(va)
#         if value < best - 1e-4:
#             best, best_epoch, bad = value, ep, 0
#             best_state = copy.deepcopy(model.state_dict())
#             torch.save({"state_dict": best_state, "features": features,
#                         "n_features": X.shape[1], "best_epoch": ep},
#                        os.path.join(model_dir, "double_disco.pt"))
#         else:
#             bad += 1
#             if bad >= args.patience and ep >= 30:
#                 break

#     model.load_state_dict(best_state)
#     history["best_epoch"] = best_epoch
#     if best >= 1e3:
#         print("WARNING: no epoch satisfied all constraints; saved the least violating one")

#     preds = {k: B.predict(model, X[i]) for k, i in idx.items()}
#     ys = {k: y[i].numpy() for k, i in idx.items()}
#     ws = {k: w[i].numpy() for k, i in idx.items()}
#     B.plot_losses(history, os.path.join(model_dir, "loss_curves.png"))
#     B.plot_roc(preds, ys, ws, os.path.join(model_dir, "roc.png"))
#     B.plot_dnn_plane(preds["test"], ys["test"], ws["test"],
#                      os.path.join(model_dir, "dnn1_dnn2_plane.png"))
#     B.plot_closure_scan(preds["test"], ys["test"], ws["test"], grid=np.linspace(0.1, 0.9, 10),
#                         path=os.path.join(model_dir, "closure_scan.png"))

#     fig, axs = plt.subplots(1, 2, figsize=(11, 4))
#     for ax, k in zip(axs, ("mass1", "mass2")):
#         ax.plot([h[k] for h in history["val"]])
#         ax.axhline(args.eps_mass, color="k", ls="--")
#         ax.set(yscale="log", xlabel="epoch", title=f"val dCorr$^2$({k[-1]}, mgg)")
#     fig.tight_layout()
#     fig.savefig(os.path.join(model_dir, "mgg_constraints.png"), dpi=150)
#     plt.close(fig)

#     te = idx["test"]
#     tab = mass_table(model, X[te], y[te], w[te], mgg[te], mcol, masses, window)
#     print("test dCorr^2 with mgg (DNN1, DNN2):")
#     for m, row in zip(masses if mcol is not None else ["all"], tab):
#         print(f"  mass {m}: {row[0]:.5f} {row[1]:.5f}")
#     for j, name in enumerate(["DNN1", "DNN2"]):
#         print(f"{name} test AUC: {B.weighted_roc(ys['test'], preds['test'][:, j], ws['test'])[2]:.4f}")

#     hp = dict(method="mdmm", seed=args.seed, b_low=0.1, b_high=0.9, closure_kw=None,
#               eps_disco=args.eps_disco, eps_closure=args.eps_closure, eps_mass=args.eps_mass,
#               damping_disco=5.0, damping_closure=5.0, scale_disco=None, scale_closure=None,
#               lr=args.lr, lambda_lr=args.lambda_lr, batch_size=args.batch_size)
#     data = {"y": y, "w": w, "idx": idx, "hparams": hp, "device": str(device)}
#     B.dump_run_info(os.path.join(model_dir, "run_info.txt"), args, features, model, history,
#                     data, {"bkg file": args.bkg, "sig file": args.sig},
#                     train_seconds=time.time() - t0)


# if __name__ == "__main__":
#     main()






"""
Double-DisCo + decorrelation of DNN1 and DNN2 from m_gg (background, 10-70 GeV).

Put this next to your training script. BASE is its module name (file name without .py),
default "Disco_NN_MDMM_v2"; override with:  BASE=my_script python train_mgg_decorr.py ...

The input .pt files need one extra key: "Mgg" (N,), row-aligned with "X".

Constraints (MDMM):  disco(s1,s2) <= eps_disco, closure <= eps_closure,
                     disco(s1,mgg) <= eps_mass, disco(s2,mgg) <= eps_mass
If --mass_feature is an input, the m_gg terms are evaluated with ALL background set to
one mass hypothesis (random per batch, all of them in validation), as at inference.
"""
import argparse
import copy
import importlib
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from mdmm import mdmm
from torch.utils.data import DataLoader, TensorDataset
from matplotlib.colors import LogNorm

B = importlib.import_module(os.environ.get("BASE", "Disco_NN_MDMM_v2"))


class MassMDMMLoss(B.MDMMLoss):
    def __init__(self, eps_disco, eps_closure, eps_mass, damping=5.0, seed=42):
        super().__init__(1.0, eps_disco, eps_closure, seed=seed)
        self.eps.update(mass1=eps_mass, mass2=eps_mass)
        fns = {
            "disco": lambda: B.disco_loss(self._ctx["scores"], self._ctx["y"], self._ctx["w"]),
            "closure": lambda: self.closure(self._ctx["scores"], self._ctx["y"], self._ctx["w"]),
            "mass1": lambda: self._ctx["pen"][0],
            "mass2": lambda: self._ctx["pen"][1],
        }
        self.module = mdmm.MDMM([
            mdmm.MaxConstraint(f, self.eps[k], scale=1.0 / self.eps[k], damping=damping)
            for k, f in fns.items()])

    def __call__(self, scores, y, w, pen):
        self._ctx = {"scores": scores, "y": y, "w": w, "pen": pen}
        bce = B.bce_loss(scores, y, w)
        ret = self.module(bce)
        parts = {"total": ret.value.item(), "bce": bce.item()}
        for i, k in enumerate(["disco", "closure", "mass1", "mass2"]):
            parts[k] = ret.fn_values[i].item()
            parts[f"lam_{k}"] = self.module[i].lmbda.item()
        return ret.value, parts

    def monitor_value(self, val, tol=1.1):
        viol = sum(max(0.0, val[k] - tol * e) / e for k, e in self.eps.items())
        return val["bce"] if viol == 0.0 else 1e3 + viol


def mass_penalty(model, x, yb, wb, mb, mcol, masses, window, gen):
    """dCorr^2 of (s1, mgg) and (s2, mgg) on background inside the m_gg window."""
    sel = (yb == 0) & (mb >= window[0]) & (mb <= window[1])
    if sel.sum() < 50:
        return x.new_zeros(2)
    xs = x[sel].clone()
    if mcol is not None:
        xs[:, mcol] = masses[torch.randint(len(masses), (1,), generator=gen).item()]
    was_training = model.training
    model.eval()                  # no dropout, BatchNorm statistics not updated
    s = model(xs)
    model.train(was_training)
    if torch.rand(1).item() < 0.05:
        mw, ww = mb[sel], wb[sel]
        perm = torch.randperm(len(mw), device=mw.device)
        floor = [B.distance_corr_sq(s[:, j].detach(), mw[perm], ww).item() for j in (0, 1)]
        neff = (ww.sum() ** 2 / (ww ** 2).sum()).item()
        print(f"floor {floor[0]:.4f} {floor[1]:.4f} | n {len(mw)} neff {neff:.0f}")
    return torch.stack([B.distance_corr_sq(s[:, j], mb[sel], wb[sel]) for j in (0, 1)])


def mass_table(model, X, y, w, mgg, mcol, masses, window, max_bkg=4000):
    """Per mass hypothesis: [dcorr2(s1,mgg), dcorr2(s2,mgg)] on background."""
    sel = ((y == 0) & (mgg >= window[0]) & (mgg <= window[1])).nonzero().squeeze(1)[:max_bkg]
    rows = []
    for m in (masses if mcol is not None else [None]):
        x = X[sel].clone()
        if m is not None:
            x[:, mcol] = m
        s = torch.as_tensor(B.predict(model, x))
        rows.append([B.distance_corr_sq(s[:, j], mgg[sel], w[sel]).item() for j in (0, 1)])
    return np.array(rows)


def run_epoch(model, loader, loss_fn, device, mcol, masses, window, gen, opt=None):
    train_mode = opt is not None
    model.train(train_mode)
    sums, n = {}, 0
    with torch.set_grad_enabled(train_mode):
        for xb, yb, wb, mb in loader:
            xb, yb, wb, mb = (t.to(device) for t in (xb, yb, wb, mb))
            scores = model(xb)
            pen = mass_penalty(model, xb, yb, wb, mb, mcol, masses, window, gen)
            loss, parts = loss_fn(scores, yb, wb, pen)
            if train_mode:
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
            for k, v in parts.items():
                sums[k] = sums.get(k, 0.0) + v
            n += 1
    return {k: v / max(n, 1) for k, v in sums.items()}


TERMS = [("disco", "DisCo(DNN1, DNN2)"), ("closure", "Closure"),
         ("mass1", "DisCo(DNN1, mgg)"), ("mass2", "DisCo(DNN2, mgg)")]


def plot_losses(history, path):
    ep = np.arange(1, len(history["train"]) + 1)
    fig, axs = plt.subplots(2, 3, figsize=(16, 8), sharex=True)
    for ax, (key, title) in zip(axs.ravel(), [("total", "Total loss"), ("bce", "BCE")] + TERMS):
        for split, label in (("train", "train"), ("val", "validation")):
            ax.plot(ep, [h[key] for h in history[split]], label=label)
        ax.axvline(history["best_epoch"], color="gray", ls="--", lw=1, label="best epoch")
        ax.set(title=title, xlabel="epoch")
        ax.tick_params(labelbottom=True)
        ax.grid(alpha=0.3)
    axs[0, 0].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_multipliers(history, path, eps):
    """All four Lagrange multipliers and constraint values per epoch."""
    ep = np.arange(1, len(history["train"]) + 1)
    fig, axs = plt.subplots(2, 3, figsize=(16, 8))
    for key, title in TERMS:
        axs[0, 0].plot(ep, [h[f"lam_{key}"] for h in history["train"]], label=title)
    axs[0, 0].set_title("Lagrange multipliers")
    axs[0, 0].legend(fontsize=8)
    for ax, (key, title) in zip(axs.ravel()[1:], TERMS):
        for split, label in (("train", "train"), ("val", "validation")):
            ax.plot(ep, [h[key] for h in history[split]], label=label)
        ax.axhline(eps[key], color="k", ls="--", lw=1, label="epsilon")
        ax.axvline(history["best_epoch"], color="gray", ls=":", lw=1)
        ax.set(title=f"{title} constraint", yscale="log")
        ax.legend(fontsize=8)
    axs[1, 2].axis("off")
    for ax in axs.ravel()[:5]:
        ax.set_xlabel("epoch")
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def load(path):
    d = torch.load(path)
    if "Mgg" not in d:
        raise KeyError(f"{path} has no 'Mgg' key: add m_gg when you build the file")
    assert len(d["Mgg"]) == len(d["X"]), "mgg and X are not row-aligned"
    return d


# ---------------------------------------------------------------------------
# 2) Paste above main()
# ---------------------------------------------------------------------------
def wcorr(x, y, w):
    """Weighted Pearson correlation."""
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    vx = np.average((x - mx) ** 2, weights=w)
    vy = np.average((y - my) ** 2, weights=w)
    return cov / np.sqrt(vx * vy) if vx > 0 and vy > 0 else np.nan


def profile(x, y, w, edges):
    """Weighted mean of y and its error in bins of x."""
    mean = np.full(len(edges) - 1, np.nan)
    err = np.full(len(edges) - 1, np.nan)
    idx = np.digitize(x, edges) - 1
    idx[x == edges[-1]] = len(edges) - 2
    for i in range(len(edges) - 1):
        m = idx == i
        sw = w[m].sum()
        if m.sum() < 5 or sw <= 0:
            continue
        mu = np.sum(w[m] * y[m]) / sw
        var = np.sum(w[m] * (y[m] - mu) ** 2) / sw
        if var < 0 or not (y[m].min() <= mu <= y[m].max()):
            continue
        neff = sw ** 2 / np.sum(w[m] ** 2)
        mean[i], err[i] = mu, np.sqrt(var / neff)
    return mean, err


def plot_mgg_sculpting(model, X, y, w, mgg, mcol, masses, window, out_dir,
                       nx=20, ny=40):
    """Score vs m_gg on background: one figure per (mass hypothesis, DNN)."""
    os.makedirs(out_dir, exist_ok=True)
    w, mgg = torch.as_tensor(w), torch.as_tensor(mgg)
    sel = ((y == 0) & (mgg >= window[0]) & (mgg <= window[1])
           & torch.isfinite(w)).nonzero().squeeze(1)
    yv = mgg[sel].numpy().astype(float)
    wv = w[sel].numpy().astype(float)
    xe = np.linspace(0, 1, nx + 1)
    ye = np.linspace(window[0], window[1], ny + 1)
    xc = 0.5 * (xe[:-1] + xe[1:])

    for m in (masses if mcol is not None else [None]):
        xin = X[sel].clone()
        if m is not None:
            xin[:, mcol] = m          # same mass hypothesis for all background
        scores = np.asarray(B.predict(model, xin), dtype=float)
        tag = "all" if m is None else f"M{m:g}"

        for j, name in enumerate(["DNN1", "DNN2"]):
            ok = np.isfinite(scores[:, j])
            x, yy, ww = scores[ok, j], yv[ok], wv[ok]
            if len(x) == 0 or ww.sum() <= 0:
                print(f"skipping {name} {tag}: no usable background events")
                continue
            fig, ax = plt.subplots(1, 3, figsize=(19, 5))

            # 2D weighted histogram
            H, _, _ = np.histogram2d(x, yy, bins=[xe, ye], weights=ww)
            H = np.where(H > 0, H, np.nan)
            pc = ax[0].pcolormesh(xe, ye, H.T, norm=LogNorm())
            fig.colorbar(pc, ax=ax[0], label="Weighted events")
            ax[0].set(xlabel=f"{name} score", ylabel=r"$m_{\gamma\gamma}$ [GeV]",
                      title=f"{name}, {tag}: weighted Pearson r = {wcorr(x, yy, ww):.3f}")

            # profile <mgg> vs score
            mean, err = profile(x, yy, ww, xe)
            ax[1].errorbar(xc, mean, yerr=err, xerr=0.5 / nx, fmt="o", color="k")
            ax[1].axhline(np.average(yy, weights=ww), ls="--", color="red",
                          label=r"inclusive $\langle m_{\gamma\gamma}\rangle$")
            ax[1].set(xlim=(0, 1), xlabel=f"{name} score",
                      ylabel=r"$\langle m_{\gamma\gamma}\rangle$ [GeV]", title="Profile")
            ax[1].legend()

            # mgg shape in score slices
            for lo, hi in [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]:
                s = (x >= lo) & ((x < hi) if hi < 1 else (x <= hi))
                total = ww[s].sum()
                if total <= 0:
                    continue
                h, _ = np.histogram(yy[s], bins=ye, weights=ww[s])
                neff = total ** 2 / np.sum(ww[s] ** 2)
                ax[2].stairs(h / total, ye, label=f"{lo} - {hi} (neff {neff:.0f})")
            if m is not None:
                ax[2].axvline(m, color="gray", ls=":", label=f"m = {m:g} GeV")
            ax[2].set(xlabel=r"$m_{\gamma\gamma}$ [GeV]", ylabel="Fraction per bin",
                      title=r"$m_{\gamma\gamma}$ shape per score slice")
            ax[2].legend(title=f"{name} score", fontsize=8)

            fig.tight_layout()
            fig.savefig(os.path.join(out_dir, f"{name}_vs_mgg_{tag}.png"), dpi=150)
            plt.close(fig)

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bkg", default="Torch_Input/bkg_Resolved_parametric_mgg.pt")
    p.add_argument("--sig", default="Torch_Input/sig_Resolved_parametric_mgg.pt")
    p.add_argument("--mass_feature", default="mass_point", help="'none' for non-parametric")
    p.add_argument("--drop_features", nargs="*", default=[])
    p.add_argument("--mgg_range", nargs=2, type=float, default=[10.0, 70.0])
    p.add_argument("--eps_disco", type=float, default=0.03)
    p.add_argument("--eps_closure", type=float, default=0.15)
    p.add_argument("--eps_mass", type=float, default=0.01)
    p.add_argument("--max_epochs", type=int, default=800)
    p.add_argument("--patience", type=int, default=50)
    p.add_argument("--batch_size", type=int, default=4096)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--lambda_lr", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--model_ext", default="mgg_v0")
    p.add_argument("--save_epoch", type=int, default=None, help="also save the model from this epoch")
    args = p.parse_args()
    if args.save_epoch is not None and not 1 <= args.save_epoch <= args.max_epochs:
        p.error("--save_epoch must be between 1 and --max_epochs")

    B.set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model_dir = os.path.join(B.output_dir, f"double_disco_mdmm_{args.model_ext}")
    os.makedirs(model_dir, exist_ok=True)

    bkg, sig = load(args.bkg), load(args.sig)
    assert bkg["features"] == sig["features"], "signal/background feature order differs"
    all_features = list(bkg["features"])
    unknown = set(args.drop_features) - set(all_features)
    assert not unknown, f"unknown features to drop: {unknown}"
    keep = [i for i, f in enumerate(all_features) if f not in args.drop_features]
    features = [all_features[i] for i in keep]
    for f in features:
        if "mgg" in f.lower():
            print(f"WARNING: input '{f}' looks like it uses m_gg; consider --drop_features {f}")

    X = torch.cat([bkg["X"], sig["X"]]).float()[:, keep]
    y = torch.cat([torch.zeros(len(bkg["X"])), torch.ones(len(sig["X"]))])
    w = B.preprocess_weights(y, torch.cat([bkg["w"], sig["w"]]).float())
    mgg = torch.cat([torch.as_tensor(bkg["Mgg"]), torch.as_tensor(sig["Mgg"])]).float()

    mcol, masses = None, []
    if args.mass_feature.lower() != "none":
        if args.mass_feature not in features:
            raise ValueError(f"'{args.mass_feature}' not in features: {features}")
        mcol = features.index(args.mass_feature)
        nominal = torch.tensor([12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60])
        dist = (X[:, mcol][:, None] - nominal).abs()
        off = dist.min(dim=1).values
        assert off.max() <= 0.5, f"mass_point far from nominal: {X[off > 0.5, mcol][:10].tolist()}"
        X[:, mcol] = nominal[dist.argmin(dim=1)]
        masses = torch.unique(X[y == 1, mcol]).tolist()
        assert len(masses) <= 30, "mass feature should take discrete values"
        print("mass hypotheses:", masses)

    idx = B.split_indices(y.numpy(), args.seed)
    loaders = {}
    for name in ("train", "val"):
        i = idx[name]
        loaders[name] = DataLoader(
            TensorDataset(X[i], y[i], w[i], mgg[i]), batch_size=args.batch_size,
            shuffle=name == "train", drop_last=name == "train",
            generator=torch.Generator().manual_seed(args.seed))

    model = B.DoubleDisCo(X.shape[1]).to(device)
    loss_fn = MassMDMMLoss(args.eps_disco, args.eps_closure, args.eps_mass,
                           seed=args.seed).to(device)
    opt = loss_fn.make_optimizer(model.parameters(), lr=args.lr, lambda_lr=args.lambda_lr)
    gen = torch.Generator().manual_seed(args.seed)
    window = args.mgg_range
    va_i = idx["val"]

    history = {"train": [], "val": []}
    best, best_epoch, best_state, bad = float("inf"), 0, None, 0
    t0 = time.time()
    for ep in range(1, args.max_epochs + 1):
        tr = run_epoch(model, loaders["train"], loss_fn, device, mcol, masses, window, gen, opt)
        va = run_epoch(model, loaders["val"], loss_fn, device, mcol, masses, window, gen)
        va.update(B.evaluate_constraints(model, X[va_i], y[va_i], w[va_i]))
        tab = mass_table(model, X[va_i], y[va_i], w[va_i], mgg[va_i], mcol, masses, window)
        va["mass1"], va["mass2"] = (float(v) for v in tab.mean(axis=0))
        history["train"].append(tr)
        history["val"].append(va)
        print(f"epoch {ep:3d} | val bce {va['bce']:.4f} disco {va['disco']:.5f} "
              f"clos {va['closure']:.4f} mgg1 {va['mass1']:.5f} mgg2 {va['mass2']:.5f} | "
              f"lam_mgg {tr['lam_mass1']:.3g} {tr['lam_mass2']:.3g}"
              f" | train mgg1 {tr['mass1']:.5f} mgg2 {tr['mass2']:.5f}")

        value = loss_fn.monitor_value(va)
        if ep == args.save_epoch:
            torch.save({"state_dict": copy.deepcopy(model.state_dict()), "features": features,
                        "n_features": X.shape[1], "epoch": ep},
                       os.path.join(model_dir, f"double_disco_epoch{ep}.pt"))
            print(f"saved forced checkpoint at epoch {ep}")
        if value < best - 1e-4:
            best, best_epoch, bad = value, ep, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save({"state_dict": best_state, "features": features,
                        "n_features": X.shape[1], "best_epoch": ep},
                       os.path.join(model_dir, "double_disco.pt"))
        else:
            bad += 1
            # if bad >= args.patience and ep >= 30:
            if bad >= args.patience and ep >= max(30, args.save_epoch or 0):
                break

    model.load_state_dict(best_state)
    history["best_epoch"] = best_epoch
    if best >= 1e3:
        print("WARNING: no epoch satisfied all constraints; saved the least violating one")

    preds = {k: B.predict(model, X[i]) for k, i in idx.items()}
    ys = {k: y[i].numpy() for k, i in idx.items()}
    ws = {k: w[i].numpy() for k, i in idx.items()}
    plot_losses(history, os.path.join(model_dir, "loss_curves.png"))
    plot_multipliers(history, os.path.join(model_dir, "multipliers.png"), loss_fn.eps)
    B.plot_roc(preds, ys, ws, os.path.join(model_dir, "roc.png"))
    B.plot_dnn_plane(preds["test"], ys["test"], ws["test"],
                     os.path.join(model_dir, "dnn1_dnn2_plane.png"))
    B.plot_closure_scan(preds["test"], ys["test"], ws["test"], grid=np.linspace(0.1, 0.9, 10),
                        path=os.path.join(model_dir, "closure_scan.png"))

    te = idx["test"]
    w_raw = torch.cat([bkg["w"], sig["w"]]).float()   # weights before preprocessing
    plot_mgg_sculpting(model, X, y, w_raw, mgg, mcol, masses, window,
                    os.path.join(model_dir, "mgg_plots"))

    tab = mass_table(model, X[te], y[te], w[te], mgg[te], mcol, masses, window)
    print("test dCorr^2 with mgg (DNN1, DNN2):")
    for m, row in zip(masses if mcol is not None else ["all"], tab):
        print(f"  mass {m}: {row[0]:.5f} {row[1]:.5f}")
    for j, name in enumerate(["DNN1", "DNN2"]):
        print(f"{name} test AUC: {B.weighted_roc(ys['test'], preds['test'][:, j], ws['test'])[2]:.4f}")

    hp = dict(method="mdmm", seed=args.seed, b_low=0.1, b_high=0.9, closure_kw=None,
              eps_disco=args.eps_disco, eps_closure=args.eps_closure, eps_mass=args.eps_mass,
              damping_disco=5.0, damping_closure=5.0, scale_disco=None, scale_closure=None,
              lr=args.lr, lambda_lr=args.lambda_lr, batch_size=args.batch_size)
    data = {"y": y, "w": w, "idx": idx, "hparams": hp, "device": str(device)}
    B.dump_run_info(os.path.join(model_dir, "run_info.txt"), args, features, model, history,
                    data, {"bkg file": args.bkg, "sig file": args.sig},
                    train_seconds=time.time() - t0)
    if args.save_epoch is not None:
        ck = torch.load(os.path.join(model_dir, f"double_disco_epoch{args.save_epoch}.pt"),
                        map_location=device)
        model.load_state_dict(ck["state_dict"])
        plot_mgg_sculpting(model, X, y, w_raw, mgg, mcol, masses, window,
                            os.path.join(model_dir, f"mgg_plots_epoch{args.save_epoch}"))
        s = B.predict(model, X[te])
        for j, name in enumerate(["DNN1", "DNN2"]):
            auc = B.weighted_roc(ys["test"], s[:, j], ws["test"])[2]
            print(f"epoch {args.save_epoch}: {name} test AUC {auc:.4f}")

if __name__ == "__main__":
    main()