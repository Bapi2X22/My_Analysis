"""
Standalone: blinded ABCD plane, data m_gg shapes in B, C, D, unbinned fit of D,
and propagation to A with N_A = N_B*N_C/N_D (assumes shape(A) = shape(D)).

Reads the scored parquet files and summary_all_masses.csv of the inference script.
By default region A is blinded: its data events are dropped right after loading.
  --unblind yield   only the number of events in A (no A m_gg information)
  --unblind shape   only the A m_gg shape, scaled to the predicted yield
  --unblind both    yield and shape (same as a bare --unblind)
The cuts, the yield prediction and the D fit never use region A.

  python fit_D_predict_A.py                  # all masses
  python fit_D_predict_A.py --masses 35 40
  python fit_D_predict_A.py --masses 35 --unblind yield
"""
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle
from scipy.optimize import minimize
from scipy.special import comb, expit
from scipy.stats import chi2 as chi2_dist
import shutil

SRC_DIR = "/eos/user/b/bbapi/www/Analysis_plots/"
BASE = "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/DisCo_DNN/Scored_parquets_test"
RUN = "/eos/user/b/bbapi/www/Analysis_plots/DisCO_DNN_full_d0p01_c0p12_m0p015_bs12288_v3_test/"
SUMMARY = RUN + "DNN_plots_param/summary_all_masses.csv"
OUTDIR = RUN + "DNN_plots_param/fitD/"

trapz = getattr(np, "trapezoid", None) or np.trapz
LO, HI = 10.0, 70.0
NBINS = 30                        # plot binning
NTOYS = 200                       # bootstrap toys for the fit uncertainty
GRID = np.linspace(LO, HI, 2401)
U = (GRID - LO) / (HI - LO)


def make_web_dir(d):
    """Create d and copy index.php and res/ into it so it is browsable."""
    os.makedirs(d, exist_ok=True)
    index, res = os.path.join(SRC_DIR, "index.php"), os.path.join(SRC_DIR, "res")
    if os.path.isfile(index):
        shutil.copy(index, d)
    if os.path.isdir(res):
        shutil.copytree(res, os.path.join(d, "res"), dirs_exist_ok=True)

# ---------------- shape models: (unnormalised f on GRID, start, bounds) ----------------
def exp2(p):
    f, k1, k2 = p
    a, b = np.exp(-k1 * (GRID - LO)), np.exp(-k2 * (GRID - LO))
    return f * a / trapz(a, GRID) + (1 - f) * b / trapz(b, GRID)


def bernstein(n):
    basis = np.array([comb(n, i) * U ** i * (1 - U) ** (n - i) for i in range(n + 1)])
    return lambda p: np.concatenate([[1.0], p]) @ basis


def turnon_exp(p):
    x0, s, k = p
    return expit((GRID - x0) / s) * np.exp(-k * (GRID - LO))


def turnon_pow(p):
    x0, s, a = p
    return expit((GRID - x0) / s) * (GRID / LO) ** (-a)


MODELS = {
    "exp2": (exp2, [0.5, 0.05, 0.2], [(0, 1), (-0.5, 1), (-0.5, 1)]),
    "turnon_exp": (turnon_exp, [18, 3, 0.05], [(5, 50), (0.3, 20), (-0.2, 1)]),
    "turnon_pow": (turnon_pow, [18, 3, 1.5], [(5, 50), (0.3, 20), (-2, 10)]),
}
for n in (3, 4, 5, 6):
    MODELS[f"bern{n}"] = (bernstein(n), [1.0] * n, [(0, 100)] * n)


def pdf(name, p):
    f = MODELS[name][0](p)
    return f / trapz(f, GRID)


def fit(name, x, starts=None):
    """Unbinned maximum likelihood fit."""
    _, p0, bounds = MODELS[name]
    if starts is None:
        rng = np.random.default_rng(1)
        starts = [p0] + [np.clip(np.array(p0) * rng.uniform(0.3, 2.0, len(p0)),
                                 *np.array(bounds).T) for _ in range(4)]
    # events are put on the fine grid once: fast, and unbinned for all practical purposes
    idx = np.rint((x - LO) / (HI - LO) * (len(GRID) - 1)).astype(int)
    counts = np.bincount(idx, minlength=len(GRID))
    used = counts > 0

    def nll(p):
        v = pdf(name, p)[used]
        return -np.sum(counts[used] * np.log(np.clip(v, 1e-300, None))) / len(x)

    best = min((minimize(nll, s, method="L-BFGS-B", bounds=bounds,
                         options={"ftol": 1e-12}) for s in starts), key=lambda r: r.fun)
    return best.x, best.fun * len(x), best.success


def bin_probs(name, p, edges):
    v = pdf(name, p)
    cdf = np.concatenate([[0], np.cumsum(0.5 * (v[1:] + v[:-1]) * np.diff(GRID))])
    return np.diff(np.interp(edges, GRID, cdf))


def goodness(name, p, x, nfit=None):
    """nfit: number of parameters fitted to x (default: all of the model's)."""
    """Pearson chi2 with bins merged until each expects >= 10 events."""
    edges = np.linspace(LO, HI, 61)
    o = np.histogram(x, edges)[0]
    e = len(x) * bin_probs(name, p, edges)
    mo, me, so, se = [], [], 0.0, 0.0
    for oi, ei in zip(o, e):
        so, se = so + oi, se + ei
        if se >= 10:
            mo.append(so), me.append(se)
            so = se = 0.0
    if me:
        mo[-1] += so
        me[-1] += se
    mo, me = np.array(mo), np.array(me)
    c2 = float(((mo - me) ** 2 / me).sum())
    nfit = len(MODELS[name][1]) if nfit is None else nfit
    ndf = max(len(mo) - 1 - nfit, 1)
    return c2, ndf, float(chi2_dist.sf(c2, ndf))


def fit_all(x):
    rows, pars = [], {}
    for name in MODELS:
        p, nll, ok = fit(name, x)
        c2, ndf, pval = goodness(name, p, x)
        pars[name] = p
        rows.append({"model": name, "AIC": 2 * len(p) + 2 * nll, "chi2": c2, "ndf": ndf,
                     "pvalue": pval, "converged": ok})
    t = pd.DataFrame(rows)
    good = t[t["pvalue"] > 0.05]
    if len(good):
        best = good.loc[good["AIC"].idxmin(), "model"]
    else:
        best = t.loc[(t["chi2"] / t["ndf"]).idxmin(), "model"]
        print("  WARNING: no model has p > 0.05, check the D fit by eye")
    return best, pars, t


# ---------------- plots ----------------
def save(fig, name):
    fig.savefig(name + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(name + ".pdf", bbox_inches="tight")
    plt.close(fig)


def plot_plane(d, t1, t2, N, NA, eNA, mass, out, NA_obs=None):
    """NA_obs is None when blinded; d then contains B, C, D only."""
    fig, ax = plt.subplots(figsize=(7, 6))
    h, xe, ye = np.histogram2d(d["DNN1"], d["DNN2"], bins=50, range=[[0, 1], [0, 1]])
    pc = ax.pcolormesh(xe, ye, np.ma.masked_equal(h, 0).T, norm=LogNorm())
    fig.colorbar(pc, ax=ax, label="data events")
    if NA_obs is None:
        ax.add_patch(Rectangle((t1, t2), 1 - t1, 1 - t2, fc="lightgray", ec="k",
                               hatch="//", zorder=3))
    ax.axvline(t1, color="r", ls="--")
    ax.axhline(t2, color="r", ls="--")
    box = dict(facecolor="white", alpha=0.8, lw=0)
    pos = {"A": ((1 + t1) / 2, (1 + t2) / 2), "B": ((1 + t1) / 2, t2 / 2),
           "C": (t1 / 2, (1 + t2) / 2), "D": (t1 / 2, t2 / 2)}
    head = "A blinded" if NA_obs is None else f"A obs. {NA_obs}"
    text = {"A": f"{head}\npred. {NA:.1f} $\\pm$ {eNA:.1f}",
            **{r: f"{r}\n{N[r]}" for r in "BCD"}}
    for r, (x, y) in pos.items():
        ax.text(x, y, text[r], ha="center", va="center", bbox=box, zorder=4)
    ax.set_xlabel("DNN1 score")
    ax.set_ylabel("DNN2 score")
    ax.set_title(f"Data, $m_A$ = {mass} GeV, {LO:g} < $m_{{\\gamma\\gamma}}$ < {HI:g} GeV")
    save(fig, out + ("plane_blinded" if NA_obs is None else "plane_unblinded"))


def plot_shapes(xs, mass, out, hide_nA=None):
    """hide_nA: predicted yield; used for A labels/errors so its count is not shown."""
    edges = np.linspace(LO, HI, NBINS + 1)
    c = 0.5 * (edges[1:] + edges[:-1])
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(8, 8), sharex=True,
                                 gridspec_kw={"height_ratios": [3, 1]})
    h = {r: np.histogram(xs[r], edges)[0].astype(float) for r in xs}
    nD = h["D"] / h["D"].sum()
    colors = {"A": "tab:red", "B": "tab:blue", "C": "tab:green", "D": "k"}
    for r, col in colors.items():
        if r not in h or h[r].sum() == 0:
            continue
        n = h[r] / h[r].sum()
        hidden = r == "A" and hide_nA is not None
        ntot = hide_nA if hidden else h[r].sum()
        e = np.sqrt(n / ntot)
        label = f"data {r}" if hidden else f"data {r} ({len(xs[r])})"
        ax.errorbar(c, n, yerr=e, fmt="o", ms=4, color=col, label=label)
        if r != "D":
            ok = nD > 0
            ratio = n[ok] / nD[ok]
            rel = np.sqrt(1 / np.maximum(n[ok] * ntot, 1) + 1 / h["D"][ok])
            rx.errorbar(c[ok], ratio, yerr=ratio * rel, fmt="o", ms=4, color=col)
    ax.set_ylabel("Unit area")
    ax.set_title(f"$m_A$ = {mass} GeV")
    ax.legend()
    rx.axhline(1, color="gray", ls="--")
    rx.set_ylim(0, 2)
    rx.set_ylabel("X / D")
    rx.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]")
    save(fig, out + ("shapes_ABCD" if "A" in xs else "shapes_BCD"))


def plot_curve(x, curve, band, label, title, name, scale_to=None):
    """x: data to overlay (None for a blinded region A).
    scale_to: normalise the data to this yield (shape-only unblinding)."""
    edges = np.linspace(LO, HI, NBINS + 1)
    c = 0.5 * (edges[1:] + edges[:-1])
    w = edges[1] - edges[0]
    fig, ax = plt.subplots(figsize=(8, 6))
    if x is not None:
        h = np.histogram(x, edges)[0]
        lab = "data"
        if scale_to is not None and h.sum() > 0:
            h = h * scale_to / h.sum()
            lab = "data (scaled to predicted yield)"
        ax.errorbar(c, h, yerr=np.sqrt(h), fmt="ko", ms=4, label=lab)
    ax.fill_between(GRID, (curve - band) * w, (curve + band) * w, color="tab:red", alpha=0.3)
    ax.plot(GRID, curve * w, color="tab:red", label=label)
    ax.set_xlim(LO, HI)
    ax.set_ylim(bottom=0)
    ax.set_xlabel("$m_{\\gamma\\gamma}$ [GeV]")
    ax.set_ylabel(f"Events / {w:g} GeV")
    ax.set_title(title)
    ax.legend()
    save(fig, name)


# ---------------- one mass point ----------------
def run(mass, t1, t2, data, out, unblind=None):
    show_yield, show_shape = unblind in ("yield", "both"), unblind in ("shape", "both")
    os.makedirs(out, exist_ok=True)
    s1, s2 = data["DNN1"].to_numpy(), data["DNN2"].to_numpy()
    m = data["CMS_hgg_mass"].to_numpy(float)
    ok = np.isfinite(s1) & np.isfinite(s2) & (m >= LO) & (m < HI)
    if not unblind:
        ok &= ~((s1 >= t1) & (s2 >= t2))             # BLINDING: region A removed here
    d = data[ok]
    s1, s2, m = s1[ok], s2[ok], m[ok]
    sel = {"B": (s1 >= t1) & (s2 < t2), "C": (s1 < t1) & (s2 >= t2),
           "D": (s1 < t1) & (s2 < t2)}
    xs = {r: m[k] for r, k in sel.items()}
    N = {r: len(x) for r, x in xs.items()}
    xA = m[(s1 >= t1) & (s2 >= t2)] if unblind else None
    if unblind and len(xA) == 0:
        print("  WARNING: no data events in A. Check that the scored parquet still "
              "contains region A.")
    if min(N.values()) == 0:
        print(f"  empty control region {N}, skipped")
        return None

    NA = N["B"] * N["C"] / N["D"]
    eNA = NA * np.sqrt(sum(1 / n for n in N.values()))

    best, pars, table = fit_all(xs["D"])
    table.to_csv(out + "fit_models_D.csv", index=False)
    print(table.to_string(index=False))
    shape = pdf(best, pars[best])

    # bootstrap of D for the fit uncertainty
    rng = np.random.default_rng(2)
    toys = np.array([pdf(best, fit(best, rng.choice(xs["D"], rng.poisson(N["D"])),
                                   starts=[pars[best]])[0]) for _ in range(NTOYS)])
    shape_err = toys.std(axis=0)

    A = NA * shape
    eA_shape = NA * shape_err
    eA_tot = np.hypot(eA_shape, eNA * shape)

    # spread between the other acceptable functions
    alt = table[(table["pvalue"] > 0.05) & (table["model"] != best)]["model"]
    syst = np.zeros_like(GRID)
    for name in alt:
        syst = np.maximum(syst, np.abs(NA * pdf(name, pars[name]) - A))

    NA_obs = len(xA) if show_yield else None
    plot_plane(d, t1, t2, N, NA, eNA, mass, out, NA_obs)
    plot_shapes({**xs, "A": xA} if show_shape else xs, mass, out,
                hide_nA=None if show_yield else NA)
    plot_curve(xs["D"], N["D"] * shape, N["D"] * shape_err, f"fit: {best}",
               f"Region D, $m_A$ = {mass} GeV", out + "fit_D")
    label_A = f"prediction, N = {NA:.1f} $\\pm$ {eNA:.1f}"
    if show_yield:
        label_A += f", observed {NA_obs}"
    status = f"unblinded: {unblind}" if unblind else "blinded"
    plot_curve(xA if show_shape else None, A, eA_tot, label_A,
               f"Region A ({status}), $m_A$ = {mass} GeV",
               out + ("observed_vs_predicted_A" if unblind else "predicted_A"),
               scale_to=NA if unblind == "shape" else None)

    edges = np.linspace(LO, HI, NBINS + 1)
    pred = NA * bin_probs(best, pars[best], edges)
    table_A = pd.DataFrame({"lo": edges[:-1], "hi": edges[1:], "pred_A": pred,
                  "err_total": np.interp(0.5 * (edges[1:] + edges[:-1]), GRID, eA_tot)
                  * (edges[1] - edges[0]),
                  "func_syst": np.interp(0.5 * (edges[1:] + edges[:-1]), GRID, syst)
                  * (edges[1] - edges[0])})
    observed = {}
    if show_shape:
        h = np.histogram(xA, edges)[0]
        if show_yield:
            table_A["obs_A"] = h
        else:
            table_A["obs_A_unit_area"] = h / max(h.sum(), 1)
        if len(xA):
            observed["shape_pvalue"] = goodness(best, pars[best], xA, nfit=0)[2]
            print(f"  A shape p-value {observed['shape_pvalue']:.3g}")
    if show_yield:
        pull = (NA_obs - NA) / np.sqrt(NA + eNA ** 2)
        observed.update(N_A_obs=NA_obs, yield_pull=pull)
        print(f"  A observed {NA_obs}, predicted {NA:.1f} +- {eNA:.1f}, pull {pull:+.2f}")
    table_A.to_csv(out + "predicted_A.csv", index=False)

    return {**observed, "mass": mass, "CUT1": t1, "CUT2": t2, "N_B": N["B"], "N_C": N["C"],
            "N_D": N["D"], "N_A_pred": NA, "N_A_err": eNA, "model": best,
            **{f"par{i}": v for i, v in enumerate(pars[best])}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--masses", type=int, nargs="*")
    ap.add_argument("--parquet-dir", default=BASE)
    ap.add_argument("--summary", default=SUMMARY)
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--unblind", nargs="?", const="both", choices=["yield", "shape", "both"],
                    help="what to reveal in region A (bare flag = both)")
    args = ap.parse_args()
    if args.outdir is None:
        # separate folder, so blinded and unblinded results never mix
        args.outdir = RUN + "DNN_plots_param/" + (f"fitD_unblinded_{args.unblind}/" if args.unblind else "fitD/")

    cuts = pd.read_csv(args.summary).dropna(subset=["CUT1", "CUT2"])
    results = []
    make_web_dir(args.outdir)
    for _, row in cuts.iterrows():
        mass = int(row["mass"])
        if args.masses and mass not in args.masses:
            continue
        print(f"\n=== m_A = {mass} GeV, cuts {row.CUT1:.2f}/{row.CUT2:.2f} ===")
        data = pd.read_parquet(f"{args.parquet_dir}/data_scored_DNN_M{mass}.parquet",
                               columns=["DNN1", "DNN2", "CMS_hgg_mass"])
        make_web_dir(os.path.join(args.outdir, f"M{mass}", ""))
        r = run(mass, float(row.CUT1), float(row.CUT2), data,
                os.path.join(args.outdir, f"M{mass}", ""), args.unblind)
        if r:
            results.append(r)
    os.makedirs(args.outdir, exist_ok=True)
    pd.DataFrame(results).to_csv(os.path.join(args.outdir, "fitD_summary.csv"), index=False)


if __name__ == "__main__":
    main()