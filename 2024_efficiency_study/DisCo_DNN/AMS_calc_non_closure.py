#!/usr/bin/env python3
"""
2D (Double-DisCo) cut optimisation using AMS.

Signal region A : DNN1 >= c1  AND  DNN2 >= c2
Control regions : B = (DNN1 >= c1, DNN2 <  c2)
                  C = (DNN1 <  c1, DNN2 >= c2)
                  D = (DNN1 <  c1, DNN2 <  c2)
ABCD estimate   : N_A(pred) = N_B * N_C / N_D

A (c1, c2) point is allowed only if
    signal efficiency in A         >= --min-sig-eff        (default 0.75)
    max signal contamination in
    B, C, D                        <= --max-contamination  (default 0.10)
    background in A (10-70 GeV)    >= --min-background

Among allowed points the one with the highest AMS (computed in the
mass window, with MC background in A) is chosen.

Definitions (edit if your analysis uses different ones):
  * signal efficiency  = S_A(window) / S_total(window, before any DNN cut)
  * contamination      = S_R / B_R  (--contam-def s_over_b)  or
                         S_R / (S_R + B_R) (--contam-def s_over_sb),
                         evaluated per control region R in the mass window,
                         the largest of B, C, D is constrained.

The scan is done with 2D histograms + cumulative sums, so a 100x100 grid
costs the same as one histogram fill per mass point.
"""

import os
import re
import glob
import argparse

import numpy as np
import awkward as ak
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from tqdm import tqdm

# ============================================================
# CONSTANTS
# ============================================================

MASS_RANGE = (10.0, 70.0)          # full m_gg range used for --min-background
MASS_BRANCH = "CMS_hgg_mass"
WEIGHT_BRANCH = "w_phys"           # already xsec x lumi (data not used)

# ROOT colour (name, offset) cycle for the background groups found in the files
GROUP_COLORS = [("kGreen", 2), ("kBlue", 1), ("kRed", 1), ("kOrange", 7),
                ("kMagenta", 1), ("kCyan", 2), ("kGray", 1)]


# ============================================================
# AMS (vectorised)
# ============================================================

def ams_vec(s, b):
    s = np.asarray(s, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = (s > 0) & (b > 0)
    out = np.zeros_like(s)
    sv, bv = s[ok], b[ok]
    out[ok] = np.sqrt(2.0 * ((sv + bv) * np.log1p(sv / bv) - sv))
    return out


# ============================================================
# Input reading
# ============================================================

def read_windows(fname):
    windows = {}
    with open(fname) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.search(r"M=(\d+)", line)
            if m is None:
                print(f"Skipping line: {line}")
                continue
            pieces = line.split()
            mass = int(m.group(1))
            # columns from the end: ... 2SigmaLow 2SigmaHigh SigmaEff
            low = float(pieces[-3])
            high = float(pieces[-2])
            if high <= low:
                print(f"WARNING: M={mass} has an empty window [{low}, {high}]")
            windows[mass] = (low, high)
    return windows


def discover_masses(input_dir, sig_pattern, bkg_pattern):
    """Masses for which both the signal and the background file exist."""
    rx = re.compile(re.escape(sig_pattern).replace(r"\{mass\}", r"(\d+)") + "$")
    masses = []
    for f in sorted(glob.glob(os.path.join(input_dir, sig_pattern.format(mass="*")))):
        m = rx.match(os.path.basename(f))
        if m is None:
            continue
        mass = int(m.group(1))
        if os.path.exists(os.path.join(input_dir, bkg_pattern.format(mass=mass))):
            masses.append(mass)
    return sorted(masses)


def read_scored(fname, region=None, is_bkg=False):
    """Read one *_scored_DNN_M*.parquet into plain numpy arrays."""
    print(f"Loading {fname}")
    arr = ak.from_parquet(fname)

    n = len(arr)
    keep = np.ones(n, dtype=bool)

    if "region" in arr.fields:
        reg = np.array([str(x) for x in ak.to_list(arr["region"])])
        vals, cnt = np.unique(reg, return_counts=True)
        print("   region counts:", dict(zip(vals, cnt)))
        if region is not None:
            keep = reg == str(region)
            print(f"   keeping region == {region}: {keep.sum()} / {n} events")
    elif region is not None:
        print("   WARNING: no 'region' column, --region ignored")

    out = {
        "mass": ak.to_numpy(arr[MASS_BRANCH])[keep],
        "d1": ak.to_numpy(arr["DNN1"])[keep],
        "d2": ak.to_numpy(arr["DNN2"])[keep],
        "w": ak.to_numpy(arr[WEIGHT_BRANCH])[keep],
    }

    if is_bkg:
        proc = np.array([str(x) for x in ak.to_list(arr["process"])])[keep]
        out["group"] = np.array([str(x) for x in ak.to_list(arr["group"])])[keep]

        # |w| rescaled per process so that the signed yield is preserved
        w_abs = np.abs(out["w"]).astype(float)
        for p in np.unique(proc):
            m = proc == p
            sw, sa = out["w"][m].sum(), w_abs[m].sum()
            scale = sw / sa if sa > 0 else 1.0
            w_abs[m] *= scale
            print(f"   {p:25s} scale = {scale:.6f} "
                  f"neg_frac = {np.mean(out['w'][m] < 0):.4f}")
        out["w_abs"] = w_abs
    return out


# ============================================================
# ============================================================
# 2D tail sums and ABCD regions
# ============================================================

def hist2d(d1, d2, w, edges):
    H, _, _ = np.histogram2d(
        np.clip(d1, 0.0, 1.0), np.clip(d2, 0.0, 1.0),
        bins=[edges, edges], weights=w,
    )
    return H


def tail2d(H):
    """T[i, j] = sum of H[i':, j':] for i' >= i, j' >= j."""
    return H[::-1, ::-1].cumsum(0).cumsum(1)[::-1, ::-1]


def abcd_regions(H):
    """Yields in A, B, C, D for every (c1_i, c2_j) cut pair."""
    T = tail2d(H)
    r = T[:, 0][:, None]     # d1 >= c1_i (any d2)
    c = T[0, :][None, :]     # d2 >= c2_j (any d1)
    tot = T[0, 0]
    A = T
    B = r - T                # d1 pass, d2 fail
    C = c - T                # d1 fail, d2 pass
    D = tot - r - c + T      # both fail
    return A, B, C, D

def abcd_cuts(H):
    """ABCD yields for the cut candidates only.
    H has an underflow bin [0, 0.5) on both axes, so B, C and D are the full
    complementary regions. Dropping index 0 leaves one entry per cut in
    edges[:-1] (0.50, 0.505, ...), so the result is (nbins, nbins)."""
    return [x[1:, 1:] for x in abcd_regions(H)]

def contamination(s, b, definition):
    s = np.asarray(s)
    b = np.asarray(b)
    if definition == "s_over_b":
        den = b
    else:
        den = s + b
    out = np.zeros_like(s, dtype=float)
    np.divide(s, den, out=out, where=den > 0)
    out[(den <= 0) & (s > 0)] = np.inf
    return out


# ============================================================
# ROOT mass plot with the 2D selection
# ============================================================

def make_mass_histogram_root(sig, bkg, masspoint, c1, c2, low, high, output_dir):
    import ROOT
    ROOT.gROOT.SetBatch(True)

    SIGNAL_SCALE = 0.1  # Change it to other value if you want to scale the signal in the plot
    NBINS, XMIN, XMAX = 60, 10, 70

    groups = list(dict.fromkeys(bkg["group"]))
    sel_b = (bkg["d1"] >= c1) & (bkg["d2"] >= c2)
    sel_s = (sig["d1"] >= c1) & (sig["d2"] >= c2)

    for use_abs_weights in [False, True]:
        tag = "absScaled" if use_abs_weights else "nominal"
        uid = f"M{masspoint}_{tag}"
        wkey = "w_abs" if use_abs_weights else "w"

        stack = ROOT.THStack(f"stack_{uid}", ";m_{#gamma#gamma} (GeV);Expected Events")
        legend = ROOT.TLegend(0.63, 0.52, 0.89, 0.89)
        legend.SetBorderSize(0)
        legend.SetFillStyle(0)

        for i, g in enumerate(groups):
            cname, off = GROUP_COLORS[i % len(GROUP_COLORS)]
            gh = ROOT.TH1D(f"bkg_{uid}_{i}", "", NBINS, XMIN, XMAX)
            gh.Sumw2()
            gh.SetFillColor(getattr(ROOT, cname) + off)
            gh.SetLineColor(ROOT.kBlack)
            m = sel_b & (bkg["group"] == g)
            if m.any():
                gh.FillN(int(m.sum()),
                         np.ascontiguousarray(bkg["mass"][m], dtype="float64"),
                         np.ascontiguousarray(bkg[wkey][m], dtype="float64"))
            stack.Add(gh)
            legend.AddEntry(gh, f"{g} ({gh.Integral():.1f})", "f")

        hsig = ROOT.TH1D(f"signal_{uid}", "", NBINS, XMIN, XMAX)
        if sel_s.any():
            hsig.FillN(int(sel_s.sum()),
                       np.ascontiguousarray(sig["mass"][sel_s], dtype="float64"),
                       np.ascontiguousarray(sig["w"][sel_s] * SIGNAL_SCALE, dtype="float64"))
        hsig.SetLineColor(ROOT.kRed + 1)
        hsig.SetLineWidth(3)
        hsig.SetFillStyle(0)
        legend.AddEntry(hsig, f"Signal #times {SIGNAL_SCALE:g} ({hsig.Integral():.1f})", "l")

        c = ROOT.TCanvas(f"c_{uid}", "", 900, 700)
        stack.Draw("HIST")
        ymax = max(stack.GetStack().Last().GetMaximum(), hsig.GetMaximum()) * 1.5
        stack.SetMaximum(ymax)

        box = ROOT.TBox(low, 0, high, ymax)
        box.SetFillColorAlpha(ROOT.kRed, 0.15)
        box.SetLineColor(ROOT.kRed)
        box.Draw()

        stack.Draw("HIST SAME")
        hsig.Draw("HIST SAME")
        legend.Draw()

        latex = ROOT.TLatex()
        latex.SetNDC()
        latex.SetTextSize(0.04)
        latex.DrawLatex(0.16, 0.92, "#bf{CMS} Preliminary")
        latex.DrawLatex(0.60, 0.92, "13.6 TeV")
        latex.DrawLatex(0.18, 0.84, f"m_{{A}} = {masspoint} GeV")
        latex.DrawLatex(0.18, 0.79, f"DNN1 #geq {c1:.2f}, DNN2 #geq {c2:.2f}")
        if use_abs_weights:
            latex.DrawLatex(0.18, 0.74, "Absolute weights (rescaled)")

        for scale in ["linear", "log"]:
            if scale == "log":
                c.SetLogy()
                stack.SetMinimum(1e-3)
            for ext in ["pdf", "png"]:
                c.SaveAs(os.path.join(
                    output_dir,
                    f"M{masspoint}_DNN1_{c1:.2f}_DNN2_{c2:.2f}_{tag}_{scale}.{ext}"))
        c.Close()


from matplotlib.colors import LogNorm


def plot_dnn_plane(sig, bkg, masspoint, c1, c2, low, high, output_dir,
                   floor=0.5, nbins=50, tag=""):
    """DNN1 vs DNN2 plane (background | signal) in the mass window, with the cuts."""
    win_s = (sig["mass"] >= low) & (sig["mass"] <= high)
    win_b = (bkg["mass"] >= low) & (bkg["mass"] <= high)

    panels = [
        ("Background (MC)", bkg["d1"][win_b], bkg["d2"][win_b], bkg["w_abs"][win_b]),
        (f"Signal $m_A$ = {masspoint} GeV", sig["d1"][win_s], sig["d2"][win_s], sig["w"][win_s]),
    ]

    fig, axs = plt.subplots(1, 2, figsize=(11, 4.8), sharex=True, sharey=True)
    for ax, (title, x, y, w) in zip(axs, panels):
        h, xe, ye = np.histogram2d(np.clip(x, 0, 1), np.clip(y, 0, 1), bins=nbins,
                                   range=[[0, 1], [0, 1]], weights=w)
        h = np.ma.masked_less_equal(h, 0)
        pc = ax.pcolormesh(xe, ye, h.T, norm=LogNorm(), cmap="viridis")
        fig.colorbar(pc, ax=ax, label="weighted events")

        # lowest allowed cut value and the chosen cuts
        ax.axvline(floor, color="gray", ls=":", lw=1)
        ax.axhline(floor, color="gray", ls=":", lw=1)
        ax.axvline(c1, color="r", ls="--", lw=1.5)
        ax.axhline(c2, color="r", ls="--", lw=1.5)

        # region labels, placed in the middle of each quadrant
        pos = {"A": ((c1 + 1) / 2, (c2 + 1) / 2), "B": ((c1 + 1) / 2, c2 / 2),
               "C": (c1 / 2, (c2 + 1) / 2),       "D": (c1 / 2, c2 / 2)}
        for r, (px, py) in pos.items():
            ax.text(px, py, r, color="w", ha="center", va="center", fontsize=16,
                    fontweight="bold", bbox=dict(facecolor="k", alpha=0.35, lw=0))

        ax.set_title(title)
        ax.set_xlabel("DNN1 score")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    axs[0].set_ylabel("DNN2 score")
    fig.suptitle(f"M={masspoint} GeV, window [{low:.2f}, {high:.2f}] GeV, "
                 f"cuts DNN1 $\\geq$ {c1:.3f}, DNN2 $\\geq$ {c2:.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"mass{masspoint}_DNN_plane{tag}.png"), dpi=200)
    plt.close(fig)

# ============================================================
# Scan one signal mass point
# ============================================================

def scan_masspoint(masspoint, sig, bkg, window, output_dir, nbins,
                   min_sig_eff, max_contam, contam_def, min_background,
                   plot_mode, use_closure=True, closure_start=0.20,
                   closure_step=0.05, max_nonclosure=0.50, contam_regions="BCD"):
    """Selection (closure, efficiency, contamination, raw counts): FULL range,
    rescaled |w| for background. AMS: signal window only."""
    low, high = window
    bw = bkg["w_abs"]      # |w|, rescaled per process in read_scored
    print(f"\nMass point {masspoint}, window [{low:.3f}, {high:.3f}]")

    # same per-mass settings as the inference script
    min_raw = 200 if masspoint <= 20 else 1000
    if min_sig_eff is None:
        min_sig_eff = 0.2 if masspoint < 20 else 0.4 if masspoint == 20 else 0.7

    step = 1.0 / nbins
    cuts = np.arange(0.50, 0.95 + step / 2, step)      # same grid as inference for step=0.05
    n = len(cuts)

    def regions(d, c1, c2):
        ok = np.isfinite(d["d1"]) & np.isfinite(d["d2"])
        p1, p2 = d["d1"] >= c1, d["d2"] >= c2
        return {"A": ok & p1 & p2, "B": ok & p1 & ~p2,
                "C": ok & ~p1 & p2, "D": ok & ~p1 & ~p2}

    win_s = (sig["mass"] >= low) & (sig["mass"] <= high)
    win_b = (bkg["mass"] >= low) & (bkg["mass"] <= high)
    plot_b = (bkg["mass"] >= MASS_RANGE[0]) & (bkg["mass"] <= MASS_RANGE[1])

    keys = ["signal", "background", "sig_eff", "sig_eff_window", "max_contam",
            "bkg_A_full", "bkg_B", "bkg_C", "bkg_D", "bkg_ABCD_pred",
            "nonclosure", "nB", "nC", "nD", "AMS"]
    g = {k: np.full((n, n), np.nan) for k in keys}
    valid = np.zeros((n, n), dtype=bool)

    for i, c1 in enumerate(cuts):
        for j, c2 in enumerate(cuts):
            rs, rb = regions(sig, c1, c2), regions(bkg, c1, c2)
            S = {r: sig["w"][m].sum(dtype=float) for r, m in rs.items()}
            B = {r: bw[m].sum(dtype=float) for r, m in rb.items()}   # |w|
            nraw = {r: int(rb[r].sum()) for r in "BCD"}

            # full range: efficiency, contamination, closure
            s_all = sum(S.values())
            eff = S["A"] / s_all if s_all > 0 else np.nan
            cont = max(float(contamination(S[r], B[r], contam_def)) for r in contam_regions)
            pred = nc = np.nan
            if min(B["B"], B["C"], B["D"]) > 0:
                pred = B["B"] * B["C"] / B["D"]
                nc = (B["A"] - pred) / pred

            # window: AMS
            s_win = sig["w"][rs["A"] & win_s].sum(dtype=float)
            b_win = bw[rb["A"] & win_b].sum(dtype=float)
            s_win_all = sig["w"][win_s].sum(dtype=float)
            ams = float(ams_vec(s_win, b_win))

            values = [s_win, b_win, eff,
                      s_win / s_win_all if s_win_all > 0 else np.nan, cont,
                      bw[rb["A"] & plot_b].sum(dtype=float),
                      B["B"], B["C"], B["D"], pred, nc,
                      nraw["B"], nraw["C"], nraw["D"], ams]
            for k, v in zip(keys, values):
                g[k][i, j] = v

            valid[i, j] = (np.isfinite(nc) and eff >= min_sig_eff and cont <= max_contam
                           and min(nraw.values()) >= min_raw
                           and g["bkg_A_full"][i, j] >= min_background
                           and b_win > 0 and s_win > 0)

    selected, limit = valid, None
    if use_closure:
        selected = np.zeros_like(valid)
        lim = closure_start
        while lim <= max_nonclosure + 1e-9:
            sel = valid & (np.abs(g["nonclosure"]) <= lim)
            if sel.any():
                selected, limit = sel, round(lim, 2)
                break
            lim += closure_step

    I, J = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    df = pd.DataFrame({"cut1": cuts[I.ravel()], "cut2": cuts[J.ravel()],
                       **{k: v.ravel() for k, v in g.items()},
                       "valid": valid.ravel(), "selected": selected.ravel()})
    df.to_csv(os.path.join(output_dir, f"mass{masspoint}_scan.csv"), index=False)

    best = None
    if selected.any():
        masked = np.where(selected, g["AMS"], -1.0)
        i, j = np.unravel_index(np.argmax(masked), masked.shape)
        best = {"Mass": masspoint, "BestCut1": cuts[i], "BestCut2": cuts[j],
                "SignalYield": g["signal"][i, j], "BackgroundYield": g["background"][i, j],
                "AMS": g["AMS"][i, j], "SigEff": g["sig_eff"][i, j],
                "MaxContam": g["max_contam"][i, j], "ABCD_pred": g["bkg_ABCD_pred"][i, j],
                "Closure": g["nonclosure"][i, j], "ClosureLimit": limit}
        print(f"Best: DNN1 >= {cuts[i]:.3f}, DNN2 >= {cuts[j]:.3f}, AMS = {best['AMS']:.4f}, "
              f"eff = {best['SigEff']:.3f}, non-closure = {best['Closure']:+.3f}")
    else:
        # show which requirement is failing
        print(f"No point selected. Passing: eff {np.sum(g['sig_eff'] >= min_sig_eff)}, "
              f"contam {np.sum(g['max_contam'] <= max_contam)}, "
              f"raw {np.sum(np.minimum(np.minimum(g['nB'], g['nC']), g['nD']) >= min_raw)}, "
              f"all {valid.sum()} of {n * n}")

    fig, ax = plt.subplots(figsize=(7, 6))
    edges = np.append(cuts, cuts[-1] + step)
    im = ax.pcolormesh(edges, edges, np.where(valid, g["AMS"], np.nan).T, cmap="viridis")
    fig.colorbar(im, ax=ax, label="AMS (allowed points)")
    if best is not None:
        ax.plot(best["BestCut1"] + step / 2, best["BestCut2"] + step / 2, "r*", ms=14)
    ax.set_xlabel("DNN1 cut")
    ax.set_ylabel("DNN2 cut")
    ax.set_title(f"M={masspoint} GeV")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"mass{masspoint}_AMS_2D.png"), dpi=200)
    plt.close(fig)

    if best is not None:
        c1, c2 = best["BestCut1"], best["BestCut2"]
        if plot_mode == "best":
            out_hist = os.path.join(output_dir, "Histograms", f"M{masspoint}")
            os.makedirs(out_hist, exist_ok=True)
            make_mass_histogram_root(sig, bkg, masspoint, c1, c2, low, high, out_hist)
        plot_dnn_plane(sig, bkg, masspoint, c1, c2, low, high, output_dir, tag="_window")
        plot_dnn_plane(sig, bkg, masspoint, c1, c2, *MASS_RANGE, output_dir, tag="_10_70")

    return best


# ============================================================
# Scan all masses
# ============================================================

def run_scan(masses, args, windows):

    summary = []
    nbins = int(round(1.0 / args.step))

    for mass in masses:
        sig = read_scored(
            os.path.join(args.input_dir, args.signal_pattern.format(mass=mass)),
            region=args.region)
        bkg = read_scored(
            os.path.join(args.input_dir, args.background_pattern.format(mass=mass)),
            region=args.region, is_bkg=True)

        result = scan_masspoint(
            masspoint=mass, sig=sig, bkg=bkg, window=windows[mass],
            output_dir=args.output, nbins=nbins,
            min_sig_eff=args.min_sig_eff, max_contam=args.max_contamination,
            contam_def=args.contam_def, min_background=args.min_background,
            plot_mode=args.plot_mode,
            use_closure=not args.no_closure,
            closure_start=args.closure_start,
            closure_step=args.closure_step,
            max_nonclosure=args.max_nonclosure
        )
        summary.append(result if result is not None else {"Mass": mass})

    summary_df = pd.DataFrame(summary).sort_values("Mass")
    summary_df.to_csv(os.path.join(args.output, "best_DNN_cuts.csv"), index=False)

    with open(os.path.join(args.output, "summary.txt"), "w") as f:
        for _, row in summary_df.iterrows():
            f.write(f"Mass = {int(row['Mass'])}\n")
            if "AMS" not in row or pd.isna(row.get("AMS")):
                f.write("No point satisfies the constraints\n\n")
                continue
            f.write(f"Best cuts  : DNN1 >= {row['BestCut1']:.3f}, DNN2 >= {row['BestCut2']:.3f}\n")
            f.write(f"Signal     : {row['SignalYield']:.6f}  (eff = {row['SigEff']:.3f})\n")
            f.write(f"Background : {row['BackgroundYield']:.6f}\n")
            f.write(f"AMS        : {row['AMS']:.6f}\n")
            f.write(f"Max contam.: {row['MaxContam']:.4f}\n")
            f.write(f"Non-closure: {row['Closure']:+.4f} (limit: {row['ClosureLimit']})\n\n")

    ok = summary_df.dropna(subset=["AMS"]) if "AMS" in summary_df else summary_df.iloc[0:0]
    if len(ok):
        plt.figure(figsize=(7, 5))
        plt.plot(ok["Mass"], ok["AMS"], "o-", lw=2)
        plt.xlabel("Signal mass (GeV)")
        plt.ylabel("Best AMS")
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(os.path.join(args.output, "best_AMS_vs_mass.png"), dpi=200)
        plt.close()

    return summary_df


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Double-DisCo 2D DNN cut optimisation using AMS")

    parser.add_argument("--input-dir", required=True,
                        help="directory with the *_scored_DNN_M<mass>.parquet files")
    parser.add_argument("--signal-pattern", default="signal_scored_DNN_M{mass}.parquet")
    parser.add_argument("--background-pattern", default="background_scored_DNN_M{mass}.parquet")
    parser.add_argument("--windows", default="AMS_ranges.txt")
    parser.add_argument("--output", default="AMS_scan_2D")
    parser.add_argument("--region", default=None,
                        help="keep only events with region == this value (e.g. test); "
                             "default: use all events")

    parser.add_argument("--step", type=float, default=0.01,
                        help="cut step for both DNNs (grid is 1/step bins)")
    parser.add_argument("--min-sig-eff", type=float, default=0.75)
    parser.add_argument("--max-contamination", type=float, default=0.10)
    parser.add_argument("--contam-def", choices=["s_over_b", "s_over_sb"],
                        default="s_over_b")
    parser.add_argument("--min-background", type=float, default=0.0,
                        help="Min expected bkg in region A (10-70 GeV).")
    parser.add_argument("--plot-mode", choices=["none", "best"], default="best")
    parser.add_argument("--closure-start", type=float, default=0.20)
    parser.add_argument("--closure-step", type=float, default=0.05)
    parser.add_argument("--max-nonclosure", type=float, default=0.50)
    parser.add_argument("--no-closure", action="store_true")

    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.join(args.output, "Histograms"), exist_ok=True)

    windows = read_windows(args.windows)
    print(f"Loaded {len(windows)} AMS windows")

    masses = [m for m in discover_masses(args.input_dir, args.signal_pattern,
                                         args.background_pattern)
              if m in windows]
    print(f"Mass points to scan: {masses}")

    summary = run_scan(masses, args, windows)

    print("\n" + "=" * 60)
    print("Optimization finished")
    print("=" * 60)
    print(summary)
    print(f"\nOutput written to {args.output}")


if __name__ == "__main__":
    main()