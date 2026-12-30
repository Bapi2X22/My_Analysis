#!/usr/bin/env python3
"""
1D (single cut) BDT cut optimisation using AMS.
Counterpart of the 2D Double-DisCo script: same constraints, same definitions,
but one BDT score and one cut, and ROOT files as input.

Signal region A : BDT >= c
Fail region  F  : BDT <  c        (single-cut analogue of the control regions)

A cut c is allowed only if
    signal efficiency in A          >= --min-sig-eff        (default 0.75)
    signal contamination in F       <= --max-contamination  (default 0.10)
    background in A (10-70 GeV)     >= --min-background

Among allowed cuts the one with the highest AMS (computed in the mass window,
with MC background in A) is chosen.

Definitions (same as the DNN script):
  * signal efficiency = S_A(window) / S_total(window, before any BDT cut)
  * contamination     = S_F / B_F (--contam-def s_over_b)  or
                        S_F / (S_F + B_F) (--contam-def s_over_sb),
                        evaluated in the mass window.
  * cut candidates run from --min-cut (default 0.5) to 1, but the fail region
    contains ALL events below the cut, including those below --min-cut
    (an underflow bin [0, min_cut) is kept in the histogram).

The scan uses 1D histograms + cumulative sums, so it costs one histogram fill
per mass point.

Input: merged parquet files, same layout as the previous BDT script
    signal     : <signal-dir>/WH-2024M<mass>/nominal/Resolved_merged.parquet
                 columns: mass, bdt_score, weight
    background : <background-dir>/<sample>/*.parquet
                 columns: mass, weight, bdt_<mass> (one score column per mass point)
Physical weights: signal weight * SIG_XSEC * LUMI, background weight * xsec * LUMI.
"""

import os
import re
import glob
import argparse

import numpy as np
import awkward as ak
from tqdm import tqdm
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

# ============================================================
# CONSTANTS
# ============================================================

MASS_RANGE = (10.0, 70.0)          # full m_gg range used for --min-background

LUMI = 109.0 * 1000
SIG_XSEC = 1.457 * 0.01

BACKGROUND_XSECS = {
    "WGtoLNuG": 671.5, "WtoENu0J": 55850, "WtoENu1J": 9177, "WtoENu2J": 3474,
    "WtoMuNu0J": 55920, "WtoMuNu1J": 9202, "WtoMuNu2J": 3490,
    "DYto2Mu10": 21190.0, "DYto2Mu50": 2124.08, "DYto2E10": 21140.0,
    "DYto2E50": 2124.08, "DYGto2LG4": 88.13, "DYGto2LG50": 126.7,
    "TTG1Jets": 4.634, "TTto2L2Nu": 98.04, "TTtoLNu2Q": 405.87,
}

# group names use ROOT latex (they only appear in the ROOT mass plot legend)
BKG_GROUPS = {
    "W#gamma + jets": ["WtoENu0J", "WtoENu1J", "WtoENu2J",
                       "WtoMuNu0J", "WtoMuNu1J", "WtoMuNu2J", "WGtoLNuG"],
    "Z#gamma + jets": ["DYto2E10", "DYto2E50", "DYto2Mu10", "DYto2Mu50",
                       "DYGto2LG4", "DYGto2LG50"],
    "t#bar{t}#gamma + jets": ["TTG1Jets", "TTto2L2Nu", "TTtoLNu2Q"],
}
SAMPLE_TO_GROUP = {s: g for g, ss in BKG_GROUPS.items() for s in ss}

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


def discover_signal_files(signal_dir):
    files = sorted(glob.glob(os.path.join(
        signal_dir, "WH-2024M*", "Resolved_merged.parquet")))
    sig = {}
    for f in files:
        sig[int(re.findall(r"WH-2024M(\d+)", f)[0])] = f
    return sig


def discover_backgrounds(background_dir):
    out = []
    for d in sorted(glob.glob(os.path.join(background_dir, "*"))):
        parquet = glob.glob(os.path.join(d, "Resolved_*.parquet"))
        if len(parquet) == 0:
            continue
        sample = os.path.basename(d)
        xsec = None
        for key in BACKGROUND_XSECS:
            if key in sample:
                xsec = BACKGROUND_XSECS[key]
        if xsec is None:
            raise RuntimeError(f"Unknown sample {sample}")
        out.append({"sample": sample, "file": parquet[0], "xsec": xsec})
    return out


def load_signal(fname):
    print(f"Loading signal : {fname}")
    arr = ak.from_parquet(fname)
    return {
        "mass": ak.to_numpy(arr["mass"]).astype(float),
        "score": ak.to_numpy(arr["bdt_score"]).astype(float),
        "w": ak.to_numpy(arr["weight"]).astype(float) * SIG_XSEC * LUMI,
    }


def load_backgrounds(backgrounds):
    """One entry per sample, with physical weights and all bdt_<mass> columns."""
    loaded = []
    print("\nLoading backgrounds...\n")
    for b in tqdm(backgrounds):
        arr = ak.from_parquet(b["file"])
        weight = ak.to_numpy(arr["weight"]).astype(float)

        # |w| rescaled per sample so that the signed yield is preserved
        sa = np.sum(np.abs(weight))
        scale = np.sum(weight) / sa if sa > 0 else 1.0
        print(f"{b['sample']:30s} scale = {scale:.6f} "
              f"neg_frac = {np.mean(weight < 0):.4f}")

        display = b["sample"].replace("-24SummerRun3", "")
        group = SAMPLE_TO_GROUP.get(display)
        if group is None:
            print(f"WARNING: {display} not in any group, using the sample name")
            group = display

        phys = b["xsec"] * LUMI
        bdt = {int(f.split("_")[1]): ak.to_numpy(arr[f]).astype(float)
               for f in arr.fields if re.fullmatch(r"bdt_\d+", f)}
        loaded.append({
            "sample": b["sample"], "group": group,
            "mass": ak.to_numpy(arr["mass"]).astype(float),
            "w": weight * phys,
            "w_abs": np.abs(weight) * scale * phys,
            "bdt": bdt,
        })
    return loaded


def background_for_mass(backgrounds, mass):
    """All background samples as flat arrays, scored with bdt_<mass>."""
    parts = [b for b in backgrounds if mass in b["bdt"]]
    if not parts:
        return None
    out = {
        "mass": np.concatenate([b["mass"] for b in parts]),
        "score": np.concatenate([b["bdt"][mass] for b in parts]),
        "w": np.concatenate([b["w"] for b in parts]),
        "w_abs": np.concatenate([b["w_abs"] for b in parts]),
        "group": np.concatenate([np.full(len(b["mass"]), b["group"]) for b in parts]),
    }
    keep = (np.isfinite(out["mass"]) & np.isfinite(out["score"])
            & np.isfinite(out["w"]))
    if (~keep).any():
        print(f"   dropping {(~keep).sum()} background events with non-finite mass/score/weight")
    return {k: v[keep] for k, v in out.items()}


# ============================================================
# 1D tail sums, pass / fail regions
# ============================================================

def hist1d(x, w, edges):
    H, _ = np.histogram(np.clip(x, 0.0, 1.0), bins=edges, weights=w)
    return H


def pass_fail(H, lo):
    """Yield with score >= cut (A) and score < cut (F) for every cut candidate.
    H has an underflow bin [0, min_cut) when lo == 1 (dropped from the output),
    so F contains everything below the cut."""
    T = H[::-1].cumsum()[::-1]        # T[k] = sum of H[k:]
    tot = T[0]
    return T[lo:], (tot - T)[lo:]


def contamination(s, b, definition):
    s = np.asarray(s)
    b = np.asarray(b)
    den = b if definition == "s_over_b" else s + b
    out = np.zeros_like(s, dtype=float)
    np.divide(s, den, out=out, where=den > 0)
    out[(den <= 0) & (s > 0)] = np.inf
    return out


# ============================================================
# ROOT mass plot with the BDT selection
# ============================================================

def make_mass_histogram_root(sig, bkg, masspoint, cut, low, high, output_dir):
    import ROOT
    ROOT.gROOT.SetBatch(True)

    SIGNAL_SCALE = 0.1  # change to scale the signal in the plot
    NBINS, XMIN, XMAX = 60, 10, 70

    groups = list(dict.fromkeys(bkg["group"]))
    sel_b = bkg["score"] >= cut
    sel_s = sig["score"] >= cut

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
        latex.DrawLatex(0.18, 0.79, f"BDT #geq {cut:.3f}")
        if use_abs_weights:
            latex.DrawLatex(0.18, 0.74, "Absolute weights (rescaled)")

        for scale in ["linear", "log"]:
            if scale == "log":
                c.SetLogy()
                stack.SetMinimum(1e-3)
            for ext in ["pdf", "png"]:
                c.SaveAs(os.path.join(
                    output_dir, f"M{masspoint}_BDT_{cut:.3f}_{tag}_{scale}.{ext}"))
        c.Close()


# ============================================================
# BDT score distribution with the cut (window / full range)
# ============================================================

def plot_bdt_score(sig, bkg, masspoint, cut, low, high, output_dir,
                   floor=0.5, nbins=50, tag=""):
    """BDT score of background and signal in a mass range, with the chosen cut."""
    win_s = (sig["mass"] >= low) & (sig["mass"] <= high)
    win_b = (bkg["mass"] >= low) & (bkg["mass"] <= high)
    edges = np.linspace(0, 1, nbins + 1)

    fig, ax = plt.subplots(figsize=(7, 5))
    hb, _ = np.histogram(np.clip(bkg["score"][win_b], 0, 1), edges, weights=bkg["w_abs"][win_b])
    hs, _ = np.histogram(np.clip(sig["score"][win_s], 0, 1), edges, weights=sig["w"][win_s])
    ax.stairs(hb, edges, color="tab:blue", lw=1.8, label="Background (MC)")
    ax.stairs(hs, edges, color="tab:orange", lw=1.8, label=f"Signal $m_A$ = {masspoint} GeV")
    ax.axvline(floor, color="gray", ls=":", lw=1)
    ax.axvline(cut, color="r", ls="--", lw=1.5, label=f"cut = {cut:.3f}")
    ax.set_yscale("log")
    ax.set_xlim(0, 1)
    ax.set_xlabel("BDT score")
    ax.set_ylabel("weighted events")
    ax.set_title(f"M={masspoint} GeV, window [{low:.2f}, {high:.2f}] GeV")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"mass{masspoint}_BDT_score{tag}.png"), dpi=200)
    plt.close(fig)


# ============================================================
# Scan one signal mass point
# ============================================================

def scan_masspoint(masspoint, sig, bkg, window, output_dir, nbins, min_cut,
                   min_sig_eff, max_contam, contam_def, min_background,
                   plot_mode):

    low, high = window

    print("\n======================================")
    print(f"Mass point : {masspoint}")
    print(f"Window     : [{low:.3f}, {high:.3f}]")
    print("======================================")

    edges = np.linspace(min_cut, 1.0, nbins + 1)
    cuts = edges[:-1]                                   # candidates stay >= min_cut
    lo = 1 if min_cut > 0 else 0
    hist_edges = np.concatenate([[0.0], edges]) if lo else edges   # underflow bin

    out_dir_hist = os.path.join(output_dir, "Histograms", f"M{masspoint}")
    os.makedirs(out_dir_hist, exist_ok=True)

    bm, bs, bw = bkg["mass"], bkg["score"], bkg["w_abs"]

    # ---------------- 1D histograms ----------------
    win_s = (sig["mass"] >= low) & (sig["mass"] <= high)
    Hs = hist1d(sig["score"][win_s], sig["w"][win_s], hist_edges)
    s_total = Hs.sum()                                  # all signal in the window, no BDT cut

    win_b = (bm >= low) & (bm <= high)
    Hb = hist1d(bs[win_b], bw[win_b], hist_edges)

    full_b = (bm >= MASS_RANGE[0]) & (bm <= MASS_RANGE[1])
    Hb_full = hist1d(bs[full_b], bw[full_b], hist_edges)

    sA, sF = pass_fail(Hs, lo)
    bA, bF = pass_fail(Hb, lo)
    bA_full, _ = pass_fail(Hb_full, lo)

    # ---------------- figures of merit ----------------
    eff = sA / s_total if s_total > 0 else np.zeros_like(sA)
    contam = contamination(sF, bF, contam_def)
    ams = ams_vec(sA, bA)

    valid = (
        (eff >= min_sig_eff)
        & (contam <= max_contam)
        & (bA_full >= min_background)
        & (bA > 0)
    )

    # ---------------- save full scan ----------------
    df = pd.DataFrame({
        "cut": cuts,
        "signal": sA,
        "background": bA,
        "sig_eff": eff,
        "contam_fail": contam,
        "bkg_A_full": bA_full,
        "sig_fail": sF,
        "bkg_fail": bF,
        "AMS": ams,
        "valid": valid,
    })
    df.to_csv(os.path.join(output_dir, f"mass{masspoint}_scan.csv"), index=False)

    # ---------------- pick best ----------------
    best = None
    if valid.any():
        masked = np.where(valid, ams, -1.0)
        i = int(np.argmax(masked))
        best = {
            "Mass": masspoint,
            "BestCut": cuts[i],
            "SignalYield": sA[i],
            "BackgroundYield": bA[i],
            "AMS": ams[i],
            "SigEff": eff[i],
            "Contam": contam[i],
        }
        print(f"\nBest cut    : BDT >= {best['BestCut']:.3f}")
        print(f"Signal      : {best['SignalYield']:.5f}  (eff = {best['SigEff']:.3f})")
        print(f"Background  : {best['BackgroundYield']:.5f}")
        print(f"AMS         : {best['AMS']:.5f}")
        print(f"Contam. (F) : {best['Contam']:.4f}")
    else:
        passing = eff >= min_sig_eff
        print("\nWARNING: no cut satisfies the constraints "
              f"(max eff on grid = {eff.max():.3f}, "
              f"min contamination among eff-passing cuts = "
              f"{contam[passing].min() if passing.any() else float('nan'):.3f})")

    # ---------------- AMS / eff / contamination vs cut ----------------
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(cuts, ams, color="gray", lw=1, alpha=0.6, label="AMS (all cuts)")
    ax.plot(cuts, np.where(valid, ams, np.nan), "o-", ms=3, lw=2, label="AMS (allowed)")
    if best is not None:
        ax.axvline(best["BestCut"], color="r", ls="--", lw=1.5)
    ax.set_xlabel("BDT cut")
    ax.set_ylabel("AMS")
    ax.grid(True, alpha=0.3)
    ax2 = ax.twinx()
    ax2.plot(cuts, eff, color="tab:green", ls=":", lw=1.5, label="signal eff.")
    ax2.plot(cuts, np.where(np.isfinite(contam), contam, np.nan),
             color="tab:red", ls=":", lw=1.5, label="contamination (F)")
    ax2.axhline(min_sig_eff, color="tab:green", lw=0.8)
    ax2.axhline(max_contam, color="tab:red", lw=0.8)
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("efficiency / contamination")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8, loc="best")
    ax.set_title(f"M={masspoint} GeV  (green: eff={min_sig_eff:.2f}, red: contam={max_contam:.2f})")
    fig.tight_layout()
    fig.savefig(os.path.join(output_dir, f"mass{masspoint}_AMS.png"), dpi=200)
    plt.close(fig)

    # ---------------- mass plot and score plots ----------------
    if best is not None and plot_mode == "best":
        try:
            make_mass_histogram_root(sig, bkg, masspoint, best["BestCut"],
                                     low, high, out_dir_hist)
        except ImportError:
            print("WARNING: PyROOT not available, skipping the ROOT mass plot")
    if best is not None:
        c = best["BestCut"]
        plot_bdt_score(sig, bkg, masspoint, c, low, high, output_dir,
                       floor=min_cut, tag="_window")
        plot_bdt_score(sig, bkg, masspoint, c, *MASS_RANGE, output_dir,
                       floor=min_cut, tag="_10_70")

    return best


# ============================================================
# Scan all masses
# ============================================================

def run_scan(signal_files, backgrounds, windows, args):

    summary = []
    nbins = int(round((1.0 - args.min_cut) / args.step))

    for mass in sorted(signal_files):
        if mass not in windows:
            print(f"No AMS window for M={mass}")
            continue

        bkg = background_for_mass(backgrounds, mass)
        if bkg is None:
            print(f"No bdt_{mass} column in the backgrounds, skipping M={mass}")
            continue

        sig = load_signal(signal_files[mass])
        keep = (np.isfinite(sig["mass"]) & np.isfinite(sig["score"])
                & np.isfinite(sig["w"]))
        sig = {k: v[keep] for k, v in sig.items()}

        result = scan_masspoint(
            masspoint=mass, sig=sig, bkg=bkg, window=windows[mass],
            output_dir=args.output, nbins=nbins, min_cut=args.min_cut,
            min_sig_eff=args.min_sig_eff, max_contam=args.max_contamination,
            contam_def=args.contam_def, min_background=args.min_background,
            plot_mode=args.plot_mode,
        )
        summary.append(result if result is not None else {"Mass": mass})

    summary_df = pd.DataFrame(summary).sort_values("Mass")
    summary_df.to_csv(os.path.join(args.output, "best_BDT_cuts.csv"), index=False)

    with open(os.path.join(args.output, "summary.txt"), "w") as f:
        for _, row in summary_df.iterrows():
            f.write(f"Mass = {int(row['Mass'])}\n")
            if "AMS" not in row or pd.isna(row.get("AMS")):
                f.write("No cut satisfies the constraints\n\n")
                continue
            f.write(f"Best cut   : BDT >= {row['BestCut']:.3f}\n")
            f.write(f"Signal     : {row['SignalYield']:.6f}  (eff = {row['SigEff']:.3f})\n")
            f.write(f"Background : {row['BackgroundYield']:.6f}\n")
            f.write(f"AMS        : {row['AMS']:.6f}\n")
            f.write(f"Contam. (F): {row['Contam']:.4f}\n\n")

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
        description="BDT 1D cut optimisation using AMS (merged parquet input)")

    parser.add_argument(
        "--signal-dir",
        default="/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/NTuples_WH_2024_HDNA_presel_with_latest_BDT_score/merged_without_BDT")
    parser.add_argument(
        "--background-dir",
        default="/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/Backgrounds/NTuples_BKG_2024_HDNA_presel_pBDT_score_latest_pho15/merged")
    parser.add_argument("--windows", default="AMS_ranges.txt")
    parser.add_argument("--output", default="AMS_scan_BDT")

    parser.add_argument("--min-cut", type=float, default=0.5,
                        help="lowest BDT cut candidate (events below it still "
                             "count in the fail region)")
    parser.add_argument("--step", type=float, default=0.01,
                        help="BDT cut step between --min-cut and 1")
    parser.add_argument("--min-sig-eff", type=float, default=0.75)
    parser.add_argument("--max-contamination", type=float, default=0.10)
    parser.add_argument("--contam-def", choices=["s_over_b", "s_over_sb"],
                        default="s_over_b")
    parser.add_argument("--min-background", type=float, default=0.0,
                        help="Min expected bkg in region A (10-70 GeV).")
    parser.add_argument("--plot-mode", choices=["none", "best"], default="best")

    args = parser.parse_args()
    os.makedirs(args.output, exist_ok=True)
    os.makedirs(os.path.join(args.output, "Histograms"), exist_ok=True)

    windows = read_windows(args.windows)
    print(f"Loaded {len(windows)} AMS windows")

    signal_files = discover_signal_files(args.signal_dir)
    print(f"Found {len(signal_files)} signal samples: {sorted(signal_files)}")

    background_info = discover_backgrounds(args.background_dir)
    print(f"Found {len(background_info)} background samples")
    for b in background_info:
        print(f"  {b['sample']:30s} xsec = {b['xsec']}")

    backgrounds = load_backgrounds(background_info)

    summary = run_scan(signal_files, backgrounds, windows, args)

    print("\n" + "=" * 60)
    print("Optimization finished")
    print("=" * 60)
    print(summary)
    print(f"\nOutput written to {args.output}")


if __name__ == "__main__":
    main()
