"""
Double-DisCo DNN inference and ABCD analysis (counterpart of the BDT inference script).

The network gives two scores per event, DNN1 and DNN2. With cuts t1 = t2 = 0.7:

        DNN2 >= t2 |   C    |   A (SR)
        DNN2 <  t2 |   D    |   B
                   +--------+---------
                    DNN1<t1   DNN1>=t1

    A: DNN1 >= t1 & DNN2 >= t2   signal region (SR)
    B: DNN1 >= t1 & DNN2 <  t2   control region
    C: DNN1 <  t1 & DNN2 >= t2   control region
    D: DNN1 <  t1 & DNN2 <  t2   control region

(the same A/B/C/D convention as in the closure loss used for training).
Background estimate in A:  N_A = N_B * N_C / N_D   (valid if DNN1 and DNN2 are independent).

Steps
  1. load signal / background (RNTuple, uproot) and data (parquet, same 1/3 random selection)
  2. score all events with the trained model, assign regions, save scored parquet files
  3. ABCD yield table (MC, signal, data), closure test, data-driven A estimate, signal contamination
  4. plots: DNN1-DNN2 plane with the cuts, 1D score stacks, ROC curves,
     and all input variables in each region A, B, C, D (stacked MC + data + signal, Data/MC ratio)

Needs disco_nn_torch.py, disco_inference.py and the checkpoint double_disco.pt next to it.
"""
import os
from glob import glob

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LogNorm
import root_stack_plots as rsp
import awkward as ak
import uproot
import pyarrow as pa
import pyarrow.parquet as pq
from disco_inference import scores_from_events
from root_stack_plots import overlay_plot_root
from root_stack_plots import overlay_regions_root
from ABCD_data_driven import run_data_abcd
import shutil

# --------------------------------------------------
# Configuration
# --------------------------------------------------
# MODEL_FILE = "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/DisCo_DNN/Model_output/Model_disc0p01clos0p50damp5batch4096q0p50p95_Resolve_parametric_condor/double_disco_mdmm_Model_disc0p01clos0p50damp5batch4096q0p50p95_Resolve_parametric_condor/double_disco.pt"

MODEL_FILE = "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/DisCo_DNN/Model_output/full_d0p01_c0p12_m0p015_bs12288_v3/double_disco_mdmm_full_d0p01_c0p12_m0p015_bs12288_v3/double_disco.pt"

                    # DNN1 and DNN2 thresholds
BLIND_SR = True                           # do not draw / quote data in region A

# SIG_FILE = "../DisCo_DNN/sig_M35_resolved.pt"
# BKG_FILE = "../DisCo_DNN/bkg_resolved.pt"
SIG_FILE = "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/Process_BDT/Merged_Inputs/signal_merged_allCat_minus_prob.root"
BKG_FILE = "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/Process_BDT/Merged_Inputs/backgrounds_merged_allCat_minus_prob.root"
TREE_NAME = "DiphotonTree/Resolved"
DATA_BASE = ("/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
             "Data/NTuples_2024_Data_skim_lepCorr/merged")
CATEGORY = "Resolved"

parquet_dir = "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/DisCo_DNN/Scored_parquets_test"
os.makedirs(parquet_dir, exist_ok=True)

# OUT_SIGNAL = "signal_scored_DNN.parquet"
# OUT_BKG = "background_scored_DNN.parquet"
# OUT_DATA = "data_scored_DNN.parquet"
# PLOT_DIR = "/eos/user/b/bbapi/www/Analysis_plots/DisCO_DNN/DNN_plots/"

SRC_DIR = "/eos/user/b/bbapi/www/Analysis_plots/"
RUN_DIR = os.path.join(SRC_DIR, "DisCO_DNN_full_d0p01_c0p12_m0p015_bs12288_v3_test/")
PLOT_DIR_BASE = os.path.join(RUN_DIR, "DNN_plots_param/")
PLOT_DIR = PLOT_DIR_BASE            # reassigned per mass point in main()

masses = [12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]
dirs = [RUN_DIR, PLOT_DIR_BASE] + [os.path.join(PLOT_DIR_BASE, f"M{m}") for m in masses]

for d in dirs:
    os.makedirs(d, exist_ok=True)
    shutil.copy(os.path.join(SRC_DIR, "index.php"), d)
    shutil.copytree(os.path.join(SRC_DIR, "res"), os.path.join(d, "res"),
                    dirs_exist_ok=True)
    print(f"Copied index.php and res/ to {d}")

LUMI = 109.0                              # fb^-1 (= 109/3, matches the 1/3 data sample)
SIGNAL_XSEC = 1.457 * 0.01                # pb: WH x BR(H -> AA -> bbgg)
fraction = 1
# PLOT_MASSES = [20, 35, 55]                # signal mass points drawn in the plots
# MASS_COLORS = {20: "tab:purple", 35: "tab:orange", 55: "tab:cyan"}
PLOT_MASSES = [35]                # signal mass points drawn in the plots
MASS_COLORS = {35: "tab:orange"}

XSECS = {
    "WGtoLNuG": 671.5, "WtoENu0J": 55850, "WtoENu1J": 9177, "WtoENu2J": 3474,
    "WtoMuNu0J": 55920, "WtoMuNu1J": 9202, "WtoMuNu2J": 3490,
    "DYto2Mu10": 21190.0, "DYto2Mu50": 2124.08, "DYto2E10": 21140.0, "DYto2E50": 2124.08,
    "DYGto2LG4": 88.13, "DYGto2LG50": 126.7,
    "TTG1Jets": 4.634, "TTto2L2Nu": 98.04, "TTtoLNu2Q": 405.87,
}
PROCESS_MAP = {name: i for i, name in enumerate(XSECS)}      # same order as in the BDT script
GROUPS = {
    "W$\\gamma$ + jets": {"color": "#2e9b2e", "processes": [
        "WGtoLNuG", "WtoENu0J", "WtoENu1J", "WtoENu2J", "WtoMuNu0J", "WtoMuNu1J", "WtoMuNu2J"]},
    "Z$\\gamma$ + jets": {"color": "#2255cc", "processes": [
        "DYto2Mu10", "DYto2Mu50", "DYto2E10", "DYto2E50", "DYGto2LG4", "DYGto2LG50"]},
    "t$\\bar{t}\\gamma$ + jets": {"color": "#d62728", "processes": [
        "TTG1Jets", "TTto2L2Nu", "TTtoLNu2Q"]},
}

# Optional curated binning / labels: {"leppt": {"range": (0, 200), "nbins": 40, "xlabel": "Lepton $p_T$ [GeV]"}}
# Variables missing here get an automatic range (0.5-99.5 % quantiles) and 30 bins.
variables_list = [
    "leppt",
    "lepeta",
    "first_jet_eta",
    "second_jet_eta",
    "pT1_by_mbb",
    "pT2_by_mbb",
    "first_jet_B",
    "second_jet_B",
    "Njets",
    "pholead_eta",
    "phosublead_eta",
    "pT1_by_mgg",
    "pT2_by_mgg",
    "pholead_mvaID",
    "phosublead_mvaID",
    "delphi_gg",
    "delphi_bb",
    "delphi_bbgg",
    "delphi_ggMET_Puppi",
    "pholead_phi",
    "pholead_pt",
    "phosublead_phi",
    "phosublead_pt",

    # Jets
    "first_jet_pt",
    "second_jet_pt",
]

PLOT_CONFIG = {

    # Lepton
    "leppt": {
        "range": (0.0, 200.0),
        "nbins": 40,
        "xlabel": "Lepton p_{T} [GeV]",
    },
    "lepeta": {
        "range": (-2.5, 2.5),
        "nbins": 25,
        "xlabel": "Lepton #eta",
    },

    # Jets
    "first_jet_eta": {
        "range": (-4.0, 4.0),
        "nbins": 20,
        "xlabel": "Leading b-Jet #eta",
    },
    "second_jet_eta": {
        "range": (-4.0, 4.0),
        "nbins": 20,
        "xlabel": "Subleading b-Jet #eta",
    },
    "pT1_by_mbb": {
        "range": (0.0, 5.0),
        "nbins": 20,
        "xlabel": "Leading jet p_{T} / m_{bb}",
    },
    "pT2_by_mbb": {
        "range": (0.0, 3.0),
        "nbins": 12,
        "xlabel": "Subleading jet p_{T} / m_{bb}",
    },
    "first_jet_B": {
        "range": (0.0, 1.0),
        "nbins": 20,
        "xlabel": "Leading b-Jet B-tag score",
    },
    "second_jet_B": {
        "range": (0.0, 1.0),
        "nbins": 20,
        "xlabel": "Subleading b-Jet B-tag score",
    },
    "Njets": {
        "range": (0, 10),
        "nbins": 10,
        "xlabel": "Number of Jets per event",
    },

    # Photons
    "pholead_eta": {
        "range": (-2.5, 2.5),
        "nbins": 25,
        "xlabel": "Leading photon #eta",
    },
    "phosublead_eta": {
        "range": (-2.5, 2.5),
        "nbins": 25,
        "xlabel": "Subleading photon #eta",
    },
    "pT1_by_mgg": {
        "range": (0.0, 10.0),
        "nbins": 40,
        "xlabel": "Leading photon p_{T} / m_{#gamma#gamma}",
    },
    "pT2_by_mgg": {
        "range": (0.0, 6.0),
        "nbins": 24,
        "xlabel": "Subleading photon p_{T} / m_{#gamma#gamma}",
    },
    "pholead_mvaID": {
        "range": (-1.0, 1.0),
        "nbins": 20,
        "xlabel": "Leading photon MVA ID",
    },
    "phosublead_mvaID": {
        "range": (-1.0, 1.0),
        "nbins": 20,
        "xlabel": "Subleading photon MVA ID",
    },

    # Angular variables 
    "delphi_gg": {
        "range": (0.0, 3.2),
        "nbins": 32,
        "xlabel": "#Delta#phi_{#gamma#gamma}",
    },
    "delphi_bb": {
        "range": (0.0, 3.2),
        "nbins": 32,
        "xlabel": "#Delta#phi_{bb}",
    },
    "delphi_bbgg": {
        "range": (0.0, 3.2),
        "nbins": 32,
        "xlabel": "#Delta#phi_{bb,#gamma#gamma}",
    },
    "delphi_ggMET_Puppi": {
        "range": (0, 3.2),
        "nbins": 16,
        "xlabel": "#Delta#phi between #gamma#gamma and MET",
    },
    # Photons
    "pholead_pt": {
        "range": (0.0, 200.0),
        "nbins": 40,
        "xlabel": "Leading photon p_{T} [GeV]",
    },
    "phosublead_pt": {
        "range": (0.0, 200.0),
        "nbins": 40,
        "xlabel": "Subleading photon p_{T} [GeV]",
    },
    "pholead_eta": {
        "range": (-2.5, 2.5),
        "nbins": 25,
        "xlabel": "Leading photon #eta",
    },
    "phosublead_eta": {
        "range": (-2.5, 2.5),
        "nbins": 25,
        "xlabel": "Subleading photon #eta",
    },
    "pholead_phi": {
        "range": (-3.2, 3.2),
        "nbins": 32,
        "xlabel": "Leading photon #phi",
    },
    "phosublead_phi": {
        "range": (-3.2, 3.2),
        "nbins": 32,
        "xlabel": "Subleading photon #phi",
    },

    # Jets
    "first_jet_pt": {
        "range": (0.0, 200.0),
        "nbins": 40,
        "xlabel": "Leading b-Jet p_{T} [GeV]",
    },
    "second_jet_pt": {
        "range": (0.0, 200.0),
        "nbins": 40,
        "xlabel": "Subleading b-Jet p_{T} [GeV]",
    },
    "CMS_hgg_mass": {
        "range": (10, 70),
        "nbins": 40,
        "xlabel": "Diphoton invariant mass (m_{#gamma#gamma}) [GeV]",
    }
}


REGIONS = ["A", "B", "C", "D"]


# --------------------------------------------------
# Loading
# --------------------------------------------------
def load_rntuple(filename, columns):
    with uproot.open(filename) as f:
        arr = f[TREE_NAME].arrays(columns, library="ak")
    return pd.DataFrame({c: ak.to_numpy(arr[c]) for c in columns})


def get_data_files(category=CATEGORY):
    files = []
    for channel in ["EGamma", "Muon"]:
        files.extend(glob(f"{DATA_BASE}/Data_{channel}-Data-2024*/"
                          f"{channel}-Data-2024*_{category}_merged.parquet"))
    return sorted(set(files))


def get_random_indices(filenames, fraction=fraction, seed=12345):

    rng = np.random.default_rng(seed)
    out = {}
    for fn in filenames:
        n = pq.ParquetFile(fn).metadata.num_rows
        out[fn] = np.sort(rng.choice(n, size=int(n * fraction), replace=False))
    return out


def load_selected_data(files, selected_indices, columns):
    dfs = []
    for fn in files:
        idx = selected_indices[fn]
        if len(idx) == 0:
            continue
        print(f"Loading {fn}: {len(idx)} selected events")
        table = pq.read_table(fn, columns=columns)
        dfs.append(table.take(pa.array(idx, type=pa.int64())).to_pandas())
    return pd.concat(dfs, ignore_index=True) if dfs else pd.DataFrame(columns=columns)


# --------------------------------------------------
# Scores, regions, physical weights
# --------------------------------------------------
# def add_scores(df, model, features):
#     s = scores_from_events(df, model, features)
#     df["DNN1"], df["DNN2"] = s[:, 0], s[:, 1]
#     return df

def add_scores(df, model, features, mass=None):
    if mass is not None:
        df["mass_point"] = float(mass)       # same value for every event
    s = scores_from_events(df, model, features)
    df["DNN1"], df["DNN2"] = s[:, 0], s[:, 1]
    return df

def add_regions(df, t1, t2):
    s1, s2 = df["DNN1"].to_numpy(), df["DNN2"].to_numpy()
    ok = np.isfinite(s1) & np.isfinite(s2)
    region = np.where(s1 >= t1, np.where(s2 >= t2, "A", "B"), np.where(s2 >= t2, "C", "D"))
    df["region"] = np.where(ok, region, "X")          # X = invalid score, in no region
    return df


def add_physical_weights(df_sig, df_bkg, df_data):
    """w_phys: cross-section x luminosity scaled weights (data: 1), as in the BDT script."""
    df_sig["w_phys"] = df_sig["weight"] * SIGNAL_XSEC * LUMI * 1000.0

    id_to_name = {v: k for k, v in PROCESS_MAP.items()}
    df_bkg["process"] = df_bkg["process_id"].astype(int).map(id_to_name)
    df_bkg["w_phys"] = df_bkg["weight"] * df_bkg["process"].map(XSECS) * LUMI * 1000.0
    proc_to_group = {p: g for g, info in GROUPS.items() for p in info["processes"]}
    df_bkg["group"] = df_bkg["process"].map(proc_to_group)

    df_data["w_phys"] = 1.0
    return df_sig, df_bkg, df_data


# --------------------------------------------------
# ABCD yields and closure
# --------------------------------------------------
def region_yields(df, w="w_phys"):
    out = {}
    for r in REGIONS:
        x = df.loc[df["region"] == r, w].to_numpy(dtype=float)
        out[r] = (x.sum(), np.sqrt((x ** 2).sum()))
    return out


def abcd_closure(Y):
    """Y: {region: (yield, error)}. Returns the ABCD prediction for A and the non-closure."""
    (A, sA), (B, sB), (C, sC), (D, sD) = (Y[r] for r in REGIONS)
    if min(B, C, D) <= 0:
        return None
    pred = B * C / D
    s_pred = pred * np.sqrt((sB / B) ** 2 + (sC / C) ** 2 + (sD / D) ** 2)
    out = {"pred": pred, "pred_err": s_pred, "A": A, "A_err": sA}
    if pred > 0:
        out["nonclosure"] = (A - pred) / pred
        out["pull"] = (A - pred) / np.hypot(sA, s_pred)
    return out


def print_yield_table(rows, title):
    print(f"\n{title}")
    print(f"{'sample':28s}" + "".join(f"{r:>22s}" for r in REGIONS))
    for name, Y in rows.items():
        cells = "".join(f"{Y[r][0]:>13.4g} +- {Y[r][1]:<6.2g}" for r in REGIONS)
        print(f"{name:28s}{cells}")

def abcd_report(df_sig, df_bkg, df_data, out_csv, CUT1, CUT2, tag=""):
# def abcd_report(df_sig, df_bkg, df_data, out_csv, CUT1, CUT2):
    rows = {}
    for gname in GROUPS:
        rows[gname.replace("$\\gamma$", "g").replace("$\\bar{t}\\gamma$", "ttbar g")] = \
            region_yields(df_bkg[df_bkg["group"] == gname])
    Y_bkg = region_yields(df_bkg)
    rows["TOTAL background"] = Y_bkg
    sig_masses = sorted(np.unique(df_sig["mass_point"].round().astype(int)))
    Y_sig = {}
    for m in sig_masses:
        Y_sig[m] = region_yields(df_sig[np.isclose(df_sig["mass_point"], m)])
        rows[f"signal mA={m} GeV"] = Y_sig[m]
    Y_data = region_yields(df_data)
    if BLIND_SR:
        Y_data["A"] = (np.nan, np.nan)
    rows["data (1/3 sample)"] = Y_data
    # print_yield_table(rows, f"Yields (DNN1 >= {CUT1}, DNN2 >= {CUT2} -> A); lumi {LUMI} fb^-1")
    print_yield_table(rows, f"Yields{tag} (DNN1 >= {CUT1}, DNN2 >= {CUT2} -> A); lumi {LUMI} fb^-1")

    # --- closure on MC
    cl = abcd_closure(Y_bkg)
    print("\nMC closure test (background only):")
    if cl is None:
        print("  a control region is empty, cannot test closure")
    else:
        print(f"  N_A (MC)            = {cl['A']:.4g} +- {cl['A_err']:.2g}")
        print(f"  N_B*N_C/N_D (pred.) = {cl['pred']:.4g} +- {cl['pred_err']:.2g}")
        print(f"  non-closure         = {100 * cl['nonclosure']:+.1f} %   (pull {cl['pull']:+.2f} sigma)")

    # --- data driven estimate
    (B, _), (C, _), (D, _) = (Y_data[r] for r in ("B", "C", "D"))
    if min(B, C, D) > 0:
        pred = B * C / D
        err = pred * np.sqrt(1 / B + 1 / C + 1 / D)
        print(f"\nData-driven estimate in A: N_B*N_C/N_D = {pred:.4g} +- {err:.2g} (Poisson)")
        print(f"  MC background in A for comparison: {Y_bkg['A'][0]:.4g}")

    # --- signal contamination and sensitivity
    print("\nSignal / background per region (contamination of the control regions) and S/sqrt(B) in A:")
    for m, Y in Y_sig.items():
        frac = {r: (Y[r][0] / Y_bkg[r][0] if Y_bkg[r][0] > 0 else np.nan) for r in REGIONS}
        sob = Y["A"][0] / np.sqrt(Y_bkg["A"][0]) if Y_bkg["A"][0] > 0 else np.nan
        print(f"  mA={m:3d}: S/B  A {frac['A']:.3g}  B {frac['B']:.3g}  C {frac['C']:.3g}  "
              f"D {frac['D']:.3g}   S/sqrt(B)(A) = {sob:.3g}")

    # --- CSV
    recs = []
    for name, Y in rows.items():
        recs.append({"sample": name, **{f"N_{r}": Y[r][0] for r in REGIONS},
                     **{f"err_{r}": Y[r][1] for r in REGIONS}})
    pd.DataFrame(recs).to_csv(out_csv, index=False)
    print(f"\nSaved yield table: {out_csv}")
    return {"closure": cl, "Y_bkg": Y_bkg, "Y_sig": Y_sig, "Y_data": Y_data}



def asimov_Z(s, b, sb=0.0):
    """Asimov significance with background uncertainty sb (Cowan et al.)."""
    if s <= 0 or b <= 0:
        return 0.0
    if sb <= 0:
        return np.sqrt(2 * ((s + b) * np.log(1 + s / b) - s))
    v = sb ** 2
    t1 = (s + b) * np.log((s + b) * (b + v) / (b ** 2 + (s + b) * v))
    t2 = (b ** 2 / v) * np.log(1 + v * s / (b * (b + v)))
    return np.sqrt(max(2 * (t1 - t2), 0.0))


def _yields(d, t1, t2):
    s1, s2, w = d["DNN1"].to_numpy(), d["DNN2"].to_numpy(), d["w_phys"].to_numpy(float)
    ok = np.isfinite(s1) & np.isfinite(s2)
    m = {"A": (s1 >= t1) & (s2 >= t2), "B": (s1 >= t1) & (s2 < t2),
         "C": (s1 < t1) & (s2 >= t2),  "D": (s1 < t1) & (s2 < t2)}
    return {r: (w[ok & k].sum(), np.sqrt((w[ok & k] ** 2).sum()), int((ok & k).sum()))
            for r, k in m.items()}


# def scan_cuts(df_sig_m, df_bkg, grid=np.arange(0.50, 0.96, 0.05),
#               min_raw=20, max_contam=0.10):
#     rows = []
#     for t1 in grid:
#         for t2 in grid:
#             Yb, Ys = _yields(df_bkg, t1, t2), _yields(df_sig_m, t1, t2)
#             (A, sA, _), (B, sB, nB), (C, sC, nC), (D, sD, nD) = (Yb[r] for r in REGIONS)
#             if min(nB, nC, nD) < min_raw or min(B, C, D) <= 0:
#                 continue
#             contam = max(Ys[r][0] / Yb[r][0] for r in "BCD")
#             if contam > max_contam:
#                 continue
#             pred = B * C / D
#             s_pred = pred * np.sqrt((sB / B) ** 2 + (sC / C) ** 2 + (sD / D) ** 2)
#             # inside scan_cuts, after computing pred, s_pred:
#             # if abs((A - pred) / pred) > 0.2 or abs(A - pred) > 2 * s_pred:
#             #     continue
#             sigma_b = np.hypot(s_pred, A - pred)          # stat + non-closure
#             rows.append({"t1": t1, "t2": t2, "S_A": Ys["A"][0], "pred_A": pred,
#                          "MC_A": A, "nonclosure": (A - pred) / pred, "contam": contam,
#                          "Z": asimov_Z(Ys["A"][0], pred, sigma_b)})
#     return pd.DataFrame(rows).sort_values("Z", ascending=False)


def diagnose(df_bkg, t1, t2, label=""):
    ok = np.isfinite(df_bkg["DNN1"]) & np.isfinite(df_bkg["DNN2"])
    d = df_bkg[ok]
    x, y, w = d["DNN1"].to_numpy(), d["DNN2"].to_numpy(), d["w_phys"].to_numpy(float)
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    corr = np.average((x - mx) * (y - my), weights=w) / np.sqrt(
        np.average((x - mx) ** 2, weights=w) * np.average((y - my) ** 2, weights=w))
    print(f"[{label}] weighted corr(DNN1, DNN2) = {corr:+.3f}")
    for q in (0.5, 0.8, 0.9, 0.95, 0.99):
        qx, qy = np.quantile(x, q), np.quantile(y, q)
        print(f"   bkg quantile {q:.2f}: DNN1 {qx:.3f}, DNN2 {qy:.3f}")
    Y = _yields(d, t1, t2)
    print("   raw MC counts A/B/C/D:", [Y[r][2] for r in REGIONS],
          "  weighted:", [round(Y[r][0], 3) for r in REGIONS])


# SCAN_COLS = ["t1", "t2", "S_A", "pred_A", "MC_A", "nonclosure", "pull_closure",
#              "contam", "nB", "nC", "nD", "ok", "Z"]

# def scan_cuts(df_sig_m, df_bkg, grid=np.arange(0.50, 0.96, 0.05),
#               min_raw=20, max_contam=0.10, max_nonclosure=0.2):
#     rows = []
#     for t1 in grid:
#         for t2 in grid:
#             Yb, Ys = _yields(df_bkg, t1, t2), _yields(df_sig_m, t1, t2)
#             (A, sA, _), (B, sB, nB), (C, sC, nC), (D, sD, nD) = (Yb[r] for r in REGIONS)
#             if min(B, C, D) <= 0:
#                 continue
#             contam = max(Ys[r][0] / Yb[r][0] for r in "BCD")
#             pred = B * C / D
#             s_pred = pred * np.sqrt((sB / B) ** 2 + (sC / C) ** 2 + (sD / D) ** 2)
#             nonclosure = (A - pred) / pred
#             print("t1, t2: ", t1, t2, "Contamination: ", contam, "Min Raw events in BCD: ", min(nB, nC, nD), "Non-closure: ", abs(nonclosure), "|A-pred|: ", abs(A-pred))
#             ok = (min(nB, nC, nD) >= min_raw and contam <= max_contam
#                   and abs(nonclosure) <= max_nonclosure and abs(A - pred) <= 2 * s_pred)
#             sigma_b = np.hypot(s_pred, A - pred)
#             rows.append({"t1": t1, "t2": t2, "S_A": Ys["A"][0], "pred_A": pred, "MC_A": A,
#                          "nonclosure": nonclosure, "pull_closure": (A - pred) / np.hypot(sA, s_pred),
#                          "contam": contam, "nB": nB, "nC": nC, "nD": nD, "ok": ok,
#                          "Z": asimov_Z(Ys["A"][0], pred, sigma_b) if ok else np.nan})
#     df = pd.DataFrame(rows, columns=SCAN_COLS)
#     return df.sort_values(["ok", "Z"], ascending=[False, False])


SCAN_COLS = ["t1", "t2", "S_A", "pred_A", "MC_A", "nonclosure", "pull_closure",
             "rel_unc", "contam", "nB", "nC", "nD", "base_ok", "Z"]

# def scan_cuts(df_sig_m, df_bkg, grid=np.arange(0.50, 0.96, 0.05),
#               min_raw=1000, max_contam=0.10):
#     rows = []
#     for t1 in grid:
#         for t2 in grid:
#             Yb, Ys = _yields(df_bkg, t1, t2), _yields(df_sig_m, t1, t2)
#             (A, sA, _), (B, sB, nB), (C, sC, nC), (D, sD, nD) = (Yb[r] for r in REGIONS)
#             if min(B, C, D) <= 0:
#                 continue
#             contam = max(Ys[r][0] / Yb[r][0] for r in "BCD")
#             pred = B * C / D
#             s_pred = pred * np.sqrt((sB / B) ** 2 + (sC / C) ** 2 + (sD / D) ** 2)
#             sigma_b = np.hypot(s_pred, A - pred)               # stat + non-closure
#             base_ok = min(nB, nC, nD) >= min_raw and contam <= max_contam
#             rows.append({"t1": t1, "t2": t2, "S_A": Ys["A"][0], "pred_A": pred, "MC_A": A,
#                          "nonclosure": (A - pred) / pred,
#                          "pull_closure": (A - pred) / np.hypot(sA, s_pred),
#                          "rel_unc": sigma_b / pred, "contam": contam,
#                          "nB": nB, "nC": nC, "nD": nD, "base_ok": base_ok,
#                          "Z": asimov_Z(Ys["A"][0], pred, sigma_b) if base_ok else np.nan})
#     return pd.DataFrame(rows, columns=SCAN_COLS)


def scan_cuts(df_sig_m, df_bkg, grid=np.arange(0.20, 0.85, 0.05),
              min_raw=1000, max_contam=0.1, min_sig_eff=None, sig_total=None):
    """min_sig_eff: optional minimum fraction of signal yield kept in region A
                    (e.g. 0.80); None disables it.
       sig_total  : signal yield before any cut. If None, it is taken as the
                    sum of the signal yields over all regions."""
    rows = []
    for t1 in grid:
        for t2 in grid:
            Yb, Ys = _yields(df_bkg, t1, t2), _yields(df_sig_m, t1, t2)
            (A, sA, _), (B, sB, nB), (C, sC, nC), (D, sD, nD) = (Yb[r] for r in REGIONS)
            if min(B, C, D) <= 0:
                continue
            contam = max(Ys[r][0] / Yb[r][0] for r in "BCD")
            tot = sig_total if sig_total is not None else sum(Ys[r][0] for r in REGIONS)
            sig_eff = Ys["A"][0] / tot if tot > 0 else np.nan
            pred = B * C / D
            s_pred = pred * np.sqrt((sB / B) ** 2 + (sC / C) ** 2 + (sD / D) ** 2)
            sigma_b = np.hypot(s_pred, A - pred)               # stat + non-closure
            base_ok = min(nB, nC, nD) >= min_raw and contam <= max_contam
            if min_sig_eff is not None:
                base_ok = base_ok and sig_eff >= min_sig_eff
            rows.append({"t1": t1, "t2": t2, "S_A": Ys["A"][0], "sig_eff": sig_eff,
                         "pred_A": pred, "MC_A": A,
                         "nonclosure": (A - pred) / pred,
                         "pull_closure": (A - pred) / np.hypot(sA, s_pred),
                         "rel_unc": sigma_b / pred, "contam": contam,
                         "nB": nB, "nC": nC, "nD": nD, "base_ok": base_ok,
                         "Z": asimov_Z(Ys["A"][0], pred, sigma_b) if base_ok else np.nan})
    return pd.DataFrame(rows, columns=SCAN_COLS)

def select_cuts(scan, start=0.20, step=0.05, max_syst=0.50, max_rel_unc=None,
                use_closure=True):
    """Return (best_row, limit_used) or (None, None).
    max_syst    : hard boundary on |non-closure|, the largest systematic you accept
    max_rel_unc : optional boundary on the total relative background uncertainty
    use_closure : if False, the non-closure criterion is ignored entirely
                  (limit_used is returned as None in that case)"""
    ok = scan[scan["base_ok"]]

    def best(sel):
        if max_rel_unc is not None:
            sel = sel[sel["rel_unc"] <= max_rel_unc]
        return sel.sort_values("Z", ascending=False).iloc[0] if len(sel) else None

    # Closure criterion off: single pass, no limit relaxation
    if not use_closure:
        row = best(ok)
        return (row, None) if row is not None else (None, None)

    lim = start
    while lim <= max_syst + 1e-9:
        row = best(ok[ok["nonclosure"].abs() <= lim])
        if row is not None:
            return row, round(lim, 2)
        lim += step
    return None, None

# --------------------------------------------------
# Plotting helpers
# --------------------------------------------------
def cms_label(ax, status="preliminary"):
    ax.text(0.0, 1.02, "CMS", transform=ax.transAxes, fontweight="bold", fontsize=14)
    ax.text(0.10, 1.02, status, transform=ax.transAxes, style="italic", fontsize=11)
    ax.text(1.0, 1.02, f"2024 ({LUMI} fb$^{{-1}}$)", transform=ax.transAxes,
            ha="right", fontsize=11)


def get_binning(obs, *dfs):
    if obs in PLOT_CONFIG:
        cfg = PLOT_CONFIG[obs]
        return np.linspace(*cfg["range"], cfg["nbins"] + 1), cfg.get("xlabel", obs)
    vals = np.concatenate([d[obs].to_numpy(dtype=float) for d in dfs if len(d)])
    vals = vals[np.isfinite(vals) & (vals != -999.0)]
    lo, hi = np.percentile(vals, [0.5, 99.5]) if len(vals) else (0.0, 1.0)
    if hi <= lo:
        hi = lo + 1.0
    return np.linspace(lo, hi, 31), obs


def values_weights(df, obs, bins, overflow):
    x = df[obs].to_numpy(dtype=float)
    w = df["w_phys"].to_numpy(dtype=float)
    ok = np.isfinite(x) & (x != -999.0)
    x, w = x[ok], w[ok]
    if overflow:
        x = np.clip(x, bins[0], bins[-1] - 1e-9)
    return x, w


def stacked_plot_matplotlib(fname, obs, xlabel, bins, bkg, sigs, data, cut=None, region_label=None,
                 overflow=False, logy=True):
    """bkg, data: DataFrames (already region-filtered, data may be None); sigs: {mass: DataFrame}."""
    edges = np.asarray(bins)
    centers = 0.5 * (edges[1:] + edges[:-1])
    fig, (ax, rax) = plt.subplots(2, 1, figsize=(8, 7), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})

    base = np.zeros(len(centers))
    for gname, info in GROUPS.items():
        x, w = values_weights(bkg[bkg["group"] == gname], obs, edges, overflow)
        h, _ = np.histogram(x, edges, weights=w)
        ax.stairs(base + h, edges, baseline=base, fill=True, color=info["color"], label=gname)
        base = base + h
    xb, wb = values_weights(bkg, obs, edges, overflow)
    h_tot, _ = np.histogram(xb, edges, weights=wb)
    err_tot = np.sqrt(np.histogram(xb, edges, weights=wb ** 2)[0])
    ax.stairs(h_tot + err_tot, edges, baseline=np.maximum(h_tot - err_tot, 0), fill=True,
              color="gray", alpha=0.35, hatch="////", label="MC stat. unc.")

    for m, d in sigs.items():
        xs, ws = values_weights(d, obs, edges, overflow)
        hs, _ = np.histogram(xs, edges, weights=ws)
        ax.stairs(hs, edges, color=MASS_COLORS.get(m, None), lw=2, label=f"signal $m_A$={m} GeV")

    if data is not None and len(data):
        xd, wd = values_weights(data, obs, edges, overflow)
        hd, _ = np.histogram(xd, edges, weights=wd)
        ax.errorbar(centers, hd, yerr=np.sqrt(hd), fmt="ko", ms=4, label="data")
        with np.errstate(divide="ignore", invalid="ignore"):
            ratio = np.where(h_tot > 0, hd / h_tot, np.nan)
            rerr = np.where(h_tot > 0, np.sqrt(hd) / h_tot, np.nan)
        rax.errorbar(centers, ratio, yerr=rerr, fmt="ko", ms=4)
    with np.errstate(divide="ignore", invalid="ignore"):
        band = np.where(h_tot > 0, err_tot / h_tot, 0)
    rax.stairs(1 + band, edges, baseline=1 - band, fill=True, color="gray", alpha=0.35)
    rax.axhline(1.0, color="r", ls="--")
    rax.set_ylim(0, 2)
    rax.set_ylabel("Data / MC")
    rax.set_xlabel(xlabel)

    if cut is not None:
        ax.axvline(cut, color="k", ls=":", lw=1.5)
        rax.axvline(cut, color="k", ls=":", lw=1.5)
    if logy:
        ax.set_yscale("log")
        ymax = max(h_tot.max() if len(h_tot) else 1, 1e-3)
        ax.set_ylim(max(ymax * 1e-6, 1e-3), ymax * 200)
    ax.set_ylabel("Events")
    ax.set_xlim(edges[0], edges[-1])
    if region_label:
        ax.text(0.03, 0.95, region_label, transform=ax.transAxes, va="top", fontsize=12)
    ax.legend(ncol=2, fontsize=9, loc="upper right")
    cms_label(ax)
    fig.savefig(fname + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(fname + ".pdf", bbox_inches="tight")
    plt.close(fig)

def stacked_plot(fname, obs, xlabel, bins, bkg, sigs, data, cut=None,
                 region_label=None, overflow=False, logy=True):
    rsp.stacked_plot_root(fname, obs, xlabel, bins, bkg, sigs, data,
                          list(GROUPS), LUMI, cut=cut, region_label=region_label,
                          overflow=overflow, logy=logy)

def plot_plane(df_bkg, df_sig, fname, CUT1, CUT2, bins=40):
    """DNN1 vs DNN2 plane for background and each plotted signal mass, with the cuts."""
    panels = [("Background", df_bkg)] + [
        (f"Signal $m_A$ = {m} GeV", df_sig[np.isclose(df_sig["mass_point"], m)])
        for m in PLOT_MASSES]
    fig, axs = plt.subplots(1, len(panels), figsize=(5.2 * len(panels), 4.8),
                            sharex=True, sharey=True)
    for ax, (title, d) in zip(np.atleast_1d(axs), panels):
        h, xe, ye = np.histogram2d(d["DNN1"], d["DNN2"], bins=bins, range=[[0, 1], [0, 1]],
                                   weights=d["w_phys"])
        h = np.ma.masked_less_equal(h, 0)
        pc = ax.pcolormesh(xe, ye, h.T, norm=LogNorm(), cmap="viridis")
        fig.colorbar(pc, ax=ax, label="weighted events")
        ax.axvline(CUT1, color="r", ls="--")
        ax.axhline(CUT2, color="r", ls="--")
        for r, (x, y) in {"A": (0.85, 0.85), "B": (0.85, 0.35), "C": (0.35, 0.85),
                          "D": (0.35, 0.35)}.items():
            ax.text(x, y, r, color="w", ha="center", va="center", fontsize=18, fontweight="bold",
                    bbox=dict(facecolor="k", alpha=0.35, lw=0))
        ax.set_title(title)
        ax.set_xlabel("DNN1 score")
    np.atleast_1d(axs)[0].set_ylabel("DNN2 score")
    fig.tight_layout()
    fig.savefig(fname + ".png", dpi=200)
    fig.savefig(fname + ".pdf")
    plt.close(fig)


def weighted_roc(y, score, w):
    order = np.argsort(-score, kind="stable")
    y, w = y[order], w[order]
    tps, fps = np.cumsum(w * (y == 1)), np.cumsum(w * (y == 0))
    tpr = np.concatenate([[0.0], tps / tps[-1]])
    fpr = np.concatenate([[0.0], fps / fps[-1]])
    return fpr, tpr, float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))


def plot_roc(df_sig, df_bkg, fname):
    fig, ax = plt.subplots(figsize=(8, 7))
    for m in PLOT_MASSES:
        s = df_sig[np.isclose(df_sig["mass_point"], m)]
        for col, ls in (("DNN1", "-"), ("DNN2", "--")):
            ok_s, ok_b = np.isfinite(s[col]), np.isfinite(df_bkg[col])
            score = np.concatenate([s.loc[ok_s, col], df_bkg.loc[ok_b, col]])
            y = np.concatenate([np.ones(ok_s.sum()), np.zeros(ok_b.sum())])
            w = np.concatenate([s.loc[ok_s, "w_phys"], df_bkg.loc[ok_b, "w_phys"]])
            fpr, tpr, auc = weighted_roc(y, score, np.abs(w))
            ax.plot(tpr, 1 - fpr, ls=ls, color=MASS_COLORS.get(m),
                    label=f"{col}, $m_A$={m} GeV (AUC {auc:.3f})")
    ax.plot([0, 1], [1, 0], ":", color="gray")
    ax.set_xlabel("Signal efficiency")
    ax.set_ylabel("Background rejection")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname + ".png", dpi=200)
    plt.close(fig)


MASS_LO, MASS_HI = 10.0, 70.0

def apply_mass_window(df, lo=MASS_LO, hi=MASS_HI, col="CMS_hgg_mass"):
    m = df[col].to_numpy(dtype=float)
    return df[(m >= lo) & (m < hi)]

def make_all_plots(df_sig, df_bkg, df_data, variables, CUT1, CUT2):
    os.makedirs(PLOT_DIR, exist_ok=True)
    sigs_all = {m: df_sig[np.isclose(df_sig["mass_point"], m)] for m in PLOT_MASSES}

    plot_plane(df_bkg, df_sig, PLOT_DIR + "DNN1_vs_DNN2_plane", CUT1=CUT1, CUT2=CUT2)
    plot_roc(df_sig, df_bkg, PLOT_DIR + "ROC_DNN")

    # 1D score distributions (all events); data only outside the blinded signal region
    for col, cut in (("DNN1", CUT1), ("DNN2", CUT2)):
        edges = np.linspace(0, 1, 26)
        # when blinding, show data only for the other score being below its cut (regions B/D, C/D)
        other = "DNN2" if col == "DNN1" else "DNN1"
        other_cut = CUT2 if col == "DNN1" else CUT1
        d = df_data[df_data[other] < other_cut] if BLIND_SR else df_data
        # label = f"{other} < {other_cut}" if BLIND_SR else None
        label = f"{other} < {other_cut:.2f}" if BLIND_SR else None
        # MC in the same selection as the data so that the ratio is meaningful
        b = df_bkg[df_bkg[other] < other_cut] if BLIND_SR else df_bkg
        sg = {m: (x[x[other] < other_cut] if BLIND_SR else x) for m, x in sigs_all.items()}
        stacked_plot(PLOT_DIR + f"{col}_score", col, f"{col} score", edges, b, sg, d,
                     cut=cut, region_label=label)

    # input variables in each region
    for obs in variables:
        bins, xlabel = get_binning(obs, df_bkg, df_data)
        overflow = "pt" in obs.lower()
        for r in REGIONS:
            b = df_bkg[df_bkg["region"] == r]
            d = df_data[df_data["region"] == r]
            if BLIND_SR and r == "A":
                d = None
            sg = {m: x[x["region"] == r] for m, x in sigs_all.items()}
            stacked_plot(PLOT_DIR + f"{obs}_region{r}", obs, xlabel, bins, b, sg, d,
                         region_label=f"Region {r}", overflow=overflow)
        print(f"plotted {obs}")


# --------------------------------------------------
# Main
# --------------------------------------------------
# def main():
#     from disco_inference import load_model

#     model, features = load_model(MODEL_FILE)
#     print(f"Loaded {MODEL_FILE}; {len(features)} input features")

#     extra = ["weight", "evt_wgt", "CMS_hgg_mass"]
#     print("Loading signal...")
#     df_sig = load_rntuple(SIG_FILE, features + extra + ["mass_point"])
#     print("Loading background...")
#     df_bkg = load_rntuple(BKG_FILE, features + extra + ["process_id"])
#     print("Loading data...")
#     files = get_data_files()
#     idx = get_random_indices(files, fraction=fraction, seed=12345)
#     df_data = load_selected_data(files, idx, features + ["mass"])
#     df_data = df_data.rename(columns={"mass": "CMS_hgg_mass"})

#     for name, df in (("signal", df_sig), ("background", df_bkg), ("data", df_data)):
#         add_scores(df, model, features)
#         add_regions(df)
#         print(f"{name}: {len(df)} events, region counts: "
#               f"{df['region'].value_counts().sort_index().to_dict()}")

#     add_physical_weights(df_sig, df_bkg, df_data)
#     df_sig.to_parquet(OUT_SIGNAL, index=False)
#     df_bkg.to_parquet(OUT_BKG, index=False)
#     df_data.to_parquet(OUT_DATA, index=False)

#     os.makedirs(PLOT_DIR, exist_ok=True)
#     abcd_report(df_sig, df_bkg, df_data, PLOT_DIR + "ABCD_yields.csv")
#     make_all_plots(df_sig, df_bkg, df_data, features + ["CMS_hgg_mass"])
#     # make_all_plots(df_sig, df_bkg, df_data, features)
#     print("Inference and ABCD analysis completed!")


def main():
    global PLOT_DIR, PLOT_MASSES, MASS_COLORS, CUT1, CUT2 
    from disco_inference import load_model

    model, features = load_model(MODEL_FILE)
    print(f"Loaded {MODEL_FILE}; {len(features)} input features")
    assert "mass_point" in features, "model is not parametric"
    base_feats = [f for f in features if f != "mass_point"]

    extra = ["weight", "evt_wgt", "CMS_hgg_mass"]
    print("Loading signal...")
    df_sig = load_rntuple(SIG_FILE, base_feats + extra + ["mass_point"])
    print("Loading background...")
    df_bkg = load_rntuple(BKG_FILE, base_feats + extra + ["process_id"])
    print("Loading data...")
    files = get_data_files()
    idx = get_random_indices(files, fraction=fraction, seed=12345)
    df_data = load_selected_data(files, idx, base_feats + ["mass", "mass_point"])
    df_data = df_data.rename(columns={"mass": "CMS_hgg_mass"})

    # placeholder so the column exists; overwritten for every hypothesis below
    df_bkg["mass_point"] = 0.0
    df_data["mass_point"] = 0.0

    add_physical_weights(df_sig, df_bkg, df_data)

    # signal: each event scored once with its own mass_point
    add_scores(df_sig, model, features)

    # masses = np.unique(df_sig["mass_point"].to_numpy())        # the 11 signal mass points
    masses = np.array([12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60])   # for testing
    print("Mass points:", masses)
    summary = []

    m = 35
    add_scores(df_bkg, model, features, mass=m)
    add_scores(df_data, model, features, mass=m)      # optional, data not needed for this check

    for t in (0.7, 0.5):
        diagnose(df_bkg, t, t, label=f"m={m}, fixed mass, cuts {t}")

    # shuffled-mass version: mimics training, where each background event had a random mass
    rng = np.random.default_rng(1)
    df_mix = df_bkg.copy()
    masses_train = [12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]   # same set of masses used in training
    df_mix["mass_point"] = rng.choice(masses_train, size=len(df_mix))   # same set of masses used in training
    add_scores(df_mix, model, features)               # no mass override: keeps the shuffled column
    diagnose(df_mix, 0.7, 0.7, label="shuffled mass (training-like)")

    REGION_COL = "region"      # <- whatever add_regions() writes

    REGIONS = ("A", "B", "C", "D")
    bkg_reg = {r: {} for r in REGIONS}
    bkg_reg_full = {r: {} for r in REGIONS}
    sig_reg = {r: {} for r in REGIONS}

    for m in masses:
        mtag = f"M{int(round(m))}"
        print(f"\n{'=' * 60}\n  Hypothesis m_A = {m:g} GeV\n{'=' * 60}")

        # background + data: mass_point fixed to m
        for df in (df_bkg, df_data):
            add_scores(df, model, features, mass=m)

        df_sig_m = df_sig[np.isclose(df_sig["mass_point"], m)]

        # per-mass outputs
        PLOT_DIR = f"{PLOT_DIR_BASE}{mtag}/"
        PLOT_MASSES, MASS_COLORS = [m], {m: "tab:orange"}
        os.makedirs(PLOT_DIR, exist_ok=True)

        # scan = scan_cuts(df_sig_m, df_bkg)
        # scan.to_csv(PLOT_DIR + "cut_scan.csv", index=False)     # after PLOT_DIR is set
        # best = scan.iloc[0]
        # CUT1, CUT2 = float(best.t1), float(best.t2)

        # scan = scan_cuts(df_sig_m, df_bkg)
        # scan.to_csv(PLOT_DIR + "cut_scan.csv", index=False)
        # good = scan[scan["ok"]]
        # if good.empty:
        #     if len(scan):
        #         w = scan.iloc[(scan["nonclosure"].abs()).argsort()[:1]].iloc[0]
        #         print(f"  NO closing cut pair; best closure is {100 * w.nonclosure:+.0f}% "
        #               f"at t1={w.t1:.2f}, t2={w.t2:.2f}")
        #     else:
        #         print("  scan empty (control regions empty everywhere)")
        #     # summary.append({"mass": m, "CUT1": np.nan, "CUT2": np.nan})
        #     w = scan.iloc[scan["nonclosure"].abs().argsort()[:1]].iloc[0] if len(scan) else None
        #     summary.append({"mass": m, "CUT1": np.nan, "CUT2": np.nan,
        #                     "best_nonclosure": w.nonclosure if w is not None else np.nan})
        #     continue
        # best = good.iloc[0]
        # CUT1, CUT2 = float(best.t1), float(best.t2)

        min_raw = 1000
        if m <= 20:
            min_raw = 200

        min_sig_eff = 0.7
        if m==20:
            min_sig_eff = 0.4
        elif m < 20:
            min_sig_eff = 0.2
        # scan = scan_cuts(df_sig_m, df_bkg, min_raw = min_raw)
        grid = np.arange(0.20, 0.75, 0.05) if m == 20 else np.arange(0.2, 0.75, 0.05)
        scan = scan_cuts(df_sig_m, df_bkg, min_raw = min_raw ,min_sig_eff=min_sig_eff, grid=grid)
        scan.to_csv(PLOT_DIR + "cut_scan.csv", index=False)

        best, nc_limit = select_cuts(scan, start=0.20, step=0.05, max_syst=0.50, use_closure=True)
        if best is None:
            ok = scan[scan["base_ok"]]
            w = ok.iloc[ok["nonclosure"].abs().argsort()[:1]].iloc[0] if len(ok) else None
            print(f"  skipped: no pair within |non-closure| <= 0.50 "
                  f"(best {100 * w.nonclosure:+.0f}%)" if w is not None else "  skipped: no valid pair")
            # summary.append({"mass": m, "CUT1": np.nan, "CUT2": np.nan, "nc_limit": np.nan,
            #                 "best_nonclosure": w.nonclosure if w is not None else np.nan})
            summary.append({"mass": m, "CUT1": np.nan, "CUT2": np.nan if w is not None else np.nan})
            continue

        CUT1, CUT2 = float(best.t1), float(best.t2)
        # print(f"  cuts {CUT1:.2f}/{CUT2:.2f}, closure limit used {nc_limit:.2f}, "
        #       f"non-closure {100 * best.nonclosure:+.0f}%, Z = {best.Z:.3g}")
        print(f"  cuts {CUT1:.2f}/{CUT2:.2f}, Z = {best.Z:.3g}")

        # for df in (df_bkg, df_data, df_sig):
        #     add_regions(df, CUT1, CUT2)                          # must pass cuts explicitly
        #     cols = ["CMS_hgg_mass", "w_phys"]
        #     bkg_D[m] = apply_mass_window(df_bkg.loc[df_bkg[REGION_COL] == "D", cols]).copy()
        #     sig_D[m] = apply_mass_window(df_sig_m.loc[df_sig_m[REGION_COL] == "D", cols]).copy()
        # df_sig_m = df_sig[np.isclose(df_sig["mass_point"], m)]   # re-take after regions changed

        for df in (df_bkg, df_data, df_sig):
            add_regions(df, CUT1, CUT2)                          # must pass cuts explicitly
        df_sig_m = df_sig[np.isclose(df_sig["mass_point"], m)]   # re-take after regions changed

        cols = ["CMS_hgg_mass", "w_phys"]
        for r in REGIONS:
            bkg_reg[r][m] = apply_mass_window(df_bkg[df_bkg["region"] == r])[cols].copy()
            bkg_reg_full[r][m] = df_bkg[df_bkg["region"] == r][cols].copy()
            sig_reg[r][m] = apply_mass_window(df_sig_m[df_sig_m["region"] == r])[cols].copy()

        df_sig_m.to_parquet(f"{parquet_dir}/signal_scored_DNN_{mtag}.parquet", index=False)
        df_bkg.to_parquet(f"{parquet_dir}/background_scored_DNN_{mtag}.parquet", index=False)
        df_data.to_parquet(f"{parquet_dir}/data_scored_DNN_{mtag}.parquet", index=False)
        # df_data[df_data["region"] != "A"].to_parquet(f"{parquet_dir}/data_scored_DNN_{mtag}.parquet", index=False)

        # res = abcd_report(df_sig_m, df_bkg, df_data, PLOT_DIR + "ABCD_yields.csv", CUT1, CUT2)
        # --- full range (scan and cuts were chosen on this)
        res = abcd_report(df_sig_m, df_bkg, df_data,
                        PLOT_DIR + "ABCD_yields.csv", CUT1, CUT2, tag=" [full range]")

        # --- same cuts, restricted to 10 < m_gg < 70 GeV (matches the plots)
        res_win = abcd_report(apply_mass_window(df_sig_m),
                            apply_mass_window(df_bkg),
                            apply_mass_window(df_data),
                            PLOT_DIR + "ABCD_yields_mgg10_70.csv", CUT1, CUT2,
                            tag=" [10 < m_gg < 70 GeV]")

        # make_all_plots(df_sig_m, df_bkg, df_data, features + ["CMS_hgg_mass"], CUT1, CUT2)

        def _summ(res, m, suffix):
            cl = res["closure"] or {}
            Ys, Yb = res["Y_sig"][int(round(m))], res["Y_bkg"]
            return {
                f"S_A{suffix}": Ys["A"][0],
                f"B_A_MC{suffix}": Yb["A"][0],
                f"S_over_sqrtB{suffix}": Ys["A"][0] / np.sqrt(Yb["A"][0]) if Yb["A"][0] > 0 else np.nan,
                f"pred_A{suffix}": cl.get("pred", np.nan),
                f"nonclosure{suffix}": cl.get("nonclosure", np.nan),
                f"pull{suffix}": cl.get("pull", np.nan),
            }

        summary.append({"mass": m, "CUT1": CUT1, "CUT2": CUT2,
                        **_summ(res, m, ""), **_summ(res_win, m, "_win")})
        make_all_plots(df_sig_m, df_bkg, df_data, features + ["CMS_hgg_mass"], CUT1, CUT2)
        run_data_abcd(apply_mass_window(df_data), apply_mass_window(df_bkg),PLOT_DIR, base_feats + ["CMS_hgg_mass"], get_binning,tag=f" m_A={m:g}")

        # cl = res["closure"] or {}
        # Ys, Yb = res["Y_sig"][int(round(m))], res["Y_bkg"]
        # summary.append({
        #     "mass": m,
        #     "S_A": Ys["A"][0], "B_A_MC": Yb["A"][0],
        #     "S_over_sqrtB": Ys["A"][0] / np.sqrt(Yb["A"][0]) if Yb["A"][0] > 0 else np.nan,
        #     "pred_A": cl.get("pred", np.nan),
        #     "nonclosure": cl.get("nonclosure", np.nan),
        #     "pull": cl.get("pull", np.nan),
        # })

        # summary.append({
        #     "mass": m,
        #     "CUT1": CUT1, "CUT2": CUT2,                 # <- add these
        #     "S_A": Ys["A"][0], "B_A_MC": Yb["A"][0],
        #     "S_over_sqrtB": Ys["A"][0] / np.sqrt(Yb["A"][0]) if Yb["A"][0] > 0 else np.nan,
        #     "pred_A": cl.get("pred", np.nan),
        #     "nonclosure": cl.get("nonclosure", np.nan),
        #     "pull": cl.get("pull", np.nan),
        # })

    # masses that passed the cut selection (skipped ones are not in bkg_reg)
    done = [m for m in masses if m in bkg_reg["A"]]

    # re-nest {region: {mass: df}} -> {mass: {region: df}}
    bkgs = {m: {r: bkg_reg_full[r][m] for r in REGIONS} for m in done}

    overlay_regions_root(
        PLOT_DIR_BASE + "shape_ABCD",
        obs="CMS_hgg_mass",
        xlabel="m_{#gamma#gamma} [GeV]",
        bins=np.linspace(10, 70, 31),
        bkgs=bkgs,
        lumi=LUMI,
        masses=done,
        regions=REGIONS,
    )
    overlay_regions_root(
        PLOT_DIR_BASE + "shape_ABCD",
        obs="CMS_hgg_mass",
        xlabel="m_{#gamma#gamma} [GeV]",
        bins=np.linspace(10, 70, 31),
        bkgs=bkgs,
        lumi=LUMI,
        masses=done,
        regions=REGIONS,
        logy=False
    )

    overlay_regions_root(
        PLOT_DIR_BASE + "shape_ABCD",
        obs="CMS_hgg_mass",
        xlabel="m_{#gamma#gamma} [GeV]",
        bins=np.linspace(10, 100, 46),
        bkgs=bkgs,
        lumi=LUMI,
        masses=done,
        regions=REGIONS,
        extra_ext = "10to100"
    )
    overlay_regions_root(
        PLOT_DIR_BASE + "shape_ABCD",
        obs="CMS_hgg_mass",
        xlabel="m_{#gamma#gamma} [GeV]",
        bins=np.linspace(10, 100, 46),
        bkgs=bkgs,
        lumi=LUMI,
        masses=done,
        regions=REGIONS,
        logy=False,
        extra_ext = "10to100"
    )

    overlay_regions_root(
        PLOT_DIR_BASE + "shape_ABCD",
        obs="CMS_hgg_mass",
        xlabel="m_{#gamma#gamma} [GeV]",
        bins=np.linspace(10, 70, 31),
        bkgs=bkgs,
        lumi=LUMI,
        masses=done,
        regions=("A", "D"),
    )
    overlay_regions_root(
        PLOT_DIR_BASE + "shape_ABCD",
        obs="CMS_hgg_mass",
        xlabel="m_{#gamma#gamma} [GeV]",
        bins=np.linspace(10, 70, 31),
        bkgs=bkgs,
        lumi=LUMI,
        masses=done,
        regions=("A", "D"),
        logy=False
    )

    overlay_regions_root(
        PLOT_DIR_BASE + "shape_ABCD",
        obs="CMS_hgg_mass",
        xlabel="m_{#gamma#gamma} [GeV]",
        bins=np.linspace(10, 100, 46),
        bkgs=bkgs,
        lumi=LUMI,
        masses=done,
        regions=("A", "D"),
        extra_ext = "10to100"
    )
    overlay_regions_root(
        PLOT_DIR_BASE + "shape_ABCD",
        obs="CMS_hgg_mass",
        xlabel="m_{#gamma#gamma} [GeV]",
        bins=np.linspace(10, 100, 46),
        bkgs=bkgs,
        lumi=LUMI,
        masses=done,
        regions=("A", "D"),
        logy=False,
        extra_ext = "10to100"
    )

    masses_to_overlay = [m for m in (15, 20, 35, 45, 55) if m in bkg_reg["D"]]

    for region in REGIONS:
        overlay_plot_root(
            PLOT_DIR_BASE + f"overlay_mgg_region{region}",
            obs="CMS_hgg_mass",
            xlabel="m_{#gamma#gamma} [GeV]",
            bins=np.linspace(10, 70, 31),
            bkgs=bkg_reg[region],
            sigs=sig_reg[region],
            lumi=LUMI,
            masses=masses_to_overlay,
            region_label=f"Region {region}, 10 < m_{{#gamma#gamma}} < 70 GeV",
            cut=None,
            logy=True,
            normalize=False,
        )

    pd.DataFrame(summary).to_csv(PLOT_DIR_BASE + "summary_all_masses.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False))
    print("Parametric inference and ABCD analysis completed!")

if __name__ == "__main__":
    main()