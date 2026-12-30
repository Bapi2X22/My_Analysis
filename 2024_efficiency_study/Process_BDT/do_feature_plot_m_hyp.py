import uproot
import numpy as np
import awkward as ak
import pandas as pd
import matplotlib.pyplot as plt
import ROOT
import os

Plot_dir = "/eos/user/b/bbapi/www/Analysis_plots/BDT/features_plot/"

dataset_Bkg = uproot.open('Merged_Inputs/merged_bkg_m_hyp.root')['DiphotonTree/Resolved'].arrays()

df_bkg = ak.to_dataframe(dataset_Bkg)

dataset_sig = uproot.open('Merged_Inputs/merged_signal_m_hyp.root')['DiphotonTree/Resolved'].arrays()

df_sig = ak.to_dataframe(dataset_sig)

ROOT.gROOT.SetBatch(True)   # don't pop up hundreds of canvases
ROOT.gStyle.SetOptStat(0)

MASS_POINTS = [12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]


def _make_hist(name, vals, wgts, bins, xmin, xmax):
    h = ROOT.TH1F(name, "", bins, xmin, xmax)
    h.SetDirectory(0)
    h.Sumw2()

    vals = np.ascontiguousarray(vals, dtype=np.float64)
    wgts = np.ascontiguousarray(wgts, dtype=np.float64)
    if len(vals) > 0:
        h.FillN(len(vals), vals, wgts)

    _fold_overflow(h)
    return h


def _draw(feature, sig, bkg, bins, xmin, xmax, outdir, tag, label):
    h_sig = _make_hist(f"h_sig_{feature}_{tag}", sig[feature], sig["evt_wgt"],
                       bins, xmin, xmax)
    h_bkg = _make_hist(f"h_bkg_{feature}_{tag}", bkg[feature], bkg["evt_wgt"],
                       bins, xmin, xmax)

    for h, color in ((h_sig, ROOT.kBlue), (h_bkg, ROOT.kRed)):
        h.SetLineColor(color)
        h.SetFillColorAlpha(color, 0.35)
        h.SetLineWidth(2)

    h_bkg.GetXaxis().SetTitle(feature)
    h_bkg.GetYaxis().SetTitle("Weighted Events")
    h_bkg.SetMaximum(1.3 * max(h_sig.GetMaximum(), h_bkg.GetMaximum()))

    c = ROOT.TCanvas(f"c_{feature}_{tag}", "", 800, 700)
    c.SetLeftMargin(0.15)

    h_bkg.Draw("HIST")
    h_sig.Draw("HIST SAME")

    leg = ROOT.TLegend(0.60, 0.75, 0.88, 0.88)
    leg.SetBorderSize(0)
    leg.AddEntry(h_sig, f"Signal {label}".strip(), "f")
    leg.AddEntry(h_bkg, "Background", "f")
    leg.Draw()

    os.makedirs(outdir, exist_ok=True)
    c.SaveAs(os.path.join(outdir, f"{feature}.png"))
    c.SaveAs(os.path.join(outdir, f"{feature}.pdf"))

    c._keep = (h_sig, h_bkg, leg)   # stop Python garbage-collecting them
    return c, h_sig, h_bkg

def _fold_overflow(h):
    n = h.GetNbinsX()
    for src, dst in ((0, 1), (n + 1, n)):
        content = h.GetBinContent(dst) + h.GetBinContent(src)
        error = np.hypot(h.GetBinError(dst), h.GetBinError(src))
        h.SetBinContent(dst, content)
        h.SetBinError(dst, error)
        h.SetBinContent(src, 0)
        h.SetBinError(src, 0)




def plot_feature_distribution_ROOT(feature, df_sig, df_bkg,
                                   bins=50, xmin=None, xmax=None,
                                   per_mass=False,
                                   mass_points=MASS_POINTS,
                                   tol=0.5,
                                   match_bkg_mass=False):

    # Range from the full samples, so all mass points share the same x-axis
    if xmin is None:
        xmin = min(df_sig[feature].min(), df_bkg[feature].min())
    if xmax is None:
        xmax = max(df_sig[feature].max(), df_bkg[feature].max())
        xmax += 1e-6 * (xmax - xmin)   # keep the max value out of overflow

    if not per_mass:
        return _draw(feature, df_sig, df_bkg, bins, xmin, xmax,
                     Plot_dir, "all", "")

    results = {}
    for mp in mass_points:
        sig = df_sig[np.abs(df_sig["mass_point"] - mp) < tol]
        if sig.empty:
            print(f"[skip] no signal events for mass point {mp}")
            continue

        bkg = df_bkg
        if match_bkg_mass:
            bkg = df_bkg[np.abs(df_bkg["mass_point"] - mp) < tol]

        results[mp] = _draw(feature, sig, bkg, bins, xmin, xmax,
                            os.path.join(Plot_dir, f"M{mp}"),
                            f"M{mp}", f"m_{{A}} = {mp} GeV")
    return results


features = [
    "delphi_bb", "Njets", "delphi_gg", "delphi_bbgg",
    "pT1_by_mbb", "pT2_by_mbb", "pT1_by_mgg", "pT2_by_mgg",
    "n_bJets", "leppt", "lepeta",
    "first_jet_eta", "second_jet_eta", "pholead_eta", "phosublead_eta",
    "first_jet_B", "second_jet_B", "pholead_mvaID", "phosublead_mvaID",
]

for f in features:
    plot_feature_distribution_ROOT(f, df_sig, df_bkg)                  # inclusive

plot_feature_distribution_ROOT("m_hyp", df_sig, df_bkg, per_mass=True, match_bkg_mass=True, xmin=-1.5, xmax=1.5, bins=50)   # per mass

plot_feature_distribution_ROOT("mass_point", df_sig, df_bkg)