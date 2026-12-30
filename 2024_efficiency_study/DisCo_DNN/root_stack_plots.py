"""
PyROOT stacked plots for the DNN / ABCD analysis.

    stacked_plot_root(fname, obs, xlabel, bins, bkg, sigs, data, group_names, lumi, ...)

* MC background: THStack with ONE histogram per background group (W#gamma, Z#gamma, tt#gamma),
  not one per process.
* signal: one line histogram per mass point;  data: points (omit with data=None, e.g. blinded SR).
* stat boxes contain only the yield: one for each signal, one for the data (if drawn) and one
  for each background GROUP, coloured like the histograms.
* Data / MC ratio pad with the MC statistical band (only if data is drawn).

DataFrames need the columns  obs, "w_phys"  and (background only) "group".
Values equal to -999 and non-finite values are dropped, as in the other scripts.
"""
import itertools

import numpy as np
import ROOT

ROOT.gROOT.SetBatch(True)
ROOT.gStyle.SetOptStat(0)

# keys = the strings used in the "group" column / GROUPS dict of the analysis script
GROUP_STYLE = {
    "W$\\gamma$ + jets": ("W#gamma + jets", ROOT.kGreen + 2),
    "Z$\\gamma$ + jets": ("Z#gamma + jets", ROOT.kBlue + 1),
    "t$\\bar{t}\\gamma$ + jets": ("t#bar{t}#gamma + jets", ROOT.kRed + 1),
}
MASS_STYLE = {20: ROOT.kMagenta + 1, 35: ROOT.kOrange + 7, 55: ROOT.kCyan + 1}
_FALLBACK = [ROOT.kViolet + 1, ROOT.kTeal + 3, ROOT.kPink + 7, ROOT.kAzure + 7]
_counter = itertools.count()


# --------------------------------------------------
# helpers
# --------------------------------------------------
def _values_weights(df, obs, edges, overflow):
    x = df[obs].to_numpy(dtype=np.float64)
    w = df["w_phys"].to_numpy(dtype=np.float64)
    ok = np.isfinite(x) & (x != -999.0)
    x, w = x[ok], w[ok]
    if overflow:                                   # put overflow into the last bin
        x = np.clip(x, edges[0], edges[-1] - 1e-9)
    return np.ascontiguousarray(x), np.ascontiguousarray(w)


def _make_hist(name, df, obs, edges, overflow):
    h = ROOT.TH1D(name, "", len(edges) - 1, edges)
    h.Sumw2()
    h.SetDirectory(0)
    x, w = _values_weights(df, obs, edges, overflow)
    if len(x):
        h.FillN(len(x), x, w)
    return h


def _statbox(hist, x1, y1, x2, y2, color, label):
    """Box with a title and the yield only."""
    box = ROOT.TPaveText(x1, y1, x2, y2, "NDC")
    box.SetFillColor(0)
    box.SetFillStyle(0)
    box.SetBorderSize(1)
    box.SetLineColor(color)
    box.SetTextColor(color)
    box.SetTextFont(42)
    box.SetTextSize(0.035)
    box.SetTextAlign(22)
    box.AddText(label)
    box.AddText(f"Yield = {hist.Integral(1, hist.GetNbinsX()):.2f}")
    box.Draw()
    return box


def _slots(n, lo=0.13, hi=0.94):
    """n equal horizontal slots between lo and hi (NDC)."""
    w = (hi - lo) / max(n, 1)
    return [(lo + i * w, lo + (i + 1) * w) for i in range(n)]


def _cms_label(pad, lumi, status="preliminary", x=0.12, y=0.95, is_data=True):
    pad.cd()
    t = ROOT.TLatex()
    t.SetNDC()
    t.SetTextColor(ROOT.kBlack)
    t.SetTextFont(50)
    t.SetTextSize(0.06)
    if is_data:
        t.DrawLatex(x, y, "CMS")
    else:
        t.DrawLatex(x, y, "CMS Simulation")
    if status:
        t.SetTextFont(52)
        t.SetTextSize(0.045)
        if is_data:
            t.DrawLatex(x + 0.11, y, status)
        else:
            t.DrawLatex(x + 0.30, y, status)
    t.SetTextFont(42)
    t.SetTextSize(0.045)
    t.SetTextAlign(31)
    t.DrawLatex(0.95, y, f"2024 ({lumi:g} fb^{{-1}})")
    return t


def _ratio_hists(h_data, h_bkg, uid):
    """Data/MC points and the MC relative statistical band (centred on 1)."""
    h_ratio = h_data.Clone("ratio_" + uid)
    h_unc = h_bkg.Clone("ratiounc_" + uid)
    h_ratio.SetDirectory(0)
    h_unc.SetDirectory(0)
    for i in range(1, h_data.GetNbinsX() + 1):
        d, de = h_data.GetBinContent(i), h_data.GetBinError(i)
        b, be = h_bkg.GetBinContent(i), h_bkg.GetBinError(i)
        if b > 0:
            h_ratio.SetBinContent(i, d / b)
            h_ratio.SetBinError(i, de / b)
            h_unc.SetBinContent(i, 1.0)
            h_unc.SetBinError(i, be / b)
        else:
            for h in (h_ratio, h_unc):
                h.SetBinContent(i, 0.0)
                h.SetBinError(i, 0.0)
    h_ratio.SetMarkerStyle(20)
    h_ratio.SetMarkerSize(0.9)
    h_ratio.SetMarkerColor(ROOT.kBlack)
    h_ratio.SetLineColor(ROOT.kBlack)
    h_unc.SetFillColorAlpha(ROOT.kGray + 1, 0.35)
    h_unc.SetFillStyle(3004)
    h_unc.SetLineColor(ROOT.kGray + 2)
    h_unc.SetMarkerSize(0)
    return h_ratio, h_unc


# --------------------------------------------------
# overlay of total background vs. mass hypothesis
# --------------------------------------------------
# one colour per mass hypothesis (used for BOTH the bkg solid line and the signal dashed line)
OVERLAY_COLORS = [ROOT.kMagenta + 1, ROOT.kOrange + 7, ROOT.kCyan + 1,
                  ROOT.kGreen + 2, ROOT.kBlue + 1, ROOT.kRed + 1]


def _yieldbox(value, x1, y1, x2, y2, color, label, size=0.026):
    """Box with a title and a pre-computed yield (so it is unaffected by normalisation)."""
    box = ROOT.TPaveText(x1, y1, x2, y2, "NDC")
    box.SetFillColor(0)
    box.SetFillStyle(0)
    box.SetBorderSize(1)
    box.SetLineColor(color)
    box.SetTextColor(color)
    box.SetTextFont(42)
    box.SetTextSize(size)
    box.SetTextAlign(22)
    box.AddText(label)
    box.AddText(f"Yield = {value:.2f}")
    box.Draw()
    return box

def overlay_regions_root(fname, obs, xlabel, bins, bkgs, lumi, masses=None,
                         regions=("A", "B", "C", "D"), cut=None, overflow=False,
                         logy=True, status="preliminary", extra_ext = ""):
    """
    Unit-area shape overlay of the regions, ONE CANVAS PER MASS HYPOTHESIS.
    Total background only; colour = region.

    fname    output path prefix; writes <fname>_mA<mass>.png and .pdf
    obs      column name (str) or {mass: column name}
    bkgs     {mass: {region: DataFrame}}, or {region: DataFrame} if the same
             for every mass; needs columns obs, "w_phys"
    masses   mass hypotheses to draw (default: sorted(bkgs); required if bkgs is flat)
    regions  keys of the region dicts, in drawing order (at most len(OVERLAY_COLORS))

    Yield boxes show the un-normalised yields.
    """
    edges = np.ascontiguousarray(bins, dtype=np.float64)
    masses = list(masses) if masses is not None else sorted(bkgs)

    for m in masses:
        uid = str(next(_counter))
        col = obs[m] if isinstance(obs, dict) else obs
        bkg_regions = bkgs[m] if m in bkgs else bkgs
        REGION_COLORS = {
            "A": ROOT.kBlack,
            "B": ROOT.kRed,
            "C": ROOT.kBlue,
            "D": ROOT.kGreen + 2,
        }

        # ---------------- histograms + yields ----------------
        entries = []   # (region, colour, hist, yield)
        for j, r in enumerate(regions):
            # color = OVERLAY_COLORS[j % len(OVERLAY_COLORS)]
            color = REGION_COLORS[r]
            h = _make_hist(f"hb{r}_{uid}", bkg_regions[r], col, edges, overflow)
            y = h.Integral(1, h.GetNbinsX())
            if y > 0:
                h.Scale(1.0 / y)
            h.SetLineColor(color)
            h.SetLineWidth(2)
            h.SetFillStyle(0)
            h.SetMarkerSize(0)
            entries.append((r, color, h, y))

        # ---------------- canvas ----------------
        canvas = ROOT.TCanvas("c_" + uid, "", 1000, 750)
        pad = ROOT.TPad("pad_" + uid, "", 0.0, 0.0, 1.0, 1.0)
        pad.SetLeftMargin(0.12)
        pad.SetRightMargin(0.05)
        pad.SetTopMargin(0.08)
        pad.SetBottomMargin(0.13)
        pad.Draw()
        pad.cd()

        hists = [e[2] for e in entries]
        ymax = max([h.GetMaximum() for h in hists] + [1e-3])
        if logy:
            pad.SetLogy()
            ymin, ytop = ymax * 1e-5, ymax * 1e4    # headroom for the yield boxes
        else:
            ymin, ytop = 0.0, ymax * 1.2

        frame = hists[0]
        frame.SetMinimum(ymin)
        frame.SetMaximum(ytop)
        frame.GetXaxis().SetTitle(xlabel)
        frame.GetXaxis().SetTitleSize(0.05)
        frame.GetXaxis().SetLabelSize(0.045)
        frame.GetYaxis().SetTitle("Normalized events")
        frame.GetYaxis().SetTitleSize(0.05)
        frame.GetYaxis().SetTitleOffset(1.1)
        frame.GetYaxis().SetLabelSize(0.045)
        frame.Draw("HIST")
        for h in hists[1:]:
            h.Draw("HIST SAME")

        cut_line = None
        if cut is not None:
            cut_line = ROOT.TLine(cut, ymin, cut, ytop)
            cut_line.SetLineColor(ROOT.kBlack)
            cut_line.SetLineStyle(3)
            cut_line.SetLineWidth(2)
            cut_line.Draw("SAME")

        # ---------------- yield boxes ----------------
        boxes = []
        for (r, c, _, y), (x1, x2) in zip(entries, _slots(len(entries))):
            boxes.append(_yieldbox(y, x1, 0.84, x2, 0.91, c, f"Bkg (region {r})"))

        latex = ROOT.TLatex()
        latex.SetNDC()
        latex.SetTextFont(42)
        latex.SetTextSize(0.045)
        latex.DrawLatex(0.45, 0.78, f"M_{{A}} = {m} GeV")

        # ---------------- label and save ----------------
        canvas.cd()
        cms = _cms_label(canvas, lumi, status, is_data=False)
        canvas.Modified()
        canvas.Update()
        ext = "linear"
        if logy:
            ext = "logy"
        else:
            ext = "linear"
        reg_ext="ABCD"
        if regions==("A", "B", "C", "D"):
            reg_ext = "ABCD"
        else:
            reg_ext = "AD"
        canvas.SaveAs(f"{fname}_mA{m}_{ext}_{reg_ext}{extra_ext}.png")
        canvas.SaveAs(f"{fname}_mA{m}_{ext}_{reg_ext}{extra_ext}.pdf")

        _keep = (entries, boxes, latex, cut_line, cms, pad)
        canvas.Close()
        del _keep


def overlay_plot_root(fname, obs, xlabel, bins, bkgs, sigs, lumi, masses=None,
                      cut=None, region_label=None, overflow=False, logy=True,
                      normalize=False, status="preliminary"):
    """
    Overlay of the TOTAL background (solid, no fill) and the signal (dashed, same colour)
    for each mass hypothesis. No stack, no data, no ratio pad.

    fname      output path without extension (.png and .pdf are written)
    obs        column name (str) or {mass: column name}, e.g. one DNN score column per mass
               hypothesis of the parametric network
    bkgs       {mass: bkg DataFrame} (already region-filtered) or a single DataFrame
               used for every mass; needs columns obs, "w_phys"
    sigs       {mass: signal DataFrame} (already region-filtered)
    masses     mass hypotheses to draw, in order (default: sorted(sigs))
    normalize  True -> every histogram scaled to unit area (shape comparison);
               the yield boxes always show the un-normalised yields
    """
    uid = str(next(_counter))
    edges = np.ascontiguousarray(bins, dtype=np.float64)
    masses = list(masses) if masses is not None else sorted(sigs)

    # ---------------- histograms + yields ----------------
    entries = []   # (mass, colour, h_bkg, h_sig, yield_bkg, yield_sig)
    for j, m in enumerate(masses):
        color = OVERLAY_COLORS[j % len(OVERLAY_COLORS)]
        col = obs[m] if isinstance(obs, dict) else obs
        bdf = bkgs[m] if isinstance(bkgs, dict) else bkgs

        hb = _make_hist(f"hb{m}_{uid}", bdf, col, edges, overflow)
        hs = _make_hist(f"hs{m}_{uid}", sigs[m], col, edges, overflow)
        yb = hb.Integral(1, hb.GetNbinsX())
        ys = hs.Integral(1, hs.GetNbinsX())

        if normalize:
            if yb > 0:
                hb.Scale(1.0 / yb)
            if ys > 0:
                hs.Scale(1.0 / ys)

        for h, style in ((hb, 1), (hs, 2)):          # 1 = solid, 2 = dashed
            h.SetLineColor(color)
            h.SetLineStyle(style)
            h.SetLineWidth(2)
            h.SetFillStyle(0)                        # transparent
            h.SetMarkerSize(0)
        entries.append((m, color, hb, hs, yb, ys))

    # ---------------- canvas ----------------
    canvas = ROOT.TCanvas("c_" + uid, "", 1000, 750)
    pad = ROOT.TPad("pad_" + uid, "", 0.0, 0.0, 1.0, 1.0)
    pad.SetLeftMargin(0.12)
    pad.SetRightMargin(0.05)
    pad.SetTopMargin(0.08)
    pad.SetBottomMargin(0.13)
    pad.Draw()
    pad.cd()

    ymax = max([h.GetMaximum() for _, _, hb, hs, _, _ in entries for h in (hb, hs)] + [1e-3])
    if logy:
        pad.SetLogy()
        ymin, ytop = max(ymax * 1e-5, 1e-3), ymax * 1e4     # headroom for the stat boxes
        if normalize:
            ymin = ymax * 1e-5
    else:
        ymin, ytop = 0.0, ymax * 2.5

    first = True
    for _, _, hb, hs, _, _ in entries:
        for h in (hb, hs):
            if first:
                h.SetMinimum(ymin)
                h.SetMaximum(ytop)
                h.GetXaxis().SetTitle(xlabel)
                h.GetXaxis().SetTitleSize(0.05)
                h.GetXaxis().SetLabelSize(0.045)
                h.GetYaxis().SetTitle("Normalized events" if normalize else "Events")
                h.GetYaxis().SetTitleSize(0.05)
                h.GetYaxis().SetTitleOffset(1.1)
                h.GetYaxis().SetLabelSize(0.045)
                h.Draw("HIST")
                first = False
            else:
                h.Draw("HIST SAME")

    cut_line = None
    if cut is not None:
        cut_line = ROOT.TLine(cut, ymin, cut, ytop)
        cut_line.SetLineColor(ROOT.kBlack)
        cut_line.SetLineStyle(3)
        cut_line.SetLineWidth(2)
        cut_line.Draw("SAME")

    # ---------------- yield boxes: row 1 = total bkg, row 2 = signal ----------------
    boxes = []
    for (m, c, _, _, yb, ys), (x1, x2) in zip(entries, _slots(len(entries))):
        boxes.append(_yieldbox(yb, x1, 0.78, x2, 0.88, c, f"Bkg (M_{{A}}={m})"))
        boxes.append(_yieldbox(ys, x1, 0.66, x2, 0.76, c, f"Signal (M_{{A}}={m})"))

    # ---------------- line-style legend (colour is given by the boxes) ----------------
    dummy_b, dummy_s = ROOT.TH1D("lgb_" + uid, "", 1, 0, 1), ROOT.TH1D("lgs_" + uid, "", 1, 0, 1)
    for h, style in ((dummy_b, 1), (dummy_s, 2)):
        h.SetDirectory(0)
        h.SetLineColor(ROOT.kGray + 2)
        h.SetLineStyle(style)
        h.SetLineWidth(3)
    legend = ROOT.TLegend(0.64, 0.55, 0.80, 0.66)
    legend.SetBorderSize(0)
    legend.SetFillStyle(0)
    legend.SetTextFont(42)
    legend.SetTextSize(0.035)
    legend.AddEntry(dummy_b, "Total background", "l")
    legend.AddEntry(dummy_s, "Signal", "l")
    legend.Draw()

    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextFont(42)
    latex.SetTextSize(0.045)
    if region_label:
        latex.DrawLatex(0.14, 0.58, region_label)

    # ---------------- label and save ----------------
    canvas.cd()
    cms = _cms_label(canvas, lumi, status, is_data=False)
    canvas.Modified()
    canvas.Update()
    canvas.SaveAs(fname + ".png")
    canvas.SaveAs(fname + ".pdf")

    _keep = (entries, boxes, legend, dummy_b, dummy_s, latex, cut_line, cms, pad)
    canvas.Close()
    del _keep



# --------------------------------------------------
# main function
# --------------------------------------------------
def stacked_plot_root(fname, obs, xlabel, bins, bkg, sigs, data, group_names, lumi,
                      cut=None, region_label=None, overflow=False, logy=True,
                      status="preliminary"):
    """
    fname        output path without extension (.png and .pdf are written)
    bkg          background DataFrame (already region-filtered), with columns obs, w_phys, group
    sigs         {mass: DataFrame} signal samples (already region-filtered)
    data         DataFrame or None (None = not drawn, no ratio pad)
    group_names  background groups in stacking order (values of the "group" column)
    cut          optional vertical line (score cut)
    """
    uid = str(next(_counter))
    edges = np.ascontiguousarray(bins, dtype=np.float64)
    has_data = data is not None

    # ---------------- histograms ----------------
    stack = ROOT.THStack("stack_" + uid, "")
    groups = {}
    for i, g in enumerate(group_names):
        label, color = GROUP_STYLE.get(g, (g, _FALLBACK[i % len(_FALLBACK)]))
        h = _make_hist(f"hg{i}_{uid}", bkg[bkg["group"] == g], obs, edges, overflow)
        h.SetFillColor(color)
        h.SetFillStyle(1001)
        h.SetLineColor(color)
        h.SetLineWidth(1)
        stack.Add(h)
        groups[g] = (h, label, color)

    h_bkg = None
    for h, _, _ in groups.values():
        if h_bkg is None:
            h_bkg = h.Clone("hbkg_" + uid)
            h_bkg.SetDirectory(0)
        else:
            h_bkg.Add(h)

    sig_hists = {}
    for j, (m, d) in enumerate(sigs.items()):
        color = MASS_STYLE.get(m, _FALLBACK[j % len(_FALLBACK)])
        h = _make_hist(f"hs{m}_{uid}", d, obs, edges, overflow)
        h.SetLineColor(color)
        h.SetLineWidth(3)
        h.SetFillStyle(0)
        sig_hists[m] = (h, color)

    h_data = None
    if has_data:
        h_data = _make_hist("hdata_" + uid, data, obs, edges, overflow)
        h_data.SetMarkerStyle(20)
        h_data.SetMarkerSize(0.9)
        h_data.SetMarkerColor(ROOT.kBlack)
        h_data.SetLineColor(ROOT.kBlack)

    # ---------------- canvas and pads ----------------
    if has_data:
        canvas = ROOT.TCanvas("c_" + uid, "", 1000, 850)
        pad1 = ROOT.TPad("pad1_" + uid, "", 0.0, 0.30, 1.0, 1.0)
        pad2 = ROOT.TPad("pad2_" + uid, "", 0.0, 0.0, 1.0, 0.30)
        pad1.SetBottomMargin(0.02)
        pad2.SetTopMargin(0.05)
        pad2.SetBottomMargin(0.35)
        pad2.SetGridy()
    else:
        canvas = ROOT.TCanvas("c_" + uid, "", 1000, 750)
        pad1 = ROOT.TPad("pad1_" + uid, "", 0.0, 0.0, 1.0, 1.0)
        pad2 = None
        pad1.SetBottomMargin(0.13)
    for p in (pad1, pad2):
        if p is not None:
            p.SetLeftMargin(0.12)
            p.SetRightMargin(0.05)
    pad1.SetTopMargin(0.08)
    pad1.Draw()
    if pad2 is not None:
        pad2.Draw()

    # ---------------- upper pad ----------------
    pad1.cd()
    ymax = max(h_bkg.GetMaximum() if h_bkg is not None else 0.0,
               *(h.GetMaximum() for h, _ in sig_hists.values()),
               h_data.GetMaximum() if has_data else 0.0, 1e-3)
    if logy:
        pad1.SetLogy()
        ymin, ytop = max(ymax * 1e-5, 1e-3), ymax * 1e4     # headroom for the stat boxes
    else:
        ymin, ytop = 0.0, ymax * 2.5
    stack.SetMinimum(ymin)
    stack.SetMaximum(ytop)
    stack.Draw("HIST")

    h_unc = h_bkg.Clone("hunc_" + uid)
    h_unc.SetDirectory(0)
    h_unc.SetFillColor(ROOT.kGray + 2)
    h_unc.SetFillStyle(3004)
    h_unc.SetLineColor(0)
    h_unc.SetMarkerSize(0)
    h_unc.Draw("E2 SAME")

    for h, _ in sig_hists.values():
        h.Draw("HIST SAME")
    if has_data:
        h_data.Draw("PE SAME")

    yax = stack.GetYaxis()
    yax.SetTitle("Events")
    yax.SetTitleSize(0.05)
    yax.SetTitleOffset(1.0 if has_data else 1.1)
    yax.SetLabelSize(0.045)
    xax = stack.GetXaxis()
    if has_data:
        xax.SetLabelSize(0)
        xax.SetTitleSize(0)
    else:
        xax.SetTitle(xlabel)
        xax.SetTitleSize(0.05)
        xax.SetLabelSize(0.045)

    cut_line = None
    if cut is not None:
        cut_line = ROOT.TLine(cut, ymin, cut, ytop)
        cut_line.SetLineStyle(2)
        cut_line.SetLineWidth(2)
        cut_line.Draw("SAME")

    # ---------------- stat boxes: yield only ----------------
    boxes = []
    top = [(h, c, f"Signal (M_{{A}} = {m} GeV)") for m, (h, c) in sig_hists.items()]
    if has_data:
        top.append((h_data, ROOT.kBlack, "Data"))
    for (h, c, label), (x1, x2) in zip(top, _slots(len(top))):
        boxes.append(_statbox(h, x1, 0.77, x2, 0.88, c, label))
    for (h, label, c), (x1, x2) in zip(groups.values(), _slots(len(groups))):
        boxes.append(_statbox(h, x1, 0.65, x2, 0.75, c, label))

    latex = ROOT.TLatex()
    latex.SetNDC()
    latex.SetTextFont(42)
    latex.SetTextSize(0.045)
    if region_label:
        latex.DrawLatex(0.14, 0.59, region_label)

    # ---------------- ratio pad ----------------
    ratio_objs = []
    if has_data:
        pad2.cd()
        h_ratio, h_unc_r = _ratio_hists(h_data, h_bkg, uid)
        h_unc_r.SetTitle("")
        h_unc_r.GetXaxis().SetTitle(xlabel)
        h_unc_r.GetXaxis().SetTitleSize(0.13)
        h_unc_r.GetXaxis().SetTitleOffset(1.05)
        h_unc_r.GetXaxis().SetLabelSize(0.10)
        h_unc_r.GetYaxis().SetTitle("Data / MC")
        h_unc_r.GetYaxis().SetTitleSize(0.10)
        h_unc_r.GetYaxis().SetTitleOffset(0.45)
        h_unc_r.GetYaxis().SetLabelSize(0.09)
        h_unc_r.GetYaxis().SetNdivisions(505)
        h_unc_r.SetMinimum(0.0)
        h_unc_r.SetMaximum(2.0)
        h_unc_r.Draw("E2")
        h_ratio.Draw("PE SAME")
        unity = ROOT.TLine(edges[0], 1.0, edges[-1], 1.0)
        unity.SetLineColor(ROOT.kRed + 1)
        unity.SetLineStyle(2)
        unity.SetLineWidth(2)
        unity.Draw("SAME")
        ratio_objs = [h_ratio, h_unc_r, unity]
        if cut is not None:
            cut_line_r = ROOT.TLine(cut, 0.0, cut, 2.0)
            cut_line_r.SetLineStyle(2)
            cut_line_r.SetLineWidth(2)
            cut_line_r.Draw("SAME")
            ratio_objs.append(cut_line_r)

    # ---------------- label and save ----------------
    canvas.cd()
    cms = _cms_label(canvas, lumi, status)
    canvas.Modified()
    canvas.Update()
    canvas.SaveAs(fname + ".png")
    canvas.SaveAs(fname + ".pdf")

    # keep the ROOT objects referenced until after SaveAs, then release them
    _keep = (stack, groups, h_bkg, h_unc, sig_hists, h_data, boxes, latex, cut_line,
             ratio_objs, cms, pad1, pad2)
    canvas.Close()
    del _keep