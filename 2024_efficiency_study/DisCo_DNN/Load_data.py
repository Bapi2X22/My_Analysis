"""
Read the 'Resolved' RNTuple from DiphotonTree in the merged ROOT file and
turn it into torch tensors for the DisCo network.

Primary route : uproot (pure python, no ROOT install needed; pip install uproot awkward)
Fallback route: ROOT.RDataFrame (if you have ROOT >= 6.34 with RNTuple support)

"evt_wgt" is NOT an input feature: it is returned separately as the per-event weight.
"""
import numpy as np
import torch

Category = "Resolved"

Type = "parametric"

# 19 input features (evt_wgt removed from the list, it is the weight)
FEATURES = [
    "leppt", "lepeta", "first_jet_eta", "second_jet_eta", "pT1_by_mbb", "pT2_by_mbb",
    "Njets", "pholead_eta", "phosublead_eta", "first_jet_B", "second_jet_B",
    "pholead_mvaID", "phosublead_mvaID", "pT1_by_mgg", "pT2_by_mgg",
    "delphi_gg", "delphi_bb", "delphi_bbgg", "delphi_ggMET_Puppi", "mass_point"
]

# FEATURES = [
#     "leppt", "lepeta", "first_jet_eta",
#     "Njets", "pholead_eta", "phosublead_eta", "first_jet_B",
#     "pholead_mvaID", "phosublead_mvaID", "pT1_by_mgg", "pT2_by_mgg",
#     "delphi_gg", "delphi_ggMET_Puppi", "mass_point"
# ]

WEIGHT = "evt_wgt"


def _check(X, w, features):
    """Fail loudly on NaN/inf: they silently poison BatchNorm and the DisCo loss."""
    bad = ~np.isfinite(X)
    if bad.any():
        cols = np.where(bad.any(axis=0))[0]
        raise ValueError(f"non-finite values in: {[features[i] for i in cols]}")
    if not np.isfinite(w).all():
        raise ValueError("non-finite values in event weights")


# --------------------------------------------------------------------------
# uproot (recommended)
# --------------------------------------------------------------------------
def load_rntuple(path, ntuple=f"DiphotonTree/{Category}/", features=FEATURES, weight=WEIGHT):
    """Return (X, w) torch float32 tensors: X (N, len(features)), w (N,)."""
    import uproot

    with uproot.open(path) as f:
        arrays = f[ntuple].arrays(list(features) + [weight], library="np")

    X = np.column_stack([arrays[b] for b in features]).astype(np.float32)
    w = np.asarray(arrays[weight], dtype=np.float32)
    _check(X, w, features)
    return torch.from_numpy(X), torch.from_numpy(w)


# --------------------------------------------------------------------------
# ROOT RDataFrame fallback
# --------------------------------------------------------------------------
def load_rntuple_rdf(path, ntuple=f"DiphotonTree/{Category}/", directory="DiphotonTree",
                     features=FEATURES, weight=WEIGHT):
    import ROOT

    df = ROOT.RDataFrame(f"{directory}/{ntuple}", path)
    cols = df.AsNumpy(list(features) + [weight])
    X = np.column_stack([cols[b] for b in features]).astype(np.float32)
    w = np.asarray(cols[weight], dtype=np.float32)
    _check(X, w, features)
    return torch.from_numpy(X), torch.from_numpy(w)


# --------------------------------------------------------------------------
# Build the (X, y, w) dataset for training
# --------------------------------------------------------------------------
def build_dataset(bkg_path, sig_path=None, **kw):
    """y = 0 for background, 1 for signal. Signal is needed for the BCE term."""
    Xb, wb = load_rntuple(bkg_path, **kw)
    yb = torch.zeros(len(Xb))
    if sig_path is None:
        return Xb, yb, wb
    Xs, ws = load_rntuple(sig_path, **kw)
    ys = torch.ones(len(Xs))
    return torch.cat([Xb, Xs]), torch.cat([yb, ys]), torch.cat([wb, ws])


if __name__ == "__main__":
    bkg = ("root://eoshome-b.cern.ch//eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
           "Process_BDT/Merged_Inputs/backgrounds_merged_allCat_minus_prob.root")
    sig = ("root://eoshome-b.cern.ch//eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
           "Process_BDT/Merged_Inputs/signal_merged_allCat_minus_prob.root")
    X, w = load_rntuple(sig)
    Xb, wb = load_rntuple(bkg)
    print("X", tuple(X.shape), X.dtype, "| w", tuple(w.shape), "| sum(w) =", w.sum().item())
    print("Xb", tuple(Xb.shape), Xb.dtype, "| wb", tuple(wb.shape), "| sum(wb) =", wb.sum().item())
    print("negative weights:", int((w < 0).sum()))

    X, w = load_rntuple(sig)
    Xb, wb = load_rntuple(bkg)

    torch.save({"X": X, "w": w, "features": FEATURES}, f"sig_{Category}_{Type}.pt")
    torch.save({"X": Xb, "w": wb, "features": FEATURES}, f"bkg_{Category}_{Type}.pt")