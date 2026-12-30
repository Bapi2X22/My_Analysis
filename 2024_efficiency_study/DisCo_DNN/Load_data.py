# """
# Read the 'Resolved' RNTuple from DiphotonTree in the merged ROOT file and
# turn it into torch tensors for the DisCo network.

# Primary route : uproot (pure python, no ROOT install needed; pip install uproot awkward)
# Fallback route: ROOT.RDataFrame (if you have ROOT >= 6.34 with RNTuple support)

# "evt_wgt" is NOT an input feature: it is returned separately as the per-event weight.
# """
# import numpy as np
# import torch

# Category = "Resolved"

# Type = "parametric"

# # 19 input features (evt_wgt removed from the list, it is the weight)
# FEATURES = [
#     "leppt", "lepeta", "first_jet_eta", "second_jet_eta", "pT1_by_mbb", "pT2_by_mbb",
#     "Njets", "pholead_eta", "phosublead_eta", "first_jet_B", "second_jet_B",
#     "pholead_mvaID", "phosublead_mvaID", "pT1_by_mgg", "pT2_by_mgg",
#     "delphi_gg", "delphi_bb", "delphi_bbgg", "delphi_ggMET_Puppi", "m_hyp"
# ]

# # FEATURES = [
# #     "leppt", "lepeta", "first_jet_eta",
# #     "Njets", "pholead_eta", "phosublead_eta", "first_jet_B",
# #     "pholead_mvaID", "phosublead_mvaID", "pT1_by_mgg", "pT2_by_mgg",
# #     "delphi_gg", "delphi_ggMET_Puppi", "mass_point"
# # ]

# WEIGHT = "evt_wgt"


# def _check(X, w, features):
#     """Fail loudly on NaN/inf: they silently poison BatchNorm and the DisCo loss."""
#     bad = ~np.isfinite(X)
#     if bad.any():
#         cols = np.where(bad.any(axis=0))[0]
#         raise ValueError(f"non-finite values in: {[features[i] for i in cols]}")
#     if not np.isfinite(w).all():
#         raise ValueError("non-finite values in event weights")


# # --------------------------------------------------------------------------
# # uproot (recommended)
# # --------------------------------------------------------------------------
# def load_rntuple(path, ntuple=f"DiphotonTree/{Category}/", features=FEATURES, weight=WEIGHT):
#     """Return (X, w) torch float32 tensors: X (N, len(features)), w (N,)."""
#     import uproot

#     with uproot.open(path) as f:
#         arrays = f[ntuple].arrays(list(features) + [weight], library="np")

#     X = np.column_stack([arrays[b] for b in features]).astype(np.float32)
#     w = np.asarray(arrays[weight], dtype=np.float32)
#     _check(X, w, features)
#     return torch.from_numpy(X), torch.from_numpy(w)


# # --------------------------------------------------------------------------
# # ROOT RDataFrame fallback
# # --------------------------------------------------------------------------
# def load_rntuple_rdf(path, ntuple=f"DiphotonTree/{Category}/", directory="DiphotonTree",
#                      features=FEATURES, weight=WEIGHT):
#     import ROOT

#     df = ROOT.RDataFrame(f"{directory}/{ntuple}", path)
#     cols = df.AsNumpy(list(features) + [weight])
#     X = np.column_stack([cols[b] for b in features]).astype(np.float32)
#     w = np.asarray(cols[weight], dtype=np.float32)
#     _check(X, w, features)
#     return torch.from_numpy(X), torch.from_numpy(w)


# # --------------------------------------------------------------------------
# # Build the (X, y, w) dataset for training
# # --------------------------------------------------------------------------
# def build_dataset(bkg_path, sig_path=None, **kw):
#     """y = 0 for background, 1 for signal. Signal is needed for the BCE term."""
#     Xb, wb = load_rntuple(bkg_path, **kw)
#     yb = torch.zeros(len(Xb))
#     if sig_path is None:
#         return Xb, yb, wb
#     Xs, ws = load_rntuple(sig_path, **kw)
#     ys = torch.ones(len(Xs))
#     return torch.cat([Xb, Xs]), torch.cat([yb, ys]), torch.cat([wb, ws])


# if __name__ == "__main__":
#     bkg = ("root://eoshome-b.cern.ch//eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
#            "Process_BDT/Merged_Inputs/merged_bkg_m_hyp.root")
#     sig = ("root://eoshome-b.cern.ch//eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
#            "Process_BDT/Merged_Inputs/merged_signal_m_hyp.root")
#     X, w = load_rntuple(sig)
#     Xb, wb = load_rntuple(bkg)
#     print("X", tuple(X.shape), X.dtype, "| w", tuple(w.shape), "| sum(w) =", w.sum().item())
#     print("Xb", tuple(Xb.shape), Xb.dtype, "| wb", tuple(wb.shape), "| sum(wb) =", wb.sum().item())
#     print("negative weights:", int((w < 0).sum()))

#     X, w = load_rntuple(sig)
#     Xb, wb = load_rntuple(bkg)

#     torch.save({"X": X, "w": w, "features": FEATURES, "mgg": CMS_hgg_mass}, f"sig_{Category}_{Type}_m_hyp.pt")
#     torch.save({"X": Xb, "w": wb, "features": FEATURES, "mgg": CMS_hgg_mass}, f"bkg_{Category}_{Type}_m_hyp.pt")



"""
Read the 'Resolved' RNTuple from DiphotonTree in the merged ROOT file and
turn it into torch tensors for the DisCo network.

Primary route : uproot (pure python, no ROOT install needed; pip install uproot awkward)
Fallback route: ROOT.RDataFrame (if you have ROOT >= 6.34 with RNTuple support)

"evt_wgt" is NOT an input feature: it is returned separately as the per-event weight.
"CMS_hgg_mass" is NOT an input feature either: it is saved as "Mgg" for the decorrelation penalty.
"""
import os

import numpy as np
import torch

Category = "Resolved"

Type = "parametric"

# 20 input features (evt_wgt removed from the list, it is the weight)
FEATURES = [
    "leppt", "lepeta", "first_jet_eta", "second_jet_eta", "pT1_by_mbb", "pT2_by_mbb",
    "Njets", "pholead_eta", "phosublead_eta", "first_jet_B", "second_jet_B",
    "pholead_mvaID", "phosublead_mvaID", "pT1_by_mgg", "pT2_by_mgg",
    "delphi_gg", "delphi_bb", "delphi_bbgg", "delphi_ggMET_Puppi", "mass_point"
]

WEIGHT = "evt_wgt"
MGG = "CMS_hgg_mass"


def _to_tensors(arrays, features, weight):
    """Build (X, w, mgg) and fail loudly on NaN/inf."""
    X = np.column_stack([arrays[b] for b in features]).astype(np.float32)
    w = np.asarray(arrays[weight], dtype=np.float32)
    mgg = np.asarray(arrays[MGG], dtype=np.float32)

    bad = ~np.isfinite(X)
    if bad.any():
        cols = np.where(bad.any(axis=0))[0]
        raise ValueError(f"non-finite values in: {[features[i] for i in cols]}")
    if not np.isfinite(w).all():
        raise ValueError("non-finite values in event weights")
    if not np.isfinite(mgg).all():
        raise ValueError(f"non-finite values in {MGG}")
    return torch.from_numpy(X), torch.from_numpy(w), torch.from_numpy(mgg)


# --------------------------------------------------------------------------
# uproot (recommended)
# --------------------------------------------------------------------------
def load_rntuple(path, ntuple=f"DiphotonTree/{Category}/", features=FEATURES, weight=WEIGHT):
    """Return (X, w, mgg) torch float32 tensors: X (N, len(features)), w (N,), mgg (N,)."""
    import uproot

    with uproot.open(path) as f:
        arrays = f[ntuple].arrays(list(features) + [weight, MGG], library="np")
    return _to_tensors(arrays, features, weight)


# --------------------------------------------------------------------------
# ROOT RDataFrame fallback
# --------------------------------------------------------------------------
def load_rntuple_rdf(path, ntuple=f"DiphotonTree/{Category}/", directory="DiphotonTree",
                     features=FEATURES, weight=WEIGHT):
    import ROOT

    df = ROOT.RDataFrame(f"{directory}/{ntuple}", path)
    arrays = df.AsNumpy(list(features) + [weight, MGG])
    return _to_tensors(arrays, features, weight)


# --------------------------------------------------------------------------
# Build the (X, y, w, mgg) dataset for training
# --------------------------------------------------------------------------
def build_dataset(bkg_path, sig_path=None, **kw):
    """y = 0 for background, 1 for signal. Signal is needed for the BCE term."""
    Xb, wb, mb = load_rntuple(bkg_path, **kw)
    yb = torch.zeros(len(Xb))
    if sig_path is None:
        return Xb, yb, wb, mb
    Xs, ws, ms = load_rntuple(sig_path, **kw)
    ys = torch.ones(len(Xs))
    return torch.cat([Xb, Xs]), torch.cat([yb, ys]), torch.cat([wb, ws]), torch.cat([mb, ms])


if __name__ == "__main__":
    base = ("root://eoshome-b.cern.ch//eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
            "Process_BDT/Merged_Inputs/")
    os.makedirs("Torch_Input", exist_ok=True)

    for tag, name in (("sig", "signal_merged_allCat_minus_prob.root"), ("bkg", "backgrounds_merged_allCat_minus_prob.root")):
        X, w, mgg = load_rntuple(base + name)
        print(tag, "X", tuple(X.shape), "| sum(w) =", w.sum().item(),
              "| negative weights:", int((w < 0).sum()),
              f"| Mgg range: {mgg.min().item():.1f} - {mgg.max().item():.1f}")
        torch.save({"X": X, "w": w, "features": FEATURES, "Mgg": mgg},
                   f"Torch_Input/{tag}_{Category}_{Type}_mgg.pt")