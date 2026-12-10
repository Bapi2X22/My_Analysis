"""
Inference with the trained double-DisCo model (double_disco.pt, written by disco_nn_torch.py).

    from disco_inference import load_model, scores_from_events, score_parquet

    model, features = load_model("double_disco.pt")
    s = scores_from_events(events, model, features)      # (N, 2) = [DNN1, DNN2]

The checkpoint stores the feature names IN TRAINING ORDER; the columns are always built
in that order, so the order of any variable list in your own scripts does not matter.
Inputs are fed raw (including the -999 placeholders), exactly as in training: the
BatchNorm layers inside the model do the normalisation.
"""
import numpy as np
import pyarrow.parquet as pq
import torch

import os, sys
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(here, "..", "DisCo_DNN"))   # not just ".."

from Disco_NN_MDMM_v2 import DoubleDisCo

# from Disco_NN_MDMM_v2 import DoubleDisCo


def load_model(path="double_disco.pt", device="cpu"):
    """Rebuild the network from the checkpoint and put it in eval mode.
    Returns (model, features)."""
    ck = torch.load(path, map_location=device)
    model = DoubleDisCo(ck["n_features"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()                 # eval(): dropout off, BatchNorm uses running stats
    return model, list(ck["features"])


@torch.no_grad()
def predict_array(model, X, batch_size=65536):
    """X: numpy (N, n_features) -> numpy (N, 2) scores [DNN1, DNN2]."""
    device = next(model.parameters()).device
    model.eval()
    X = torch.as_tensor(np.asarray(X), dtype=torch.float32)
    out = [model(X[i:i + batch_size].to(device)).cpu() for i in range(0, len(X), batch_size)]
    return torch.cat(out).numpy() if out else np.empty((0, 2), dtype=np.float32)


def scores_from_events(events, model, features):
    """events: awkward array / dict with one field per feature. Returns (N, 2) scores.
    Events with a non-finite input get NaN scores (mask them with np.isfinite)."""
    X = np.column_stack([np.asarray(events[f], dtype=np.float32) for f in features])
    bad = ~np.isfinite(X).all(axis=1)
    if bad.any():
        print(f"WARNING: {int(bad.sum())} events with non-finite inputs -> NaN scores")
        X[bad] = 0.0
    s = predict_array(model, X)
    s[bad] = np.nan
    return s


def score_parquet(filename, model, features, extra_columns=("weight",), batch_size=200000):
    """Yield, batch by batch, a dict with 'DNN1', 'DNN2' and the extra columns of a parquet file."""
    pf = pq.ParquetFile(filename)
    columns = list(features) + [c for c in extra_columns if c not in features]
    for batch in pf.iter_batches(batch_size=batch_size, columns=columns):
        d = batch.to_pydict()
        s = scores_from_events(d, model, features)
        out = {"DNN1": s[:, 0], "DNN2": s[:, 1]}
        for c in extra_columns:
            out[c] = np.asarray(d[c])
        yield out


if __name__ == "__main__":
    import sys

    model, features = load_model("double_disco.pt")
    print("features:", features)
    if len(sys.argv) > 1:                       # python disco_inference.py file.parquet
        n, tot = 0, np.zeros(2)
        for b in score_parquet(sys.argv[1], model, features):
            ok = np.isfinite(b["DNN1"])
            n += ok.sum()
            tot += [b["DNN1"][ok].sum(), b["DNN2"][ok].sum()]
        print(f"{n} events, mean DNN1 = {tot[0] / n:.4f}, mean DNN2 = {tot[1] / n:.4f}")
