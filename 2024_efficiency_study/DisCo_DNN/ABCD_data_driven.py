"""
Data-only ABCD with region A blinded.

  N_A(pred) = N_B * N_C / N_D

Shape of x in A, three estimators (all normalised from data B, C, D only):
  "B"   : P_i = B_i * N_C / N_D      (B shape; assumes x independent of DNN2)
  "C"   : P_i = C_i * N_B / N_D      (C shape; assumes x independent of DNN1)
  "bin" : P_i = B_i * C_i / D_i      (ABCD bin by bin; needs a well-populated D)
"auto" picks the one with the smallest chi2/ndf in an MC closure test.
For "bin", the sum over bins need not equal N_B*N_C/N_D.

Data events in region A are removed before anything is counted or histogrammed.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

METHODS = ("B", "C", "bin")


def hist(df, region, obs, bins, overflow=False):
    """Weighted histogram and sum of w^2 for one region."""
    d = df[df["region"] == region]
    x = d[obs].to_numpy(float)
    w = d["w_phys"].to_numpy(float)
    ok = np.isfinite(x) & (x != -999.0)
    x, w = x[ok], w[ok]
    if overflow:
        x = np.clip(x, bins[0], bins[-1] - 1e-9)
    return (np.histogram(x, bins, weights=w)[0].astype(float),
            np.histogram(x, bins, weights=w ** 2)[0].astype(float))


def _rel2(y, v):
    return np.divide(v, y ** 2, out=np.zeros_like(y), where=y > 0)


def predict_A(H, method):
    """H: {region: (yield, sumw2)} for B, C, D. Returns (prediction, error) per bin.
    Bins with no events in a needed region come out as NaN (no estimate)."""
    (B, vB), (C, vC), (D, vD) = H["B"], H["C"], H["D"]
    if method == "bin":
        good = (B > 0) & (C > 0) & (D > 0)
        P = np.divide(B * C, D, out=np.full_like(B, np.nan), where=good)
        r2 = _rel2(B, vB) + _rel2(C, vC) + _rel2(D, vD)
    else:
        T, vT = H[method]
        other = "C" if method == "B" else "B"
        O, vO = H[other]
        N_O, N_D = O.sum(), D.sum()
        if N_O <= 0 or N_D <= 0:
            return np.full_like(T, np.nan), np.full_like(T, np.nan)
        P = np.where(T > 0, T * N_O / N_D, np.nan)
        r2 = _rel2(T, vT) + vO.sum() / N_O ** 2 + vD.sum() / N_D ** 2
    return P, P * np.sqrt(r2)


def mc_shape_closure(df_bkg, obs, bins, overflow=False):
    """chi2/ndf between MC region A and each estimator built from MC B, C, D."""
    A, vA = hist(df_bkg, "A", obs, bins, overflow)
    H = {r: hist(df_bkg, r, obs, bins, overflow) for r in "BCD"}
    out = {}
    for m in METHODS:
        P, e = predict_A(H, m)
        var = vA + e ** 2
        ok = np.isfinite(P) & (var > 0)
        ndf = int(ok.sum())
        chi2 = float(((A[ok] - P[ok]) ** 2 / var[ok]).sum()) if ndf else np.nan
        # require an estimate in most of the bins that are populated in A
        cover = ok[A > 0].mean() if (A > 0).any() else 0.0
        out[m] = {"chi2ndf": chi2 / ndf if ndf else np.nan, "ndf": ndf,
                  "coverage": float(cover), "pred": P, "err": e}
    return A, vA, out


def pick_method(res):
    good = [m for m in METHODS
            if res[m]["coverage"] >= 0.9 and np.isfinite(res[m]["chi2ndf"])]
    return min(good, key=lambda m: res[m]["chi2ndf"]) if good else "B"


def _draw_mc_closure(fname, bins, xlabel, A, vA, res, chosen):
    c = 0.5 * (bins[1:] + bins[:-1])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.errorbar(c, A, yerr=np.sqrt(vA), fmt="ko", label="MC, true A")
    for m in METHODS:
        star = " (chosen)" if m == chosen else ""
        ax.stairs(np.nan_to_num(res[m]["pred"]), bins, lw=2 if star else 1,
                  label=f"{m}: chi2/ndf = {res[m]['chi2ndf']:.2f}{star}")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Events")
    ax.set_title("MC shape closure in A")
    ax.legend(fontsize=9)
    fig.savefig(fname + ".png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _draw_data(fname, bins, xlabel, H, P, eP, method, title):
    c = 0.5 * (bins[1:] + bins[:-1])
    fig, (ax, sx) = plt.subplots(2, 1, figsize=(8, 9), sharex=True)
    for r, col in zip("BCD", ("tab:blue", "tab:green", "tab:gray")):
        y, v = H[r]
        n = y.sum()
        if n <= 0:
            continue
        ax.stairs(y, bins, color=col, label=f"data {r} ({n:.0f})")
        ax.errorbar(c, y, yerr=np.sqrt(v), fmt="none", color=col)
        sx.stairs(y / n, bins, color=col, label=f"data {r}")
        sx.errorbar(c, y / n, yerr=np.sqrt(v) / n, fmt="none", color=col)
    lo = np.nan_to_num(np.maximum(P - eP, 0))
    hi = np.nan_to_num(P + eP)
    ax.stairs(hi, bins, baseline=lo, fill=True, color="tab:red", alpha=0.3)
    ax.stairs(np.nan_to_num(P), bins, color="tab:red", lw=2,
              label=f"predicted A [{method}] ({np.nansum(P):.1f})")
    ax.set_yscale("log")
    ax.set_ylabel("Events")
    ax.set_title(title + " (A blinded)")
    ax.legend(fontsize=9)
    sx.set_ylabel("Unit area")
    sx.set_xlabel(xlabel)
    sx.legend(fontsize=9)
    fig.savefig(fname + ".png", dpi=200, bbox_inches="tight")
    fig.savefig(fname + ".pdf", bbox_inches="tight")
    plt.close(fig)


def run_data_abcd(df_data, df_bkg, outdir, variables, get_binning,
                  method="auto", tag=""):
    """df_data, df_bkg need 'region', 'w_phys' and the variables.
    df_bkg (MC) is used only for the shape closure test and method choice."""
    data = df_data[df_data["region"].isin(["B", "C", "D"])]     # blinding

    # ---- yields
    N = {r: float((data["region"] == r).sum()) for r in "BCD"}
    rows = {f"N_{r}": N[r] for r in "BCD"}
    if min(N.values()) > 0:
        pred = N["B"] * N["C"] / N["D"]
        err = pred * np.sqrt(sum(1.0 / n for n in N.values()))
    else:
        pred = err = np.nan
    rows.update({"N_A_pred": pred, "N_A_pred_stat": err})
    print(f"\nData ABCD{tag}: B={N['B']:.0f}  C={N['C']:.0f}  D={N['D']:.0f}"
          f"  ->  A(pred) = {pred:.2f} +- {err:.2f} (stat)")
    pd.DataFrame([rows]).to_csv(f"{outdir}data_abcd_yields.csv", index=False)

    # ---- shapes
    summary = []
    for obs in variables:
        bins, xlabel = get_binning(obs, df_bkg, data)
        bins = np.asarray(bins, float)
        overflow = "pt" in obs.lower()
        A, vA, res = mc_shape_closure(df_bkg, obs, bins, overflow)
        chosen = pick_method(res) if method == "auto" else method
        H = {r: hist(data, r, obs, bins, overflow) for r in "BCD"}
        P, eP = predict_A(H, chosen)

        _draw_mc_closure(f"{outdir}mcClosure_{obs}", bins, xlabel, A, vA, res, chosen)
        _draw_data(f"{outdir}dataABCD_{obs}", bins, xlabel, H, P, eP, chosen, obs + tag)
        pd.DataFrame({"lo": bins[:-1], "hi": bins[1:],
                      "data_B": H["B"][0], "data_C": H["C"][0], "data_D": H["D"][0],
                      "pred_A": P, "pred_A_stat": eP}
                     ).to_csv(f"{outdir}dataABCD_{obs}.csv", index=False)
        summary.append({"variable": obs, "method": chosen,
                        **{f"chi2ndf_{m}": res[m]["chi2ndf"] for m in METHODS}})
    s = pd.DataFrame(summary)
    s.to_csv(f"{outdir}mc_shape_closure_summary.csv", index=False)
    print(s.to_string(index=False))
    return rows, s
