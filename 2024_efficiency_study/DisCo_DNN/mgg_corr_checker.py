import awkward as ak
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

FILE = "Scored_parquets/background_scored_DNN_M35.parquet"
WEIGHT = "w_phys"          # check: could also be "weight" or "evt_wgt"
SCORES = ["DNN1", "DNN2"]
MGG_RANGE = (10, 70)     # adjust to your preselection
NX, NY = 20, 40

a = ak.from_parquet(FILE)
mgg = ak.to_numpy(a["CMS_hgg_mass"]).astype(float)
w_all = ak.to_numpy(a[WEIGHT]).astype(float)


def wcorr(x, y, w):
    """Weighted Pearson correlation."""
    mx, my = np.average(x, weights=w), np.average(y, weights=w)
    cov = np.average((x - mx) * (y - my), weights=w)
    vx = np.average((x - mx) ** 2, weights=w)
    vy = np.average((y - my) ** 2, weights=w)
    return cov / np.sqrt(vx * vy)


def profile(x, y, w, edges):
    """Weighted mean of y and its error in bins of x."""
    mean = np.full(len(edges) - 1, np.nan)
    err = np.full(len(edges) - 1, np.nan)
    idx = np.digitize(x, edges) - 1
    idx[x == edges[-1]] = len(edges) - 2
    for i in range(len(edges) - 1):
        m = idx == i
        sw = w[m].sum()
        if m.sum() < 5 or sw <= 0:
            continue
        mean[i] = np.sum(w[m] * y[m]) / sw
        var = np.sum(w[m] * (y[m] - mean[i]) ** 2) / sw
        if var < 0 or not (y.min() <= mean[i] <= y.max()):
            mean[i] = np.nan
            continue
        neff = sw ** 2 / np.sum(w[m] ** 2)
        err[i] = np.sqrt(var / neff)
    return mean, err


for name in SCORES:
    x_all = ak.to_numpy(a[name]).astype(float)
    sel = (np.isfinite(x_all) & np.isfinite(w_all)
           & (mgg >= MGG_RANGE[0]) & (mgg <= MGG_RANGE[1]))
    x, y, w = x_all[sel], mgg[sel], w_all[sel]

    xe = np.linspace(0, 1, NX + 1)
    ye = np.linspace(*MGG_RANGE, NY + 1)
    r = wcorr(x, y, w)

    fig, ax = plt.subplots(1, 3, figsize=(19, 5))

    # 1) 2D weighted histogram
    H, _, _ = np.histogram2d(x, y, bins=[xe, ye], weights=w)
    H = np.where(H > 0, H, np.nan)
    pc = ax[0].pcolormesh(xe, ye, H.T, norm=LogNorm())
    fig.colorbar(pc, ax=ax[0], label="Weighted events")
    ax[0].set(xlabel=f"{name} score", ylabel=r"$m_{\gamma\gamma}$ [GeV]",
              title=f"{name}: weighted Pearson r = {r:.3f}")

    # 2) 1D profile: <mgg> vs score
    mean, err = profile(x, y, w, xe)
    xc = 0.5 * (xe[:-1] + xe[1:])
    ax[1].errorbar(xc, mean, yerr=err, xerr=0.5 / NX, fmt="o", color="k")
    ax[1].axhline(np.average(y, weights=w), ls="--", color="red",
                  label=r"inclusive $\langle m_{\gamma\gamma}\rangle$")
    ax[1].set(xlim=(0, 1), xlabel=f"{name} score",
              ylabel=r"$\langle m_{\gamma\gamma}\rangle$ [GeV]", title="Profile")
    ax[1].legend()

    # 3) mgg shape in score slices (catches sculpting the mean can hide)
    for lo, hi in [(0.0, 0.25), (0.25, 0.5), (0.5, 0.75), (0.75, 1.0)]:
        m = (x >= lo) & ((x < hi) if hi < 1 else (x <= hi))
        total = w[m].sum()
        if total <= 0:
            continue
        h, _ = np.histogram(y[m], bins=ye, weights=w[m])
        ax[2].stairs(h / total, ye, label=f"{lo} - {hi}")
    ax[2].set(xlabel=r"$m_{\gamma\gamma}$ [GeV]", ylabel="Fraction per bin",
              title=r"$m_{\gamma\gamma}$ shape per score slice")
    ax[2].legend(title=f"{name} score")

    fig.tight_layout()
    fig.savefig(f"{name}_vs_mgg.png", dpi=150)

plt.show()
