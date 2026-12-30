import pandas as pd

d = pd.read_csv("AMS_scan_2D_closure/mass15_scan.csv")   # use your --output folder
e = d[d.sig_eff >= 0.2]
print("B>0:", (e.background > 0).sum(), " B=0:", (e.background == 0).sum(),
      " B<0:", (e.background < 0).sum(), " S>0:", (e.signal > 0).sum())
print("A (10-70):", e.bkg_A_full.min(), "to", e.bkg_A_full.max())
print(d.iloc[0][["cut1", "cut2", "background", "bkg_A_full", "sig_eff"]])   # loosest point

import pandas as pd

df = pd.read_parquet("Scored_parquets/background_scored_DNN_M15.parquet")

for lo, hi in [(14.267, 15.689), (13, 17), (12, 18), (10, 20)]:
    d = df[(df.CMS_hgg_mass >= lo) & (df.CMS_hgg_mass <= hi)]
    print(f"\n[{lo}, {hi}]  N={len(d)}  sum w={d.w_phys.sum():.3f}")
    print(d.groupby("process").w_phys.agg(["size", "sum", "min", "max"]))
