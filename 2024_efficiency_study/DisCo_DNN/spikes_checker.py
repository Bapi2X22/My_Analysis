import sys
import numpy as np
import pandas as pd

# usage: python spikes.py /path/to/background_scored_DNN_M12.parquet
df = pd.read_parquet(sys.argv[1])

process_map = {
    "WGtoLNuG": 0, "WtoENu0J": 1, "WtoENu1J": 2, "WtoENu2J": 3,
    "WtoMuNu0J": 4, "WtoMuNu1J": 5, "WtoMuNu2J": 6, "DYto2Mu10": 7,
    "DYto2Mu50": 8, "DYto2E10": 9, "DYto2E50": 10, "DYGto2LG4": 11,
    "DYGto2LG50": 12, "TTG1Jets": 13, "TTto2L2Nu": 14, "TTtoLNu2Q": 15,
}
id_to_name = {v: k for k, v in process_map.items()}
df["process"] = df["process_id"].astype(int).map(id_to_name)

SPIKES = {
    "A": [(12, 14), (14, 16), (16, 18), (66, 68), (88, 90)],
    "D": [(64, 66)],
}

pd.set_option("display.width", 200)

for region, windows in SPIKES.items():
    reg = df[df["region"] == region]
    # typical |weight| of each process in this region, for comparison
    typical = reg.groupby("process")["w_phys"].apply(lambda w: w.abs().median())

    for lo, hi in windows:
        sel = reg[(reg["CMS_hgg_mass"] >= lo) & (reg["CMS_hgg_mass"] < hi)]
        print(f"\n{'=' * 70}\nRegion {region}, {lo} <= m_gg < {hi} GeV")
        if sel.empty:
            print("  no events")
            continue

        w = sel["w_phys"]
        total, err = w.sum(), np.sqrt((w**2).sum())
        n_eff = total**2 / (w**2).sum() if (w != 0).any() else 0
        print(f"  raw = {len(sel)}, yield = {total:.3f} +- {err:.3f}, "
              f"n_eff = {n_eff:.1f}, negative-weight events = {(w < 0).sum()}")

        comp = sel.groupby("process")["w_phys"].agg(
            raw="size", yld="sum", max_abs_w=lambda x: x.abs().max())
        comp["frac"] = comp["yld"] / total
        comp["max_over_typical"] = comp["max_abs_w"] / typical.reindex(comp.index)
        print(comp.sort_values("yld", key=np.abs, ascending=False).to_string())

        cols = [c for c in ["process", "CMS_hgg_mass", "w_phys", "weight", "evt_wgt"]
                if c in sel.columns]
        print("\n  10 largest-weight events:")
        print(sel.loc[w.abs().sort_values(ascending=False).index[:10], cols].to_string(index=False))
