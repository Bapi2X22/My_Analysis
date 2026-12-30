"""
Keep only ABCD region D of the DNN-scored data, one output file per mass point:
    DNN1_M{m} < t1  and  DNN2_M{m} < t2
Cuts (t1, t2) come from summary_all_masses.csv of the inference script (same model
as used by add_dnn_scores_data.py). Input files are not modified.
"""
import glob
import os

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SUMMARY = ("/eos/user/b/bbapi/www/Analysis_plots/DisCO_DNN_full_d0p01_c0p12_m0p015_bs12288_v3_test/"
           "DNN_plots_param/summary_all_masses.csv")

DATA_BASE = ("/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
             "Data/NTuples_2024_Data_skim_lepCorr/merged")
CATEGORY = "Resolved"


def get_data_files():
    """Only the scored merged files, not the outputs of this script."""
    files = []
    for channel in ["EGamma", "Muon"]:
        files.extend(glob.glob(f"{DATA_BASE}/Data_{channel}-Data-2024*/"
                               f"{channel}-Data-2024*_{CATEGORY}_merged.parquet"))
    return sorted(set(files))


def main():
    cuts = pd.read_csv(SUMMARY).dropna(subset=["CUT1", "CUT2"])
    cuts = {int(r.mass): (float(r.CUT1), float(r.CUT2)) for r in cuts.itertuples()}
    print("Cuts (t1, t2):", cuts)

    files = get_data_files()
    print(f"Found {len(files)} data files")

    for parquet_file in files:
        print(f"\n  -> {os.path.basename(parquet_file)}")
        table = pq.read_table(parquet_file)
        n_before = table.num_rows
        stem = os.path.splitext(parquet_file)[0]

        for mass, (t1, t2) in cuts.items():
            c1, c2 = f"DNN1_M{mass}", f"DNN2_M{mass}"
            if c1 not in table.column_names or c2 not in table.column_names:
                print(f"     Missing branches for M{mass}: run add_dnn_scores_data.py first")
                continue
            s1 = table[c1].to_numpy()
            s2 = table[c2].to_numpy()
            keep = np.isfinite(s1) & np.isfinite(s2) & (s1 < t1) & (s2 < t2)

            out = table.filter(pa.array(keep, type=pa.bool_()))   # schema and metadata kept
            # output_file = f"{stem}_regionD_m{mass}.parquet"
            # output_file = f"{stem}_allData_M{mass}_merged.parquet"
            output_file = os.path.join(os.path.dirname(parquet_file), f"allData_M{mass}_merged.parquet")
            pq.write_table(out, output_file, compression="snappy")

            eff = 100.0 * out.num_rows / n_before if n_before else 0.0
            print(f"     mA = {mass:2d} GeV | cuts {t1:.2f}/{t2:.2f} | Before = {n_before:8d} | "
                  f"D = {out.num_rows:8d} | {eff:.2f}%")

    print("\nDone!")


if __name__ == "__main__":
    main()
