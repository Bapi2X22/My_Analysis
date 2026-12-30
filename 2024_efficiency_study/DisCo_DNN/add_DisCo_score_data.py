"""
Add parametric Double-DisCo scores to the data parquet files (rewritten in place).

New columns for every mass hypothesis m: DNN1_M{m}, DNN2_M{m}
All existing columns (including mass and mass_point) are left unchanged.
Needs disco_inference.py (and what it imports) next to it.
"""
import glob
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from disco_inference import load_model, scores_from_events

# =========================================================
# Configuration
# =========================================================
MODEL_FILE = ("/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/DisCo_DNN/Model_output/"
              "full_d0p01_c0p12_m0p015_bs12288_v3/"
              "double_disco_mdmm_full_d0p01_c0p12_m0p015_bs12288_v3/double_disco.pt")

DATA_BASE = ("/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
             "Data/NTuples_2024_Data_skim_lepCorr/merged")
CATEGORY = "Resolved"

MASS_POINTS = [12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]


def get_data_files():
    files = []
    for channel in ["EGamma", "Muon"]:
        files.extend(glob.glob(f"{DATA_BASE}/Data_{channel}-Data-2024*/"
                               f"{channel}-Data-2024*_{CATEGORY}_merged.parquet"))
    return sorted(set(files))


def set_column(table, name, values):
    """Append the column, or replace it if the script was already run."""
    column = pa.array(values, type=pa.float32())
    i = table.schema.get_field_index(name)
    return table.append_column(name, column) if i < 0 else table.set_column(i, name, column)


def main():
    model, features = load_model(MODEL_FILE)
    print(f"Loaded {MODEL_FILE}; {len(features)} input features")
    assert "mass_point" in features, "model is not parametric"
    base_feats = [f for f in features if f != "mass_point"]

    files = get_data_files()
    if not files:
        raise SystemExit(f"No data parquet files found under {DATA_BASE}")

    for parquet_file in files:
        print(f"\n  -> {os.path.basename(parquet_file)}")
        table = pq.read_table(parquet_file)
        if table.num_rows == 0:
            print("     empty file, skipped")
            continue

        # separate feature frame: the stored columns are never modified
        X = table.select(base_feats).to_pandas()

        for m in MASS_POINTS:
            X["mass_point"] = float(m)
            scores = np.asarray(scores_from_events(X, model, features))
            assert scores.shape == (table.num_rows, 2), f"unexpected shape {scores.shape}"
            table = set_column(table, f"DNN1_M{m}", scores[:, 0])
            table = set_column(table, f"DNN2_M{m}", scores[:, 1])

        print(f"     Events: {table.num_rows}")

        # write to a temporary file, replace the original only after success
        temp_file = parquet_file + ".tmp"
        pq.write_table(table, temp_file, compression="snappy")
        os.replace(temp_file, parquet_file)
        print(f"     Saved with DNN scores for {len(MASS_POINTS)} mass points")

    print("\nDone!")

if __name__ == "__main__":
    main()
