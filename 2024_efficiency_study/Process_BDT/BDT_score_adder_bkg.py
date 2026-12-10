import os
import glob
import awkward as ak
import pandas as pd
import xgboost as xgb
import pickle
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

# =========================================================
# Load trained model
# =========================================================

with open(
    "Model_output/BDT_reference_model_equalized_weight_291126_v5/"
    "BDT_reference_model_equalized_weight_291126_v5.pkl",
    "rb"
) as f:
    modelDict = pickle.load(f)

model = modelDict["xgbModel"]

# =========================================================
# Input variables
# MUST match training order
# =========================================================

inputVars = [
    "leppt","lepeta",
    "first_jet_eta","second_jet_eta",
    "pT1_by_mbb","pT2_by_mbb",
    "Njets",
    "pholead_eta","phosublead_eta",
    "first_jet_B","second_jet_B",
    "pholead_mvaID","phosublead_mvaID",
    "pT1_by_mgg","pT2_by_mgg",
    "delphi_gg","delphi_bb","delphi_bbgg", "delphi_ggMET_Puppi",
    "mass_point"
]

# =========================================================
# Base directory containing ALL background datasets
# =========================================================

base_dir = "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/Backgrounds/NTuples_2024_BKG_rem_corr_minus_prob"

# =========================================================
# Find all nominal directories
# =========================================================

mass_points = [
    12, 15, 20, 25, 30, 35,
    40, 45, 50, 55, 60
]

# dataset_dirs = glob.glob(os.path.join(base_dir, "*/nominal"))
dataset_dirs = glob.glob(os.path.join(base_dir, "*"))
dataset_dirs = [d for d in dataset_dirs if os.path.isdir(d)]

print(f"Found {len(dataset_dirs)} background datasets")

# =========================================================
# Loop over datasets
# =========================================================

for dataset_dir in dataset_dirs:

    print("\n=================================================")
    print(f"Processing dataset:")
    print(dataset_dir)

    parquet_files = glob.glob(os.path.join(dataset_dir, "nominal/*.parquet"))

    if len(parquet_files) == 0:
        print("No parquet files found")
        continue

    # -----------------------------------------------------
    # Loop over parquet files
    # -----------------------------------------------------

    for parquet_file in parquet_files:

        print(f"\n  -> {os.path.basename(parquet_file)}")

        # =================================================
        # Read parquet file
        # =================================================

        table = pq.read_table(parquet_file)

        # Save original metadata
        metadata = table.schema.metadata

        df = table.to_pandas()

        for mass in mass_points:

            # Copy input features
            X = df[inputVars].copy()

            # Force mass_point to the current mass
            X.loc[:, "mass_point"] = mass

            # Build DMatrix
            dmatrix = xgb.DMatrix(
                X,
                feature_names=inputVars
            )

            # Predict BDT score
            bdt_score = model.predict(dmatrix)

            # Store mass-dependent BDT score
            branch_name = f"bdt_{mass}"

            df[branch_name] = bdt_score

            print(
                f"     {branch_name}: "
                f"Events = {len(bdt_score)}"
            )

        new_table = pa.Table.from_pandas(df)
        # Restore metadata
        new_table = new_table.replace_schema_metadata(metadata)

        # Write parquet
        pq.write_table(new_table, parquet_file)

        # new_table = pa.Table.from_pandas(df)

        # pq.write_table(new_table, parquet_file)


        print("     Saved with BDT_score")

print("\nDone!")
