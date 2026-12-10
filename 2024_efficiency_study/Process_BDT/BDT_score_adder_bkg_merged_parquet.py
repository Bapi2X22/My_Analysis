
import os
import glob
import pandas as pd
import numpy as np
import xgboost as xgb
import pickle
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
# MUST match training order exactly
# =========================================================

inputVars = [
    "leppt", "lepeta",
    "first_jet_eta", "second_jet_eta",
    "pT1_by_mbb", "pT2_by_mbb",
    "Njets",
    "pholead_eta", "phosublead_eta",
    "first_jet_B", "second_jet_B",
    "pholead_mvaID", "phosublead_mvaID",
    "pT1_by_mgg", "pT2_by_mgg",
    "delphi_gg", "delphi_bb", "delphi_bbgg",
    "delphi_ggMET_Puppi",
    "mass_point"
]

# =========================================================
# Mass points
# =========================================================

mass_points = [
    12, 15, 20, 25, 30, 35,
    40, 45, 50, 55, 60
]

# =========================================================
# Base merged background directory
# =========================================================

base_dir = (
    "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
    "Backgrounds/NTuples_2024_BKG_rem_corr_minus_prob/merged/"
)

# =========================================================
# Find all background datasets
# =========================================================

dataset_dirs = glob.glob(os.path.join(base_dir, "*"))
dataset_dirs = [d for d in dataset_dirs if os.path.isdir(d)]

print(f"Found {len(dataset_dirs)} background datasets")

# =========================================================
# Loop over all background datasets
# =========================================================

for dataset_dir in dataset_dirs:

    print("\n=================================================")
    print(f"Processing: {dataset_dir}")

    parquet_files = glob.glob(
        os.path.join(dataset_dir, "*.parquet")
    )

    if len(parquet_files) == 0:
        print("No parquet files found")
        continue

    # ... your BDT prediction loop ...

    # -----------------------------------------------------
    # Process parquet files
    # -----------------------------------------------------

    for parquet_file in parquet_files:

        print(f"\n  -> {os.path.basename(parquet_file)}")

        # =================================================
        # Read parquet file
        # =================================================

        # Read original parquet table
        table = pq.read_table(parquet_file)

        # Convert to pandas for feature calculations
        df = table.to_pandas()

        # df = pq.read_table(parquet_file).to_pandas()

        # =================================================
        # Loop over mass points
        # =================================================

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

        # =================================================
        # Save parquet file
        # =================================================

        # Convert back to Arrow
        new_table = pa.Table.from_pandas(
            df,
            preserve_index=False
        )

        # Preserve original Arrow schema metadata
        new_table = new_table.replace_schema_metadata(
            table.schema.metadata
        )

        # Preserve Parquet key-value metadata
        original_metadata = pq.read_metadata(parquet_file).metadata

        # Write to temporary file
        temp_file = parquet_file + ".tmp"

        pq.write_table(
            new_table,
            temp_file,
            compression="snappy",
            metadata_collector=None
        )

        # Replace original file after successful write
        os.replace(temp_file, parquet_file)

        print("     Saved all mass-dependent BDT scores")

print("\nDone!")



