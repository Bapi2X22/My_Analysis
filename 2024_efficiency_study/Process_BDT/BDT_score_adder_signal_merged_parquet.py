
import os
import glob
import pandas as pd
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
# Base merged signal directory
# =========================================================

base_dir = (
    "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
    "NTuples_WH_2024_rem_corr_minus_prob_syst/merged"
)

# Signal mass points
mass_points = [
    12, 15, 20, 25, 30, 35,
    40, 45, 50, 55, 60
]

# =========================================================
# Loop over all signal datasets
# =========================================================

for signal_mass in mass_points:

    signal_dir = f"{base_dir}/WH-2024M{signal_mass}"

    print("\n=================================================")
    print(f"Processing signal M{signal_mass}")
    print(signal_dir)

    if not os.path.isdir(signal_dir):
        print("Directory not found")
        continue

    parquet_files = glob.glob(
        os.path.join(signal_dir, "**/*.parquet"),
        recursive=True
    )

    if not parquet_files:
        print("No parquet files found")
        continue

    # -----------------------------------------------------
    # Process parquet files
    # -----------------------------------------------------

    for parquet_file in parquet_files:

        print(f"\n  -> {os.path.basename(parquet_file)}")

        # =================================================
        # Read original parquet
        # =================================================

        table = pq.read_table(parquet_file)
        df = table.to_pandas()

        # =================================================
        # Build feature matrix
        # =================================================

        X = df[inputVars].copy()

        # =================================================
        # Predict BDT score
        # =================================================

        dmatrix = xgb.DMatrix(
            X,
            feature_names=inputVars
        )

        bdt_score = model.predict(dmatrix)

        print(f"     Events: {len(bdt_score)}")

        # =================================================
        # Add BDT score branch
        # =================================================

        df["bdt_score"] = bdt_score

        # =================================================
        # Save parquet
        # =================================================

        new_table = pa.Table.from_pandas(
            df,
            preserve_index=False
        )

        # Preserve original Arrow schema metadata
        new_table = new_table.replace_schema_metadata(
            table.schema.metadata
        )

        # Write to temporary file
        temp_file = parquet_file + ".tmp"

        pq.write_table(
            new_table,
            temp_file,
            compression="snappy"
        )

        # Replace original only after successful write
        os.replace(temp_file, parquet_file)

        print("     Saved with bdt_score")

print("\nDone!")

