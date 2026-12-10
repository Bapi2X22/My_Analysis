
import os
import glob
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# =========================================================
# Base merged signal directory
# =========================================================

base_dir = (
    "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/"
    "NTuples_WH_2024_rem_corr_minus_prob_syst/merged"
)

Bdt_cut = {
"M12": 0.00,
"M15": 0.81,
"M20": 0.90,
"M25": 0.81,
"M30": 0.89,
"M35": 0.86,
"M40": 0.83,
"M45": 0.81,
"M50": 0.84,
"M55": 0.91,
"M60": 0.71
}


# Signal mass points
mass_points = [12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60]

# BDT cut
bdt_cut = 0.7

# =========================================================
# Loop over signal datasets
# =========================================================

for signal_mass in mass_points:

    signal_dir = f"{base_dir}/WH-2024M{signal_mass}/"

    bdt_cut = Bdt_cut.get(f"M{signal_mass}", 0.7)  # Default to 0.7 if not found

    print("\n=================================================")
    print(f"Processing signal M{signal_mass}")
    print("bdt_cut for M{}: {}".format(signal_mass, bdt_cut))
    print(signal_dir)

    if not os.path.isdir(signal_dir):
        print("Directory not found")
        continue

    parquet_files = glob.glob(
        os.path.join(signal_dir, "**/*.parquet"), recursive=True
    )

    if not parquet_files:
        print("No parquet files found")
        continue

    # -----------------------------------------------------
    # Process each parquet file
    # -----------------------------------------------------

    for parquet_file in parquet_files:

        # Avoid processing previously generated output files
        if f"_m{signal_mass}.parquet" in parquet_file:
            continue

        print(f"\n  -> {os.path.basename(parquet_file)}")

        # =================================================
        # Read original parquet
        # =================================================

        table = pq.read_table(parquet_file)
        df = table.to_pandas()

        n_before = len(df)

        # =================================================
        # Check BDT branch
        # =================================================

        if "bdt_score" not in df.columns:
            print("     Missing bdt_score branch. Skipping.")
            continue

        # =================================================
        # Apply BDT cut
        # =================================================

        df_cut = df[df["bdt_score"] > bdt_cut].copy()

        n_after = len(df_cut)

        efficiency = (
            100.0 * n_after / n_before
            if n_before > 0 else 0
        )

        print(f"     Signal mass : {signal_mass} GeV")
        print(f"     Before cut  : {n_before}")
        print(f"     After cut   : {n_after}")
        print(f"     Efficiency  : {efficiency:.2f}%")

        # =================================================
        # Output filename
        # =================================================

        # original_name = os.path.splitext(
        #     os.path.basename(parquet_file)
        # )[0]

        output_file = os.path.join(
            signal_dir,
            parquet_file
        )

        # =================================================
        # Convert and preserve Arrow schema metadata
        # =================================================

        new_table = pa.Table.from_pandas(
            df_cut,
            preserve_index=False
        )

        new_table = new_table.replace_schema_metadata(
            table.schema.metadata
        )

        # =================================================
        # Save filtered parquet
        # =================================================

        temp_file = output_file + ".tmp"

        pq.write_table(
            new_table,
            temp_file,
            compression="snappy"
        )

        os.replace(temp_file, output_file)

        print(f"     Saved: {os.path.basename(output_file)}")

print("\nDone!")

