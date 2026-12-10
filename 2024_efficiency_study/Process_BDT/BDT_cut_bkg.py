
import os
import glob
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# =========================================================
# Base merged background directory
# =========================================================

base_dir = (
    "/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/Backgrounds/NTuples_2024_BKG_rem_corr_minus_prob/merged"
)

# =========================================================
# BDT configuration
# =========================================================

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

mass_points = [
    12, 15, 20, 25, 30, 35,
    40, 45, 50, 55, 60
]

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

    if not parquet_files:
        print("No parquet files found")
        continue

    # -----------------------------------------------------
    # Process each parquet file
    # -----------------------------------------------------

    for parquet_file in parquet_files:

        print(f"\n  -> {os.path.basename(parquet_file)}")

        # =================================================
        # Read original parquet
        # =================================================

        table = pq.read_table(parquet_file)
        df = table.to_pandas()

        n_before = len(df)

        # Original filename without extension
        original_name = os.path.splitext(
            os.path.basename(parquet_file)
        )[0]

        # =================================================
        # Apply BDT cut for each mass point
        # =================================================

        for mass in mass_points:

            bdt_branch = f"bdt_{mass}"

            if bdt_branch not in df.columns:
                print(f"     Missing branch: {bdt_branch}")
                continue

            # Apply mass-dependent BDT cut
            bdt_cut = Bdt_cut.get(f"M{mass}", 0.7)
            print(f"     Applying BDT cut for M{mass}: {bdt_cut}")
            df_cut = df[df[bdt_branch] > bdt_cut].copy()

            n_after = len(df_cut)

            efficiency = (
                100.0 * n_after / n_before
                if n_before > 0 else 0
            )

            print(
                f"     mA = {mass:2d} GeV | "
                f"Before = {n_before:8d} | "
                f"After = {n_after:8d} | "
                f"Efficiency = {efficiency:.2f}%"
            )

            # =================================================
            # Output filename
            # =================================================

            output_file = os.path.join(
                dataset_dir,
                f"{original_name}_m{mass}.parquet"
            )

            # =================================================
            # Convert and save
            # =================================================

            new_table = pa.Table.from_pandas(
                df_cut,
                preserve_index=False
            )

            # Preserve original Arrow schema metadata
            new_table = new_table.replace_schema_metadata(
                table.schema.metadata
            )

            pq.write_table(
                new_table,
                output_file,
                compression="snappy"
            )

            print(f"          Saved: {os.path.basename(output_file)}")

print("\nDone!")

