#!/bin/bash

# ============================================================
#              Developed by Bapi Basak
#                    IISER Pune
#                  November 2026
# ============================================================

# set -euo pipefail

# ============================================================
# Basic information
# ============================================================

echo "============================================================"
echo "           DNN Training"
echo "============================================================"

echo "Hostname : $(hostname)"
echo "Date     : $(date)"
echo "Job ID   : ${_CONDOR_CLUSTER_ID:-unknown}.${_CONDOR_PROCNO:-unknown}"

DNN_Folder="$1"
eps_disco="$2"
eps_closure="$3"
eps_mass="$4"

SIG_FILE="Torch_Input/sig_Resolved_parametric_mgg.pt"
BKG_FILE="Torch_Input/bkg_Resolved_parametric_mgg.pt"

# ============================================================
# Temporary working directory
# ============================================================

WORKDIR="${_CONDOR_SCRATCH_DIR:-$PWD}"

cd "$WORKDIR"

echo "Working directory: $WORKDIR"

# ============================================================
# Setup environment
# ============================================================

source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh

export PYTHONPATH="$HOME/.local/lib/python3.13/site-packages/:${PYTHONPATH:-}"
export PATH="$HOME/.local/bin/:$PATH"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"

# ============================================================
# Check environment
# ============================================================

echo "Python:"
which python3
python3 --version

echo "Checking required packages..."

python3 -c "
import ROOT
import uproot
import awkward
import xgboost
import optuna
import sklearn
import pandas
import matplotlib

print('All required packages imported successfully.')
"

# ============================================================
# Input files
# ============================================================

echo "Checking input files..."

ls -lh Torch_Input/

test -s "$SIG_FILE" || { echo "ERROR: missing $SIG_FILE"; exit 1; }
test -s "$BKG_FILE" || { echo "ERROR: missing $BKG_FILE"; exit 1; }
test -s Train_mgg_decorr_v2.py || { echo "ERROR: missing add-on"; exit 1; }
test -s Disco_NN_MDMM_v2.py || { echo "ERROR: missing base script"; exit 1; }
python3 -c "import torch, mdmm" || exit 1

# ============================================================
# Output directory
# ============================================================

LOCAL_OUTPUT_DIR="${WORKDIR}/Model_output"

mkdir -p "$LOCAL_OUTPUT_DIR"

export DNN_OUTPUT_DIR="$LOCAL_OUTPUT_DIR"

JOB_ID="${_CONDOR_CLUSTER_ID:-0}_${_CONDOR_PROCNO:-0}"

# ============================================================
# Run training
# ============================================================

echo
echo "============================================================"
echo "Starting DNN training"
echo "============================================================"

CMD=(
    python3 Train_mgg_decorr_v2.py
    --sig "$SIG_FILE"
    --bkg "$BKG_FILE"
    --mass_feature mass_point
    --eps_disco "$eps_disco"
    --eps_closure "$eps_closure"
    --eps_mass "$eps_mass"
    --model_ext "$DNN_Folder"
    --eps_shape 0.05 
    --eps_bcediff 0.05
    # --drop_features pT1_by_mgg pT2_by_mgg delphi_gg
)

"${CMD[@]}" || { echo "ERROR: training failed"; exit 1; }


echo
echo "Training completed successfully."

# ============================================================
# Check output
# ============================================================

echo "Generated output files:"

find "$LOCAL_OUTPUT_DIR" -maxdepth 2 -type f -printf '%p %s bytes\n'


if ! find "$LOCAL_OUTPUT_DIR" -maxdepth 2 -type f -name "*.pt" | grep -q .; then
    echo "ERROR: Model pt file is missing."
    exit 1
fi

# ============================================================
# Copy results to EOS
# ============================================================

EOS_BASE="/eos/user/b/bbapi/My_Analysis/2024_efficiency_study/DisCo_DNN/Model_output"

REMOTE_BASE="root://eosuser.cern.ch/${EOS_BASE}"

REMOTE_OUTPUT="${EOS_BASE}/${DNN_Folder}"
REMOTE_URL="root://eosuser.cern.ch/${REMOTE_OUTPUT}"

echo
echo "Copying training outputs to EOS..."

xrdfs root://eosuser.cern.ch mkdir -p "$REMOTE_OUTPUT"

while IFS= read -r -d '' FILE
do

    RELATIVE_PATH="${FILE#${LOCAL_OUTPUT_DIR}/}"

    REMOTE_DIR="$(dirname "${REMOTE_OUTPUT}/${RELATIVE_PATH}")"

    xrdfs root://eosuser.cern.ch mkdir -p "$REMOTE_DIR"

    echo "Copying: $RELATIVE_PATH"

    xrdcp -f \
        "$FILE" \
        "${REMOTE_URL}/${RELATIVE_PATH}"

done < <(find "$LOCAL_OUTPUT_DIR" -type f -print0)

# ============================================================
# Verify EOS output
# ============================================================

echo
echo "Verifying EOS output..."

xrdfs root://eosuser.cern.ch ls "$REMOTE_OUTPUT"

echo
echo "============================================================"
echo "              TRAINING JOB SUCCESS"
echo "============================================================"

echo "Job ID      : $JOB_ID"
echo "EOS output  : $REMOTE_URL"
echo "Completed   : $(date)"

echo "============================================================"
