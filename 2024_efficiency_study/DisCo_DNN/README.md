# Double-DisCo DNN for H → AA → bbγγ (Resolved category)

A two-headed PyTorch network whose scores, DNN1 and DNN2, are trained to separate signal from background while staying independent on background, so that they can be used for an ABCD background estimate. The model is parametric in the signal mass (`mass_point` = 12, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60 GeV).

## Files

| File | Role |
|---|---|
| `Load_data.py` | ROOT RNTuple → torch input files in `Torch_Input/` |
| `Disco_NN_MDMM_v2.py` | Model, losses, weight treatment, plots, and baseline training |
| `Train_mgg_decorr_v2.py` | Training with m_γγ decorrelation (imports the script above) |
| `run_training_v2.sh` | HTCondor job wrapper for `Train_mgg_decorr_v2.py` |
| `submit_training.sub` | HTCondor submission file |
| `Disco_NN_inference.py` | Scoring, cut scan, ABCD yields and plots |
| `disco_inference.py` | Loads a checkpoint and scores events |
| `ABCD_data_driven.py` | Data-only ABCD with region A blinded |
| `root_stack_plots.py` | PyROOT stack and overlay plots |

## Requirements

On lxplus (EL9):

```bash
source /cvmfs/sft.cern.ch/lcg/views/LCG_109/x86_64-el9-gcc15-opt/setup.sh
pip install --user ./mdmm    # bundled copy of the mdmm package
```

The code uses `torch`, `numpy`, `pandas`, `matplotlib`, `uproot`, `awkward`, `pyarrow`, `mdmm` and PyROOT. The job wrapper also checks that `xgboost`, `optuna` and `sklearn` import.

## Network

```
20 inputs → BatchNorm → Linear(200) + ReLU → BatchNorm
    ├─ Linear(200) + ReLU → Dropout(0.2) → Linear(1) + Sigmoid → DNN1
    └─ Linear(200) + ReLU → Dropout(0.2) → Linear(1) + Sigmoid → DNN2
```

Inputs: `leppt`, `lepeta`, `first_jet_eta`, `second_jet_eta`, `pT1_by_mbb`, `pT2_by_mbb`, `Njets`, `pholead_eta`, `phosublead_eta`, `first_jet_B`, `second_jet_B`, `pholead_mvaID`, `phosublead_mvaID`, `pT1_by_mgg`, `pT2_by_mgg`, `delphi_gg`, `delphi_bb`, `delphi_bbgg`, `delphi_ggMET_Puppi`, `mass_point`.

## 1. Prepare the inputs

```bash
python3 Load_data.py
```

This reads `DiphotonTree/Resolved` from the merged signal and background ROOT files on EOS and writes:

```
Torch_Input/sig_Resolved_parametric_mgg.pt
Torch_Input/bkg_Resolved_parametric_mgg.pt
```

Each file holds `X` (features), `w` (`evt_wgt`), `features` (names, in order) and `Mgg` (`CMS_hgg_mass`, used only for decorrelation).

## Common to both trainings

- **Weights:** within each class, weights are replaced by their absolute values and rescaled to keep the original sum. The signal sum is then scaled to equal the background sum.
- **Split:** stratified 60/20/20 train/validation/test with seed 42.
- **Constrained optimisation:** BCE (summed over both heads) is minimised subject to upper limits on the penalty terms, using MDMM with learned Lagrange multipliers and the Adamax optimiser.
- **DisCo:** distance correlation between DNN1 and DNN2 on background.
- **Closure:** ABCD non-closure on background, with bin edges drawn at random score quantiles in each batch.

## 2. Baseline training: `Disco_NN_MDMM_v2.py`

```bash
python3 Disco_NN_MDMM_v2.py --eps_disco 0.01 --eps_closure 0.05 --model_ext v0
```

| Argument | Default | Meaning |
|---|---|---|
| `--method` | `mdmm` | `mdmm` (constrained) or `fixed` (weighted sum) |
| `--eps_disco` | 0.01 | Limit on DisCo(DNN1, DNN2) |
| `--eps_closure` | 0.05 | Limit on non-closure |
| `--max_epochs` | 800 | Maximum epochs |
| `--patience` | 50 | Early-stopping patience |
| `--batch_size` | 4096 | Batch size |
| `--seed` | 42 | Random seed |
| `--model_ext` | `v0` | Output folder suffix |

The input paths are hard-coded to `Torch_Input/{sig,bkg}_Resolved_parametric_m_hyp.pt`. These older files call the mass feature `m_hyp`, so a model trained on them **cannot be used with `Disco_NN_inference.py`**, which requires `mass_point`.

Outputs, in `Model_output/double_disco_<method>_<model_ext>/`:

- `double_disco.pt` (final model, best epoch) and `double_disco_best_<method>.pt`
- loss, multiplier, ROC, DNN1–DNN2 plane and closure-scan plots
- `run_info.txt` (arguments, environment, features, hyperparameters, results)

## 3. Training with m_γγ decorrelation: `Train_mgg_decorr_v2.py`

Adds constraints on DisCo(DNN1, m_γγ) and DisCo(DNN2, m_γγ) for background in 10–70 GeV. For these terms, all background in a batch is given one randomly chosen mass hypothesis. Validation averages over all hypotheses.

```bash
python3 Train_mgg_decorr_v2.py \
    --eps_disco 0.01 --eps_closure 0.12 --eps_mass 0.015 \
    --eps_shape 0.05 --eps_bcediff 0.05 \
    --batch_size 12288 --model_ext my_model
```

| Argument | Default | Meaning |
|---|---|---|
| `--sig`, `--bkg` | `Torch_Input/*_mgg.pt` | Input files |
| `--mass_feature` | `mass_point` | Mass input, or `none` for non-parametric |
| `--drop_features` | none | Inputs to remove |
| `--mgg_range` | 10 70 | Decorrelation window (GeV) |
| `--eps_disco` | 0.03 | Limit on DisCo(DNN1, DNN2) |
| `--eps_closure` | 0.15 | Limit on non-closure |
| `--eps_mass` | 0.01 | Limit on each DisCo(DNN, m_γγ) |
| `--eps_shape` | off | Limit on m_γγ shape difference of regions A, B, C from D |
| `--eps_bcediff` | off | Limit on \|BCE1 − BCE2\| |
| `--lr`, `--lambda_lr` | 0.001, 0.05 | Learning rates for weights and multipliers |
| `--max_epochs`, `--patience` | 800, 50 | Stopping settings (at least 30 epochs are run) |
| `--batch_size`, `--seed` | 4096, 42 | Batch size and seed |
| `--model_ext` | `mgg_v0` | Output folder suffix |
| `--save_epoch` | none | Also save the model at this epoch |

To use a different base module, set `BASE=<module_name>`.

The best epoch is the one with the lowest validation BCE among those with every constraint within 1.1 × its limit. If none qualifies, the least violating epoch is saved and a warning is printed.

Outputs, in `Model_output/double_disco_mdmm_<model_ext>/`: `double_disco.pt`, `loss_curves.png`, `multipliers.png`, `roc.png`, `dnn1_dnn2_plane.png`, `closure_scan.png`, `mgg_plots/` and `run_info.txt`. Set `DNN_OUTPUT_DIR` to change the `Model_output` location.

## 4. HTCondor submission

`condor_DNN_Training/arguments.txt` has one job per line:

```
<name>  <eps_disco>  <eps_closure>  <eps_mass>  <batch_size>
```

```bash
mkdir -p condor_DNN_Training
condor_submit submit_training.sub
```

The wrapper runs the decorrelation training with `--mass_feature mass_point --eps_shape 0.05 --eps_bcediff 0.05`, then copies the results to `Model_output/<name>/double_disco_mdmm_<name>/` on EOS. Each job requests 4 CPUs, 16 GB of memory, 20 GB of disk and the `workday` flavour. No GPU is requested.

**Known issues**

- **The batch size is ignored.** `run_training_v2.sh` reads only the first four columns, so jobs run with 4096 whatever the fifth column or folder name says. To fix it, add `batch_size="${5:-4096}"` below `eps_mass="$4"`, and `--batch_size "$batch_size"` inside `CMD=( ... )`. Check `run_info.txt` for the value a model actually used.
- **Failed jobs can keep restarting.** `periodic_release` releases any job that has been held for 60 s, including jobs held by `on_exit_hold`. Check `condor_q` for repeating jobs.
- The paths in the submit file and wrapper point to one user's EOS area. Edit them before use.

## 5. Inference: `Disco_NN_inference.py`

There are no command-line arguments. Edit the configuration block at the top of the script:

| Setting | Meaning |
|---|---|
| `MODEL_FILE` | Trained `double_disco.pt` |
| `SIG_FILE`, `BKG_FILE` | Merged ROOT files |
| `DATA_BASE` | Merged data parquet folder |
| `parquet_dir` | Output folder for scored parquet files |
| `SRC_DIR`, `RUN_DIR` | Plot locations (`SRC_DIR` must contain `index.php` and `res/`) |
| `LUMI`, `fraction` | Luminosity and fraction of data used |
| `SIGNAL_XSEC`, `XSECS` | Cross sections (pb) |
| `BLIND_SR` | Hide data in region A |

```bash
python3 Disco_NN_inference.py
```

**Before running:** `LUMI = 109.0` with `fraction = 1`, while the comment beside `LUMI` and the data label refer to a 1/3 sample. Check that the two settings match what you intend.

### Regions

```
DNN2 ≥ t2 |   C    |  A (signal region)
DNN2 < t2 |   D    |  B
          +--------+-------------------
           DNN1<t1   DNN1 ≥ t1
```

The background prediction is N_A = N_B × N_C / N_D.

### Procedure

1. Signal events are scored with their own `mass_point`. For each hypothesis, all background and data events are re-scored with `mass_point` fixed to that mass.
2. For each mass, `t1` and `t2` are scanned from 0.20 in steps of 0.05, using simulation. A pair must meet these conditions:
   - at least 1000 raw background MC events in each of B, C and D (200 for m ≤ 20)
   - signal contamination of at most 10% in B, C and D
   - signal fraction in A of at least 0.7 (0.4 at m = 20, 0.2 below 20)
3. Among the passing pairs, the one with the highest Asimov Z is chosen with |non-closure| ≤ 0.20. The limit is relaxed in steps of 0.05 up to 0.50. A mass with no passing pair is skipped.
4. ABCD yields, plots and the data-only estimate are produced.

### Outputs

| Location | Contents |
|---|---|
| `parquet_dir` | `{signal,background,data}_scored_DNN_M<mass>.parquet` |
| `DNN_plots_param/M<mass>/` | `cut_scan.csv`, `ABCD_yields.csv`, `ABCD_yields_mgg10_70.csv`, ROC, score and input plots, MC shape closure, data-driven prediction |
| `DNN_plots_param/` | `summary_all_masses.csv`, m_γγ shape and overlay plots |

The scored data parquet files include region A. Do not use them for unblinded studies before approval.

To score events in your own script:

```python
from disco_inference import load_model, scores_from_events

model, features = load_model("double_disco.pt")
scores = scores_from_events(df, model, features)   # (N, 2): DNN1, DNN2
```

`df` must contain every name in `features`, including `mass_point`. Pass raw values: normalisation is done inside the model.
