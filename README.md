# RWSD: Relevance-Weighted Self-Distillation for Brain Tumor Segmentation with Missing MRI Sequences

Code, data split and results for the paper *Relevance-Weighted Self-Distillation for Brain Tumor Segmentation with Missing MRI Sequences* by Shabir Ahmad Rather, Surjeet Singh Parihar, Tawseef Ahmed Teli and Ashaq Hussain Shah.

RW-SD trains a single 3D segmentation network (MONAI SegResNet) that keeps working when one or more of the four MRI sequences (T1, T1ce, T2, FLAIR) are missing. During training, random sequences are removed, and the network is pulled toward its own prediction from the complete scan (self-distillation). The strength of this pull is set separately for each tumor region and each combination of missing sequences. It comes from a relevance matrix that measures, on validation data, how much of each region's Dice survives when sequences are removed. The network and its inference cost are those of a standard SegResNet.

## Repository contents

| Path | Content |
|---|---|
| `RWSD_BrainTumor_Colab.ipynb` | The complete experiment notebook, with the outputs of the final executed run |
| `data/split.json` | The fixed split (300 train / 50 validation / 150 test case IDs), the two excluded case IDs and the split seed. File locations are written as `USE_YOUR_PATH/...` |
| `results/summary/` | All result tables (CSV), the case selection for the qualitative figure (JSON) and the figures produced by the notebook, on all 150 test cases |
| `results/patient_disjoint/` | Results on the 144 test cases that share no patient with training or validation, as reported in the revised paper: paired statistics against every baseline (`wilcoxon_holm_disjoint.csv`) and Dice per sequence combination (`per_combination_disjoint.csv`) |
| `results/runs/dropout_s0/relevance_validation_dice.csv` | The relevance matrix: validation Dice of the sequence-dropout model for every set of available sequences (as printed by the notebook, 3 decimals) |
| `results/runs/rmgsd_s0_sharp_lam0.5/` | Configuration and the fixed relevance weights (`gate.csv`) of the final RW-SD model |
| `results/runs/rmgsd_s0/` | Configuration of the linear-weighting ablation |
| `requirements.txt` | Python packages (all except MONAI, nibabel and connected-components-3d are preinstalled on Google Colab) |
| `CITATION.md` | How to cite this work |
| `LICENSE` | MIT licence |

## Data

The experiments use the **BraTS 2023 Adult Glioma (GLI) training data**. The MRI data are not included in this repository; they must be obtained from the official BraTS 2023 challenge (Synapse) under its terms of use.

The notebook expects the data under `USE_YOUR_PATH/data/` and accepts any of these layouts:
- the case folders unzipped (`BraTS-GLI-xxxxx-xxx/BraTS-GLI-xxxxx-xxx-t1n.nii.gz`, `-t1c`, `-t2w`, `-t2f`, `-seg`);
- one or more `.zip` archives of those folders, which are read in place without extracting them (as in our runs: `brats2023-part-1` and `brats2023-part-2`).

Our copy of the data contained 1,250 cases. Two cases (`BraTS-GLI-01462-000`, `BraTS-GLI-01486-000`) had empty segmentation files and were excluded automatically. From the remaining 1,248 cases, 500 were drawn with a fixed seed (2026) and split into 300 training, 50 validation and 150 test cases. `data/split.json` lists them, so the same split can be reused exactly.

Some BraTS 2023 patients were scanned at two time points (case IDs ending in `-000` and `-001`), and the split was drawn by case, not by patient. Six test cases belong to patients whose other scan is in the training set: `BraTS-GLI-00059-001`, `BraTS-GLI-00500-000`, `BraTS-GLI-00518-001`, `BraTS-GLI-00611-001`, `BraTS-GLI-00733-001` and `BraTS-GLI-01027-001`. The revised paper excludes them and reports all test results on the remaining 144 cases (140 patients). One validation case (`BraTS-GLI-00520-001`) shares a patient with a training case; validation data is used only for checkpoint selection and for the relevance matrix.

## Requirements

- Google Colab with a GPU. All runs used a single NVIDIA T4 (16 GB); one training epoch took about 4 minutes and peak GPU memory was below 7 GB.
- Google Drive with about 10 GB free for the preprocessed cache, checkpoints and results.
- Python packages: see `requirements.txt`. The notebook installs the missing ones itself.

## How to run

1. Open `RWSD_BrainTumor_Colab.ipynb` in Google Colab and select a GPU runtime.
2. In the first cell, replace `USE_YOUR_PATH` with your project folder on Google Drive (for example `/content/gdrive/MyDrive/RWSD`). Put the BraTS data in `USE_YOUR_PATH/data/`.
   - To reuse our exact split, copy `data/split.json` to `USE_YOUR_PATH/RMGSD/split.json` and replace `USE_YOUR_PATH` inside it with your folder. The file locations it stores assume our layout (two zip archives, `brats2023-part-1` and `brats2023-part-2`); with a different layout, edit the `files` entries to point to your files. Without a `split.json`, `prep` builds a new split from the cases it finds (seed 2026); it matches ours only if your copy contains exactly the same cases.
3. Every step is selected with the `MODE` setting (and, for training, `RUN` and a few method settings) in the first cell, followed by *Runtime > Run all*. All outputs are written to `USE_YOUR_PATH/RMGSD/`. Preprocessing, training, testing and the lesion-wise step save their progress (per case or per epoch), so after a disconnect the same step can be run again and it continues where it stopped. The relevance step (about 20 minutes) starts over.

### Notebook cells

| Cell | Purpose |
|---|---|
| 1 | Configuration: `MODE`, `RUN`, paths, split sizes, training, method and evaluation settings |
| 2 | Installs MONAI, nibabel and connected-components-3d |
| 3 | Imports, mounts Google Drive, defines the 15 sequence combinations |
| 4 | Data: finds the cases (folders or zips), builds the fixed split, preprocesses each case (crop to the brain, z-score per sequence, compact cache on Drive), copies the cache to local disk and defines the training data loader (two 128^3 patches per case, flips, intensity scaling and shifting) |
| 5 | Method: SegResNet, random sequence removal, the relevance weights, the segmentation loss (Dice + binary cross-entropy) and the distillation loss (temperature-scaled binary KL inside the tumor neighbourhood) |
| 6 | Sliding-window inference, Dice, HD95, calibration error (ECE) and the validation score used for checkpoint selection |
| 7 | Training with checkpointing and resuming, and the pilot run |
| 8 | Relevance matrix: Dice of the sequence-dropout model for all 15 sequence combinations on the validation cases |
| 9 | Test evaluation of every run on all 150 test cases and all 15 sequence combinations |
| 10 | Official BraTS 2023 lesion-wise Dice and HD95 (the evaluator is downloaded and patched for current pandas/NumPy versions) |
| 11 | Analysis: summary tables, paired Wilcoxon tests with Holm correction, bootstrap confidence intervals, effective distillation strength, calibration, figures |
| 12 | Runs the step selected by `MODE` |
| 13 | Qualitative figure: picks the two test cases whose RW-SD Dice without T1ce is closest to the median and plots them |

### Steps in order

| Step | `MODE` | Other settings | What it does |
|---|---|---|---|
| 1 | `prep` | | Builds the split and the preprocessed cache (about 15 minutes, once) |
| 2 | `pilot` | | Three short epochs to measure time per epoch and GPU memory |
| 3 | `train` | `RUN='dropout'` | Sequence-dropout baseline (`dropout_s0`) |
| 4 | `relevance` | | Relevance matrix from `dropout_s0` on the validation cases; the relevance weights are computed from it |
| 5 | `train` | see table below | All compared models |
| 6 | `test` | `TEST_RUNS` as in cell 1 | Test evaluation |
| 7 | `lesionwise` | `LESIONWISE_RUNS` as in cell 1 | Official lesion-wise metrics |
| 8 | `analyze` | `PROPOSED='rmgsd_s0_sharp_lam0.5'` | Tables, statistics and figures in `RMGSD/results/summary/` |
| 9 | (cell 13) | | Qualitative figure |

### Training runs

All runs use 60 epochs, AdamW (learning rate 2e-4, weight decay 1e-5), cosine decay, mixed precision, sequence-removal probability `P_DROP=0.5`, distillation temperature 2, a 10% warm-up of the distillation weight and seed 0. Settings that differ between runs:

| Run name | Model in the paper | `RUN` | `RUN_TAG` | `KD_LAMBDA` | `GATE_POWER` | `GATE_NORMALISE` |
|---|---|---|---|---|---|---|
| `dropout_s0` | Sequence dropout | `dropout` | `''` | (not used) | (not used) | (not used) |
| `uniform_sd_s0` | Uniform SD (lambda=1) | `uniform_sd` | `''` | 1.0 | (not used) | (not used) |
| `uniform_sd_s0_matched` | Uniform SD (lambda=0.85) | `uniform_sd` | `'_matched'` | 0.85 | (not used) | (not used) |
| `rmgsd_s0` | Linear weighting | `rmgsd` | `''` | 1.0 | 1.0 | True |
| `rmgsd_inverse_s0` | Inverted weighting | `rmgsd_inverse` | `''` | 1.0 | 1.0 | True |
| `rmgsd_s0_sharp_lam0.5` | **RW-SD** | `rmgsd` | `'_sharp_lam0.5'` | 0.5 | 3.0 | False |

The final RW-SD setting was chosen on the validation set between `KD_LAMBDA` 0.5 (validation score 0.821) and 1.0 (run `rmgsd_s0_sharp`, 0.816). The exact configuration of the final model is in `results/runs/rmgsd_s0_sharp_lam0.5/config.json`.

In the code, the relevance weights are called the *gate* (`gate.csv`, `GATE_POWER`, `GATE_FLOOR`), and the run names use the prefix `rmgsd`. The final RW-SD weights are `w = max((Dice(available) / Dice(all four))^3, 0.05)`, with the ratio capped at 1 and no rescaling.

## Results

Test Dice on the 144 patient-disjoint test cases, as reported in the revised paper, with all four sequences (complete) and averaged over the 14 combinations with at least one missing sequence (incomplete). An asterisk marks a baseline that RW-SD beats significantly on the incomplete combinations (paired Wilcoxon, Holm-corrected; `results/patient_disjoint/wilcoxon_holm_disjoint.csv`):

| Method | Complete WT | Complete TC | Complete ET | Incomplete WT | Incomplete TC | Incomplete ET |
|---|---|---|---|---|---|---|
| Sequence dropout | 0.907 | 0.876 | 0.842 | 0.834* | 0.714 | 0.628 |
| Uniform SD (lambda=1) | 0.898 | 0.850 | 0.809 | 0.837* | 0.706* | 0.593* |
| Uniform SD (lambda=0.85) | 0.901 | 0.867 | 0.824 | 0.841 | 0.711* | 0.599* |
| Inverted weighting | 0.891 | 0.850 | 0.802 | 0.829* | 0.691* | 0.571* |
| Linear weighting | 0.899 | 0.851 | 0.808 | 0.838* | 0.711* | 0.608* |
| **RW-SD (ours)** | 0.908 | 0.877 | 0.842 | 0.842 | 0.719 | 0.629 |

The same table on all 150 test cases, as produced by the notebook (`results/summary/summary_dice.csv`):

| Method | Complete WT | Complete TC | Complete ET | Incomplete WT | Incomplete TC | Incomplete ET |
|---|---|---|---|---|---|---|
| Sequence dropout | 0.906 | 0.876 | 0.843 | 0.833 | 0.715 | 0.630 |
| Uniform SD (lambda=1) | 0.898 | 0.851 | 0.809 | 0.836 | 0.706 | 0.594 |
| Uniform SD (lambda=0.85) | 0.901 | 0.868 | 0.825 | 0.840 | 0.711 | 0.600 |
| Inverted weighting | 0.890 | 0.849 | 0.801 | 0.828 | 0.691 | 0.571 |
| Linear weighting | 0.899 | 0.852 | 0.810 | 0.837 | 0.712 | 0.611 |
| **RW-SD (ours)** | 0.908 | 0.877 | 0.842 | 0.841 | 0.719 | 0.631 |

`results/summary/` also contains:
- per-combination Dice (`per_subset_dice.csv`);
- paired statistics against every baseline (`wilcoxon_holm.csv`);
- calibration (`ece.csv`) and official lesion-wise metrics (`lesionwise_summary.csv`);
- the effective distillation strength of each run (`effective_kd.csv`).

## Citation

See `CITATION.md`.

## Licence

MIT, see `LICENSE`. The BraTS data are subject to their own terms of use and are not covered by this licence.
