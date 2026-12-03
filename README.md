# EEG Motor-Imagery Wheelchair Control

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.14.1](https://img.shields.io/badge/PyTorch-2.14.1-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MNE-Python 1.13.2](https://img.shields.io/badge/MNE--Python-1.13.2-2C3E50)](https://mne.tools/)
[![Dataset BCI IV-2a](https://img.shields.io/badge/Dataset-BCI%20IV--2a-1D3557)](https://www.bbci.de/competition/iv/#dataset2a)

**Cross-subject motor-imagery EEG decoding with Euclidean Alignment and uncertainty-aware command rejection for safer brain-controlled wheelchairs.**

This repository investigates whether **unsupervised Euclidean Alignment (EA)** combined with **calibrated predictive-entropy command rejection** makes 4-class EEG motor-imagery decoding accurate and safe enough for wheelchair control—both across sessions (`T → E`, same user) and for unseen users (Leave-One-Subject-Out, `LOSO`), strictly **without leaking test labels** into preprocessing, hyperparameter selection, ensembling, or calibration.

---

## Table of Contents

- [Project Overview](#project-overview)
- [Headline Results](#headline-results)
- [Key Features](#key-features)
- [Tech Stack](#tech-stack)
- [Architecture & Data Flow](#architecture--data-flow)
- [Project Structure](#project-structure)
- [Installation & Setup](#installation--setup)
- [Environment Variables & Runtime Configuration](#environment-variables--runtime-configuration)
- [API Documentation](#api-documentation)
  - [Core Library (`src/`)](#core-library-src)
  - [Experiment CLI Runners (`experiments/`)](#experiment-cli-runners-experiments)
- [Usage Instructions](#usage-instructions)
- [Results & Visual Gallery](#results--visual-gallery)
- [References](#references)

---

## Project Overview

Brain-controlled wheelchairs translate non-invasive motor-imagery (MI) EEG signals into discrete navigation commands. Two major barriers block practical deployment:
1. **Distribution shift across days and users:** Spatial covariance shifts significantly between sessions and subjects, degrading cross-subject generalization (`44.44%` zero-shot 4-class accuracy without alignment).
2. **Unsafe misclassifications:** Standard classifiers always emit a command even on noisy or ambiguous trials, causing unwanted wheelchair motion.

### Dataset & Command Mapping

All experiments use the **BCI Competition IV-2a** dataset (`9` subjects `A01`–`A09`, `22` EEG + `3` EOG channels, `250 Hz`, `2` sessions `T` and `E` recorded on different days, `288` trials per session = `6 runs × 48 trials`, `72` trials per class):

| GDF Cue Code | Motor Imagery Task | Class Index | Wheelchair Command |
|---|---|---|---|
| `769` | Left hand | `0` | `LEFT` |
| `770` | Right hand | `1` | `RIGHT` |
| `771` | Both feet | `2` | `FORWARD` |
| `772` | Tongue | `3` | `STOP` |

> **Honest Protocol Guarantee:** Every architectural choice, epoch count, fusion weight, temperature scalar $T$, and entropy threshold $\tau$ is selected **strictly on training-session CV (`T`)** (within-subject) or **other unseen users / training subjects** (cross-subject). Evaluation session `E` labels are used strictly once at test time.

---

## Headline Results

### Within-Subject (`Train T → Test E`, Mean of 9 Subjects, Chance = 25%)

| Method | 1 Model | Ensemble | ECE (Raw → Cal) | AUROC (Error) | 80% Cov: Acc / False per 100 | Source |
|---|---|---|---|---|---|---|
| Baseline EEGNet (No EA, Config A) | `68.20%` | `73.53%` (5 nets) | `2.8% → 1.8%` | `0.783` | `78.5%` / `17.9` | [Stage B](results/stageB/summary.md) |
| + Euclidean Alignment (EA, offline) | `71.40%` | `76.16%` (5 nets) | `4.2% → 2.9%` | `0.807` | `82.0%` / `14.9` | [Stage A](results/ea/summary.md), [Stage B](results/stageB/summary.md) |
| + S&R Augmentation (`AUGSR`, 15 nets) | `74.84%` | `79.48%` (15 nets) | `5.10% → 1.83%` | `0.827` | `86.61%` / `10.8` | [Stage B Aug](results/stageB_aug/summary.md) |
| **+ Honest LEMC + Sparse Fusion (`w=0.1`)** | — | **`80.09%`** (`80.13%` LEMC) | **`3.25% → 1.68%`** | **`0.822`** | **`86.72%`** / **`11.0`** | [LEMC](results/lemc/summary.md) |
| + Pseudo-Online EA (first 48 trials, `LEMC+Sparse`) | — | `78.24%` (`77.22%`*) | `1.44% → 3.88%` | `0.813` | `83.23%` / `13.9` | [LEMC](results/lemc/summary.md) |

*\*`77.22%` in the `within_online48` rejection row scores trials `49–288` after the 48-trial calibration block; `78.24%` scores all `288` trials using the first-48 EA reference. For comparison, Nzakuna et al. (2025) report `75.35%` (honest 15-net EMCD) and `80.40%` (LEMC-FTDB fitted on test labels).*

### Cross-Subject (Leave-One-Subject-Out, 3-Seed Ensemble)

| Method | 1 Model | Ensemble | vs Old EA (`p`) | 80% Cov: Acc / False per 100 | Source |
|---|---|---|---|---|---|
| LOSO No EA (Baseline) | `44.44%` | `45.60%` | — | `49.7%` / `39.5` | [Stage A](results/ea/summary.md), [Stage B](results/stageB/summary.md) |
| LOSO + EA (offline) | `52.85%` | `54.63%` | `+8.41 pp` (`p=0.004`, 1-net) | `59.52%` / `32.0` | [Stage A](results/ea/summary.md), [Cross](results/cross/summary.md) |
| LOSO + EA + S&R + BatchNorm Adapt (`B5`, offline) | `57.50%` | `59.49%` | `8/9` (`p=0.012`) | `64.53%` / `28.0` | [Cross](results/cross/summary.md) |
| LOSO + EA + S&R + BatchNorm Adapt (`B5`, first 48 trials) | `55.52%` | `57.13%` | `8/9` (`p=0.027`) | `62.89%` / `29.3` | [Cross](results/cross/summary.md) |
| **LOSO + EA + S&R + 48-Trial Fine-Tuning (`FT48`)** | **`62.04%`** | **`63.75%`** | **`9/9` (`p=0.004`)** | **`70.91%`** / **`22.9`** | [Cross](results/cross/summary.md) |

---

## Key Features

- **Verified PyTorch EEGNet (`src/models.py`):** Exact Lawhern et al. (2018) architecture (`F1=8`, `D=2`, `F2=16`, `kernel_length=125`, `separable_kernel_length=31`) with spatial (`1.0`) and dense (`0.25`) L2 max-norm constraints plus an optional `FTDropBlock` port (Nzakuna et al., 2025).
- **Unsupervised Euclidean Alignment (`src/alignment.py`):** Centers each session or calibration block's mean spatial covariance on the identity ($R^{-1/2} X_i$) with zero labels—tested in offline (`288` trials) and realistic pseudo-online (`24` / `48` calibration trials) modes, cutting LOSO convergence epochs by ~43% (`476 → 272`).
- **Segmentation & Recombination Augmentation (`AUGSR`):** Synthesizes augmented trials from 8 time segments drawn from same-class (and same-subject in LOSO) training trials (`+2.91 pp` on `T`-CV, `p=0.008`).
- **Mentor's Sparse Representation Classifier & Fusion (`src/mentor_pipeline.py`):** Full implementation of Sreeja & Samanta (2019): Chebyshev Type II multi-band filtering (`1–9` sub-bands), multi-class CSP (`10` filters), `coif1` DWT wavelet energy/entropy, L2-normalized training-segment dictionaries, batched Orthogonal Matching Pursuit (`OMP`), decision rules `R1`–`R4`, and log-probability fusion with EEGNet.
- **Honest LEMC Ensembling (`experiments/run_lemc.py`):** Per-member temperature scaling + learned `2 → 16 → 8 → 1` weighting MLP trained strictly on session-`T` cross-validation outputs.
- **Calibration & Selective Command Rejection (`src/uncertainty.py`):** Temperature scaling, ECE/NLL/Brier diagnostics, predictive entropy / mutual information / `1 - max p`, risk-coverage curves, AURC, error-detection AUROC, and safety-oriented operating points (`cov80`, `acc_target`, `cov80_artifact` via robust z-score on EEG peak-to-peak & EOG log-variance).
- **Resumable Overnight Experiment Orchestrators (`experiments/overnight*.py`):** Multi-lane CPU/GPU runners with atomic `.tmp → .json` writes, automatic resume, retry logic, 60–75 minute stall watchdogs, Windows sleep prevention, and `--smoke` fast-test modes.

---

## Tech Stack

| Layer | Technologies & Versions |
|---|---|
| **Language** | Python `3.11` |
| **Deep Learning** | PyTorch `2.14.1` (`cu130` CUDA wheel), `braindecode==1.8.1` (reference verification & EMS) |
| **EEG & Signal Processing** | MNE-Python `1.13.2`, SciPy (Chebyshev II SOS, `sosfiltfilt`, Wilcoxon tests, scalar optimization), `PyWavelets==1.8.0` |
| **ML & Data** | NumPy, Scikit-learn (CSP/stratified splits/metrics/OMP validation), Pandas |
| **BLAS Backend** | OpenBLAS (`libblas=*=*openblas` pinned to prevent Windows MKL `0xC06D007F` kernel crashes) |
| **Visualization & Notebooks** | Matplotlib, Seaborn, Jupyter, IPykernel |

---

## Architecture & Data Flow

```mermaid
flowchart TD
    A["Raw GDF Recording (22 EEG + 3 EOG @ 250 Hz)"] --> B["preprocess.py: Drop EOG -> 8-30 Hz Zero-Phase FIR -> 0-4 s Epoch (22 x 1000 uV)"]
    B --> C["alignment.py: Unsupervised Euclidean Alignment R^(-1/2) X_i (Offline / First 24 or 48 Trials)"]
    C --> D["train.py: ChannelScaler (fit on training trials only)"]
    
    D --> E1["Branch 1: PyTorch EEGNet + AUGSR (15-model LEMC Ensemble)"]
    B --> E2["Branch 2: mentor_pipeline.py (9 Cheby-II Bands + CSP + coif1 Wavelet Energy + Batched OMP R4)"]
    
    E1 --> F["Log-Probability Fusion: log p_LEMC + 0.1 * log p_sparse"]
    E2 --> F
    
    F --> G["uncertainty.py: Temperature Scaling (T fit on T-CV or Other New Users)"]
    G --> H{"Predictive Entropy H(p) <= tau<br/>(and optional Artifact robust-z <= 3)"}
    
    H -- "Accept (Confident)" --> I["Issue Wheelchair Command: LEFT | RIGHT | FORWARD | STOP"]
    H -- "Reject (Uncertain)" --> J["Hold / No Command Issued (Safety Gate)"]
```

### Cross-Subject Adaptation Modes (`experiments/run_cross.py`)
1. **`NONE` (Zero-Shot):** Source LOSO models trained with EA + subject-stratified `GroupNet` S&R evaluated directly on EA-aligned target trials.
2. **`BN` (Unsupervised BatchNorm Adaptation, `B5`):** Resets and recomputes all `BatchNorm2d` running mean/variance statistics on the new user's unlabelled EEG trials (all `288` offline or first `48` online) with no gradient updates.
3. **`FT48` (Few-Shot Fine-Tuning, `B6`):** Starts from `BN(first 48)` and fine-tunes all layers on the first `48` labelled trials (`12` per class, Adam `1e-4`, `batch_size=16`, `60` epochs, S&R enabled), evaluated strictly on trials `49–288`.

---

## Project Structure

```text
wheel-chair-movement-using-EEG/
├── Dataset/                           # [Not tracked in git] Raw BCI IV-2a GDFs & official .mat labels
│   ├── BCICIV_2a_gdf/                 #   A01T.gdf .. A09E.gdf (18 files)
│   └── true_labels/                   #   A01T.mat .. A09E.mat (official competition labels)
├── src/                               # Reusable core Python library
│   ├── data.py                        #   GDF loading, channel mapping, true_labels, artifact masks
│   ├── preprocess.py                  #   Configs A/B/C/D/AC, continuous filtering, epoch caching
│   ├── alignment.py                   #   Euclidean Alignment (covariance, inv_sqrtm, align_self)
│   ├── models.py                      #   EEGNet & FTDropBlock with max-norm weight constraints
│   ├── train.py                       #   ChannelScaler, GPU batching, training loop, metrics
│   ├── mentor_pipeline.py             #   Sub-bands, CSP, segmentation, coif1 DWT, batched OMP (R1-R4)
│   ├── uncertainty.py                 #   Temperature scaling, ECE/NLL/Brier, entropy/MI, AURC, safety metrics
│   ├── results_io.py                  #   Load saved JSON runs and pool multi-seed predictions
│   └── plots.py                       #   Training curve grids, confusion matrices, recall heatmaps
├── experiments/                       # Resumable experiment runners & unattended orchestrators
│   ├── run_experiments.py             #   Baseline T-CV config selection, T->E, LOSO (Notebook 04)
│   ├── run_all.ps1                    #   PowerShell sequential wrapper for run_experiments.py
│   ├── run_mentor.py                  #   Sparse OMP grid + EEGNet variant ablation + fusion (Notebook 05)
│   ├── extra_p0.py                    #   Segment-random vs trial-level CV leakage audit
│   ├── run_ea.py                      #   Stage A: EA within-subject & LOSO offline/online24/online48
│   ├── run_calib.py                   #   Stage B/C: calibration, artifacts, rejection analysis (Notebook 08)
│   ├── run_improve.py                 #   Screening 6 improvements (FTDB, PREPD, AUGSR, AUGNS, RECIPE, CLEAN)
│   ├── run_ens.py                     #   15-seed AUGSR ensemble + MC Dropout (50/200 passes) + Stage B
│   ├── run_lemc.py                    #   Honest LEMC MLP + sparse fusion + paper protocol audit (Notebook 09)
│   ├── run_cross.py                   #   Cross-subject B4-B6: GroupNet S&R, BN adaptation, FT48
│   ├── overnight.py                   #   Multi-lane watchdog orchestrator (--plan mentor|ea|calib)
│   ├── overnight_improve.py           #   Automated screening + decision + T->E orchestrator
│   ├── overnight_ens.py               #   15-seed ensemble + T-CV + export orchestrator
│   ├── overnight_cross.py             #   3-lane LOSO training + adaptation orchestrator
│   └── launch_overnight.py            #   Detached Windows background process launcher
├── notebooks/                         # Executed Jupyter notebooks with analysis & plots
│   ├── 01_data_exploration.ipynb      #   Channel layout, trial timeline, expert artifact inspection
│   ├── 02_preprocessing.ipynb         #   EOG removal, 8-30 Hz FIR filter & C3/C4 ERD verification
│   ├── 03_eegnet_baseline.ipynb       #   EEGNet verification vs braindecode (r = 0.99)
│   ├── 04_standard_protocol.ipynb     #   T-CV selection (Config A, 446 epochs), T->E & LOSO baselines
│   ├── 05_mentor_pipeline.ipynb       #   Sparse OMP evaluation, protocol leakage analysis, fusion
│   ├── 06_euclidean_alignment.ipynb   #   Stage A write-up: covariance alignment & LOSO gains
│   ├── 08_calibration_rejection.ipynb #   Stage B/C: reliability diagrams, AURC, false-command drops
│   └── 09_improved_eegnet.ipynb       #   AUGSR, 15-net ensemble, honest LEMC & final safety metrics
├── tests/                             # Standalone unit & numerical equivalence tests
│   ├── test_alignment.py              #   Identity mean covariance, trial-order invariance, inv_sqrtm
│   ├── test_mentor_pipeline.py        #   DWT energy conservation, OMP == sklearn orthogonal_mp, CSP
│   └── test_uncertainty.py            #   Temperature recovery, ECE, Brier/NLL, AURC, selective_metrics
├── results/                           # Saved metrics JSON/MD summaries, CSVs, and 55+ figures
│   ├── figures/                       #   Publication-ready PNG plots from notebooks 01-09
│   ├── runs/, mentor/, ea/, ...       #   Per-run JSON outputs (skipped automatically on resume)
│   └── selection.json                 #   T-CV selected preprocessing config & epoch count
├── environment.yml                    # Conda environment specification (eeg-bci)
├── PROJECT_HANDOFF.md                 # Session log & architecture notes
├── README.md                          # Project documentation
└── .gitignore                         # Excludes Dataset/, data_processed/, checkpoints/, logs
```

---

## Installation & Setup

### 1. Clone the Repository & Create the Conda Environment

```bash
git clone https://github.com/rehanshaik108834-collab/wheel-chair-movement-using-EEG.git
cd wheel-chair-movement-using-EEG

conda env create -f environment.yml
conda activate eeg-bci
python -m ipykernel install --user --name eeg-bci --display-name "Python (eeg-bci)"
```

> **GPU Note:** `environment.yml` installs PyTorch `2.14.1` with `--extra-index-url https://download.pytorch.org/whl/cu130` (for CUDA 13.0 / RTX 50-series). Adjust the CUDA wheel index URL in `environment.yml` if your GPU/driver uses a different CUDA version (e.g., `cu126`). CPU execution works automatically via `DEVICE` fallback in `src/train.py`, though training is slower.

### 2. Prepare the Dataset

Raw EEG recordings and evaluation labels are excluded from git (`.gitignore`) and must be placed manually:

1. Download the **BCI Competition IV-2a** GDF files (`A01T.gdf`–`A09E.gdf`) into:
   ```text
   Dataset/BCICIV_2a_gdf/
   ```
2. Download the official competition evaluation labels (`true_labels.zip` from `bbci.de`) and extract `A01T.mat`–`A09E.mat` into:
   ```text
   Dataset/true_labels/
   ```

Preprocessed `.npz` caches (`data_processed/config_<X>/`) are **built automatically** on first call to `src/preprocess.py:load_config_data()`.

---

## Environment Variables & Runtime Configuration

This repository runs locally without `.env` files, external APIs, or secrets. The following OS environment variables are used by the parallel orchestrators (`experiments/overnight.py`, `experiments/overnight_improve.py`, `experiments/overnight_ens.py`) to prevent CPU thread oversubscription and enable live log monitoring:

| Variable | Value in Orchestrators | Purpose |
|---|---|---|
| `OPENBLAS_NUM_THREADS` | `3`–`6` per lane | Caps OpenBLAS threads across concurrent CPU/GPU subprocess lanes (`libblas=*=*openblas` is pinned in `environment.yml` to prevent Windows MKL crashes in Jupyter). |
| `OMP_NUM_THREADS` | `3`–`6` per lane | Matches OpenMP thread count per worker process. |
| `PYTHONUNBUFFERED` | `"1"` | Disables stdout buffering so watchdog monitors (`60–75` min timeout) detect active progress in `.out` log files. |

---

## API Documentation

### Core Library (`src/`)

<details>
<summary><strong>1. Data & Preprocessing — <code>src/data.py</code>, <code>src/preprocess.py</code></strong></summary>

- **`data.load_raw(subject: str, session: str = "T", preload: bool = True) -> mne.io.BaseRaw`**
  Loads `<subject><session>.gdf`, sets the 3 EOG channel types, renames the 22 EEG channels to 10–20 labels (`EEG_CHANNELS`), and attaches `colin27_1020`.
- **`data.labelled_events(raw: mne.io.BaseRaw, subject: str, session: str) -> tuple[np.ndarray, dict]`**
  Extracts all `288` cue sample indices paired with official `.mat` labels (`0..3`), asserting agreement with GDF cue codes (`769–772`) on session `T`.
- **`data.trial_rejected_mask(raw: mne.io.BaseRaw) -> np.ndarray`**
  Returns a `(288,)` boolean array indicating expert-marked artifact trials (event `1023`).
- **`preprocess.load_config_data(config: str, subject: str, session: str) -> tuple[np.ndarray, np.ndarray]`**
  Returns cached `(X, y)` where `X` is `(288, 22, n_times)` `float32` (in $\mu\text{V}$, except Config `D` which outputs unitless EMS) and `y` is `(288,)` `int64`. Available `CONFIGS`:
  - `"A"` *(final)*: `8–30 Hz` zero-phase FIR, `0–4 s` (`1000` samples)
  - `"B"`: `8–30 Hz` FIR, `0.5–4.5 s`
  - `"C"`: `4–38 Hz` FIR, `0.5–4.5 s`
  - `"D"`: no band-pass, `-0.5–4.0 s`, causal exponential moving standardization (`factor_new=1e-3`)
  - `"AC"`: `8–30 Hz` order-6 Chebyshev Type II (`cheby2_sos`), `0–4 s`

</details>

<details>
<summary><strong>2. Euclidean Alignment — <code>src/alignment.py</code></strong></summary>

- **`alignment.trial_covariances(X) -> np.ndarray`**: Computes `(n, ch, ch)` normalized spatial covariance $X_i X_i^\top / T$.
- **`alignment.reference_covariance(X) -> np.ndarray`**: Computes arithmetic mean covariance $R$.
- **`alignment.inv_sqrtm(R, eps=1e-10) -> np.ndarray`**: Computes symmetric $R^{-1/2}$ via `np.linalg.eigh` with eigenvalue floor `eps * w.max()`.
- **`alignment.align(X, R) -> np.ndarray`**: Applies $R^{-1/2} X_i$ to `(n, ch, T)` trials, returning `float32`.
- **`alignment.align_self(X) -> tuple[np.ndarray, np.ndarray]`**: Computes `R = reference_covariance(X)` and returns `(align(X, R), R)`.

</details>

<details>
<summary><strong>3. Models & Training — <code>src/models.py</code>, <code>src/train.py</code></strong></summary>

- **`models.EEGNet(...)`**:
  - Signature: `(n_channels=22, n_times=1000, n_classes=4, F1=8, D=2, F2=16, kernel_length=125, separable_kernel_length=31, pool1=4, pool2=8, dropout=0.5, bn_momentum=0.01, bn_eps=1e-3, spatial_max_norm=1.0, dense_max_norm=0.25, drop_type="dropout", block_size=15)`
  - `forward(x)`: `(B, C, T) -> (B, n_classes)` raw logits.
  - `apply_constraints()`: Enforces L2 `torch.renorm` max-norm bounds on `conv_spatial` and `classifier`.
- **`models.FTDropBlock(drop_prob=0.5, block_size=15)`**: Contiguous feature-time DropBlock regularizer used when `drop_type="ftdb"`.
- **`train.ChannelScaler`**: `.fit(X)` computes per-channel mean/std across `(trials, time)` on training data; `.transform(X)` returns standardized `float32`.
- **`train.train_model(model, X_train, y_train, X_val=None, y_val=None, *, lr=1e-3, batch_size=64, max_epochs=300, patience=50, seed=0, full_train_eval=True)`**: Trains with Adam + CrossEntropy, calls `apply_constraints()` per step, restores best validation loss weights if `X_val` is provided, and returns `(model, history)`.
- **`train.predict_logits(model, X, batch_size=256)`** & **`train.classification_metrics(y_true, y_pred)`**: Returns raw logits and `{"accuracy", "kappa", "macro_f1"}`.

</details>

<details>
<summary><strong>4. Mentor's Sparse Pipeline — <code>src/mentor_pipeline.py</code></strong></summary>

- **`load_band_epochs(subject, session, bands, channels="all")`**: Continuous Chebyshev Type II SOS filtering + `0–4 s` epoching (`"all"` = 22 channels, `"motor"` = 14 channels `MOTOR_IDX`).
- **`segment(X, seg_seconds)`**: Splits `(trials, ch, T)` into `(trials, n_seg, ch, seg_len)`.
- **`wavelet_energy(S)` / `wavelet_entropy(S)` / `features(X_by_band, seg_seconds, feature="energy")`**: Level-1 `coif1` DWT (`mode="periodization"`) concatenated across bands.
- **`fit_csp(X_by_band, y, n_components=10)` / `apply_csp(csps, X_by_band)`**: Multi-class Ledoit-Wolf regularized CSP fitted per band on training trials only.
- **`SparseRepresentationClassifier(n_classes=4, max_atoms=64, batch=2048)`**:
  - `.fit(F, y)`: Stores L2-normalized segment atoms.
  - `.sparse_codes(Y)`: Batched OMP stopping when $\|r\|^2 \le \operatorname{var}(y)$ or `max_atoms`.
  - `.scores(F)`: Returns dict of `"R1"`, `"R2"`, `"R3"`, `"R4"` class scores `(n, 4)` (higher = more likely).
- **`trial_scores(seg_scores, n_trials, n_seg)`**: Sums segment scores per trial.

</details>

<details>
<summary><strong>5. Calibration & Uncertainty Rejection — <code>src/uncertainty.py</code></strong></summary>

- **Calibration:** `softmax(z)`, `nll(p, y)`, `brier(p, y)`, `reliability(p, y, n_bins=15)`, `ece(p, y, n_bins=15)`, `fit_temperature(logits, y, bounds=(0.05, 20.0))` (minimizes NLL via bounded Brent optimization).
- **Uncertainty Scoring (higher = more uncertain):** `entropy(p)` (nats), `one_minus_maxprob(p)`, `mutual_information(member_probs)`.
- **Rejection & Safety Metrics:**
  - `risk_coverage(score, correct)`, `aurc(score, correct)`, `auroc_error(score, correct)`
  - `threshold_for_coverage(score_cal, coverage)`, `threshold_for_accuracy(score_cal, correct_cal, target, min_accepted=20)`
  - `selective_metrics(p, y, accept)` $\to$ `{"coverage", "accepted_accuracy", "false_per_100", "false_by_command_per_100", "n_trials"}`
  - `robust_z(x, ref=None)` $\to$ median/MAD z-score for artifact detection.

</details>

### Experiment CLI Runners (`experiments/`)

Every CLI script supports `--smoke` (writes to `*_smoke/` directories for quick verification) and automatically skips runs whose output `.json` already exists.

| Script | CLI Phases & Flags | Outputs |
|---|---|---|
| `experiments/run_experiments.py` | `preprocess`, `select`, `choose`, `t2e`, `loso` (`--configs A B C D`, `--seeds 0 1 ...`, `--smoke`) | `results/runs/`, `checkpoints/`, `results/selection.json` |
| `experiments/run_mentor.py` | `sparse_cv`, `sparse_choose`, `sparse_p0`, `sparse_t2e`, `sparse_loso`, `eeg_cv`, `eeg_choose`, `eeg_t2e`, `eeg_loso`, `final` | `results/mentor/summary.md`, `checkpoints/mentor/` |
| `experiments/run_ea.py` | `within_cv`, `within_choose`, `within_t2e`, `loso`, `final` (`--seeds`, `--smoke`) | `results/ea/summary.md`, `checkpoints/ea/` |
| `experiments/run_calib.py` | `within_cv`, `export`, `artifacts`, `final` (`--smoke`) | `results/stageB/summary.md`, `results/stageB/artifacts.json` |
| `experiments/run_improve.py` | `cv`, `summary`, `t2e`, `t2e_summary` (`--variants BASE FTDB PREPD AUGSR AUGNS RECIPE CLEAN`, `--epochs N`, `--seeds`) | `results/improve/cv_summary.md`, `t2e_summary.md` |
| `experiments/run_ens.py` | `cv`, `export`, `final` (`--seeds`, `--subjects A01 ...`, `--smoke`) | `results/stageB_aug/summary.md` |
| `experiments/run_lemc.py` | *(no subcommand)* Runs `A1`–`A3` LEMC combination, sparse fusion & rejection on saved `stageB_aug` logits | `results/lemc/summary.md` |
| `experiments/run_cross.py` | `train`, `adapt`, `final` (`--seeds`, `--subjects`, `--smoke`) | `results/cross/summary.md`, `checkpoints/cross/` |

---

## Usage Instructions

### 1. Run Unit Tests

Verify Euclidean Alignment, batched OMP / wavelet features, and calibration / rejection math:

```bash
conda activate eeg-bci
python tests/test_alignment.py
python tests/test_mentor_pipeline.py
python tests/test_uncertainty.py
```

*(Note: `test_alignment.py` and `test_mentor_pipeline.py` expect BCI IV-2a files in `Dataset/` to run real-data checks; `test_uncertainty.py` runs purely on synthetic distributions.)*

### 2. Run a Smoke Test or Individual Experiment

```bash
# Quick end-to-end smoke check (2 subjects, few epochs)
python experiments/run_ea.py within_cv --smoke

# Recompute calibration, rejection tables, and LEMC fusion from saved logits (no GPU training)
python experiments/run_calib.py final
python experiments/run_lemc.py
```

### 3. Run Unattended Multi-Lane Training (Windows)

```bash
# Launch foreground orchestrator (plans: mentor | ea | calib)
python experiments/overnight.py --plan ea

# Or launch detached background process (keeps PC awake, writes status to results/overnight_status*.txt)
python experiments/launch_overnight.py --plan calib
python experiments/overnight_improve.py
python experiments/overnight_ens.py
python experiments/overnight_cross.py
```

### 4. Inspect Executed Notebooks

Open `notebooks/` in sequential order (`01_data_exploration.ipynb` through `09_improved_eegnet.ipynb`) using the `Python (eeg-bci)` kernel to inspect step-by-step diagnostics, statistical tests, and figure generation.

---

## Results & Visual Gallery

### 1. Euclidean Alignment Centers Every Subject's Spatial Covariance
Each subject's session-mean `22 × 22` spatial covariance becomes the identity matrix after unsupervised alignment ($R^{-1/2} X_i$), giving cross-subject models a common reference point:

![Covariance Heatmaps Before and After EA](results/figures/06_covariance_before_after.png)

### 2. Cross-Subject Accuracy Gains (`LOSO`)
Unsupervised EA improves all `9/9` subjects (`44.44% → 52.85%`, `+8.41 pp`, `p = 0.004`) and remains effective when calibrated from just the first `24` or `48` unlabelled trials (`~2–4` minutes of EEG):

![Cross-Subject Per-Subject Accuracy](results/figures/06_loso_per_subject.png)

### 3. Within-Subject Progression (`68.20% → 80.09%` Without Test-Label Leakage)
Combining EA (`76.16%`), `AUGSR` (`79.13%`), a 15-model ensemble (`79.48%`), honest `T`-CV LEMC weighting (`80.13%`), and sparse OMP fusion (`80.09%`) outperforms the published honest 15-model benchmark (`75.35%`) and matches test-label-tuned `LEMC-FTDB` (`80.40%`):

![Within-Subject Accuracy Progression](results/figures/09_accuracy_steps.png)

### 4. Uncertainty-Aware Rejection & False Command Reduction
EA makes predictive entropy meaningfully rank errors even for unseen users (`cross-subject AUROC 0.555 → 0.654`, `AURC 0.502 → 0.332`), substantially cutting false wheelchair commands across `LEFT`, `RIGHT`, `FORWARD`, and `STOP`:

| Risk–Coverage Curves (No EA vs EA) | False Commands per 100 Trials (`cov80`) |
|---|---|
| ![Risk Coverage Curves](results/figures/08_risk_coverage.png) | ![False Commands per Class](results/figures/08_false_commands.png) |

On the final within-subject system (`80.09%` raw accuracy), setting the entropy threshold on `T`-CV for `80%` coverage yields **`86.72%` accepted accuracy** at **`82.48%` coverage** (`11.0` false commands per 100 trials), and **`85.07%` accepted accuracy** at **`86.81%` coverage** under the `85%` accuracy target:

![Final System Per-Subject Rejection](results/figures/09_rejection.png)

---

## References

- **EEGNet:** V. J. Lawhern et al., *"EEGNet: a compact convolutional neural network for EEG-based brain-computer interfaces"*, J. Neural Eng. 15 (2018) 056013.
- **Euclidean Alignment:** H. He & D. Wu, *"Transfer Learning for Brain–Computer Interfaces: A Euclidean Space Data Alignment Approach"*, IEEE Trans. Biomed. Eng. (2020); evaluated with deep learning in Junqueira et al. (2024).
- **Sparse Representation + Wavelet Energy + OMP:** S. R. Sreeja & D. Samanta, *"Classification of multiclass motor imagery EEG signal using sparsity approach"*, Neurocomputing 368 (2019) 133–145.
- **Uncertainty & LEMC-FTDB:** P. Sedi Nzakuna et al., *"Learned-Weight Ensemble Monte Carlo DropBlock for Uncertainty Estimation and EEG Classification"*, IEEE I2MTC (2025).
- **Segmentation & Recombination (`S&R`):** F. Lotte, *"Signal Processing Approaches to Minimize or Suppress Calibration Time in Oscillatory Activity-Based Brain–Computer Interfaces"*, Proc. IEEE (2015).
