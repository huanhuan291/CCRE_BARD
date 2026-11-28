# CCRE-BARD

Official code for **CCRE-BARD: a cross-branch complementary recalibration and boundary-aware decoupled training–inference framework for 3D abdominal multi-organ segmentation**.

Multi-organ segmentation of abdominal CT volumes remains difficult in three respects: learned features are often redundant, organ boundaries are blurred where contrast is low, and predictions may contain small disconnected fragments that voxel-wise metrics do not penalise. CCRE-BARD builds on EM-Net with two components:

- **CCRE (cross-branch complementary recalibration encoder)** recalibrates global channel responses in the Mamba branch and local detail in the frequency branch, modelling global semantics and fine structure together.
- **BARD (boundary-aware decoupled training–inference)** separates the two objectives. An auxiliary boundary head supervises training only and is discarded afterwards; a parameter-free anatomy-consistency step removes isolated components from the predicted mask at inference. This step is non-differentiable and sits outside optimisation, so training stays stable and the deployed network is unchanged.

## Installation

The code was developed with **Python 3.10**, **CUDA 11.8** and **PyTorch 2.1.1**. Run the commands below in order.

### 1. Create the environment

```bash
git clone <repository-url> CCRE-BARD
cd CCRE-BARD
conda create -n CCRE-BARD python=3.10.13
conda activate CCRE-BARD
```

### 2. Install PyTorch (CUDA 11.8)

```bash
pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu118
```

### 3. Install mamba_ssm and causal_conv1d

The model calls `Mamba(..., bimamba_type="v2")`. That argument exists **only in the Vision Mamba (Vim) fork of `mamba_ssm`**, not in the official PyPI package — installing plain `mamba_ssm` will fail with `TypeError: Mamba.__init__() got an unexpected keyword argument 'bimamba_type'`. Follow the steps below exactly.

### Step 3.1 — Install causal_conv1d 1.1.1 and mamba_ssm 1.1.1

```bash
pip install causal-conv1d==1.1.1
pip install mamba-ssm==1.1.1
```

If no matching wheel is available, build from source (requires `nvcc` matching CUDA 11.8):

```bash
git clone https://github.com/Dao-AILab/causal-conv1d.git
cd causal-conv1d && git checkout v1.1.1
CAUSAL_CONV1D_FORCE_BUILD=TRUE pip install .
cd ..
git clone https://github.com/state-spaces/mamba.git
cd mamba && git checkout v1.1.1
MAMBA_FORCE_BUILD=TRUE pip install .
cd ..
```

### Step 3.2 — Replace mamba_ssm with the Vim fork (required)

Vim modifies the selective-scan kernels for bidirectional scanning and adds `bimamba_type`. Overwrite the installed `mamba_ssm` with the copy shipped in the Vim repository:

```bash
git clone https://github.com/hustvl/Vim.git
# Locate your environment's site-packages directory:
SP=$(python -c "import site; print(site.getsitepackages()[0])")
# Replace the official package with Vim's modified mamba_ssm:
rm -rf "$SP/mamba_ssm"
cp -r Vim/mamba-1p1p1/mamba_ssm "$SP/mamba_ssm"
```

Verify that the fork is active (must accept `bimamba_type`):

```bash
python -c "from mamba_ssm import Mamba; Mamba(d_model=16, bimamba_type='v2'); print('Vim mamba_ssm OK')"
```

If this prints `Vim mamba_ssm OK`, the environment is correct.

### 4. Install Python dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` includes numpy (pinned below 2.0 for PyTorch 2.1.1), scipy, MONAI, tensorboardX, dynamic-network-architectures, calflops, PyYAML, tqdm, pandas, matplotlib, nibabel, SimpleITK and batchgenerators.

## Data preparation

Put each dataset under the `data_dir` set in `configs/datasets/*.yaml` (default paths point to a Linux server such as `/hy-tmp/CCRE-BARD/data/Synapse`). Each dataset directory must contain a MONAI-style `dataset.json` listing the training/validation cases, e.g.:

```json
{
  "training": [
    {"image": "img0001.nii.gz", "label": "label0001.nii.gz"}
  ],
  "validation": [
    {"image": "img0002.nii.gz", "label": "label0002.nii.gz"}
  ]
}
```

Boundary maps for the auxiliary head are generated on the fly from the labels by `CreateBoundaryFromLabel` in `utils/data_utils.py` — no separate boundary files are needed.

Edit `data_dir` in `configs/datasets/synapse.yaml` (and the other dataset configs you use) to match your local paths. `json_list` defaults to `dataset.json`.

## Repository structure

```text
.
├── assets/                     # Figures
├── configs/
│   ├── datasets/               # Dataset configs (Synapse, BTCV, FLARE, MSD)
│   ├── models/                 # CCRE-BARD configs: baseline + variants a / b / c
│   │   └── comparison/         # Comparison-model configs (reference only)
│   └── trainers/               # Optimiser / training hyperparameters
├── loss_function/              # Deep-supervision and boundary losses
├── models/
│   └── CCRE_BARD_model.py      # CCRE-BARD model (module: models.CCRE_BARD_model)
├── networks/                   # Comparison models used in the paper (reference only)
├── optimizers/                 # LR schedulers
├── runs/                       # Logs and checkpoints are written here
├── scripts/                    # Train / test / FLOPs scripts
├── utils/                      # Data loaders, transforms and distributed helpers
├── cal_metrics.py              # Dice / HD / HD95 metrics
├── calc_params_flops.py        # Parameter and FLOPs counting
├── main.py                     # Training entry point
├── test.py                     # Testing entry point
├── trainer.py                  # Training loop and checkpointing
├── preprocess_nifti_headers.py # Optional NIfTI header fix tool
└── requirements.txt
```

The training / testing entry points (`main.py` / `test.py`) support only the CCRE-BARD model. `models/CCRE_BARD_model.py` defines `CCREBARD` (plus the `CCREBARD_Bot` / `CCREBARD_Conv_Enc` encoder variants and `CCREBARDUpBlock`). The `networks/` directory and `configs/models/comparison/` keep the comparison models used in the paper for reference only — they are not wired into the entry points. MONAI building blocks such as `UnetBasicBlock` / `UnetrBasicBlock` used inside the model are generic convolution modules from MONAI, not separate comparison models.

## Running

All commands are launched from the repository root. Before running, set the paths in the scripts: `MODEL_DIR` (training output) and `--pretrained_dir` (testing checkpoints), plus `CUDA_VISIBLE_DEVICES` for your GPU.

### Train

```bash
sh scripts/train_synapse.sh          # Synapse
sh scripts/train_btcv.sh             # BTCV
sh scripts/train_flare.sh            # FLARE
sh scripts/train_msd.sh              # MSD spleen
```

Checkpoints (`model_historical_best.pt`, `model_current_best.pt`, `model_final.pt`) and TensorBoard logs are saved under `runs/` (the exact directory is set by `MODEL_DIR` in each script).

### Test

```bash
sh scripts/test_synapse.sh
sh scripts/test_btcv.sh
sh scripts/test_flare.sh
```

Testing loads `model_historical_best.pt` from `--pretrained_dir`; adjust `--pretrained_model_name` if your checkpoint has a different filename. The `--model_config` used for testing must match the one used for training (e.g. `train_flare.sh` trains `ccre_bard_a`, so test with `--model_config ccre_bard_a`; edit `scripts/test_flare.sh` accordingly). Results (per-organ Dice / HD95 CSV and visualisations) are written under `evaluation/`.

### Count parameters and FLOPs

```bash
sh scripts/calc_params_flops.sh
```

## Acknowledgment

We sincerely acknowledge the following projects that provided valuable insights and resources:

- https://github.com/ge-xing/SegMamba
- https://github.com/Dao-AILab/causal-conv1d
- https://github.com/state-spaces/mamba
- https://github.com/Project-MONAI/MONAI
- https://github.com/Amshaker/unetr_plus_plus/
- https://github.com/MrYxJ/calculate-flops.pytorch

## License

This project is licensed under the MIT License.

## Contact Us

For questions or suggestions, contact zhangxiaohuan@hzu.edu.cn or open an issue on GitHub.

If you find this project useful, please give it a star!
