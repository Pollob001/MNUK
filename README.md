# MNUK — Mamba Nested U-KAN

**MNUK** (Mamba Nested U-KAN) is a medical image segmentation model that combines nested U-Net skip connections, selective-scan (SS2D / Mamba-style) blocks, tokenized KAN layers, and our **A2R2** attention module for boundary-sensitive refinement.

> In code and checkpoints you may also see the legacy class name **`UKANPPA2R2`**. It is the **same model** as `MNUK`. Prefer `--arch MNUK` for new experiments.

---

## Architecture

<p align="center">
  <img src="assets/A2.png" width="100%" alt="Overview of the Mamba Nested U-KAN architecture"/>
</p>

**Figure — Overview of the Mamba Nested U-KAN architecture.**  
U-Net++ nested skip connections enable multi-scale feature reuse; **A2R2** blocks integrate area attention with residual refinement; the decoder progressively upsamples for fine-grained reconstruction; the encoder extracts hierarchical features via **SS2D** and convolutional blocks; tokenized **KAN** captures spatial dependencies with Kolmogorov–Arnold-inspired mechanisms.

### Model zoo in this repo

| `--arch` | Role | Notes |
|----------|------|--------|
| **`MNUK`** | **Proposed (ours)** | Nested U-KAN + SS2D + EMA + **A2R2** |
| `UKANPPA2R2` | Legacy alias of `MNUK` | Same weights / class; kept for old configs |
| `UKANPP` | Intermediate / ablation | Like MNUK but uses **CBAM** instead of A2R2 |
| `UKAN` | Baseline | U-KAN |
| `KM_UNet` | Baseline | KM-UNet |

Only **`MNUK` / `UKANPPA2R2`** accept the `--no_ema` ablation flag. Other architectures ignore it.

---

## Feature maps & efficiency

<p align="center">
  <img src="assets/A1.png" width="100%" alt="A2R2 vs CBAM feature maps and Dice vs complexity"/>
</p>

**Figure — (a)** Feature map visualization on ISIC17 and GlaS comparing CBAM with our **A2R2** module. Unlike CBAM’s generic attention, A2R2 uses area-based attention, gated residuals, and depth-aware encoding for boundary-sensitive refinement. This yields sharper lesion edges, reduced background noise, and clearer high-level features, especially in low-contrast regions.  
**(b)** Accuracy vs. model complexity shows that our method achieves higher accuracy with competitive efficiency, outperforming CNN, Transformer, and SSM-based approaches in both precision and computational cost.

---

## Installation

```bash
git clone https://github.com/<your-username>/MNUK.git
cd MNUK

# Install a PyTorch build that matches your CUDA version first:
# https://pytorch.org/get-started/locally/

pip install -r requirements.txt
```

Optional (for full SS2D / Mamba CUDA kernels used in training environments):

```bash
pip install mamba-ssm
# and/or a selective_scan package matching your setup
```

---

## Data layout

Place each dataset under `data/` (or pass `--data_dir`):

```text
data/
├── BUSI/
│   ├── images/   # *.jpg
│   └── masks/    # *.png  (same basename as image)
├── ISIC17/
├── ISIC18/
├── CVC/
└── glas/
```

### Dataset links

| Dataset | Link |
|---------|------|
| BUSI | [Kaggle – Breast Ultrasound](https://www.kaggle.com/datasets/ahsan81/breast-ultrasound) |
| GlaS | [Kaggle – Gland Segmentation](https://www.kaggle.com/datasets/juanjuan/machine-learning-for-gland-segmentation) |
| CVC-ClinicDB | [Kaggle – CVC-ClinicDB](https://www.kaggle.com/datasets/balraj98/cvcclinicdb) |
| ISIC 2017 / 2018 | [ISIC Challenge](https://challenge.isic-archive.com/data) |

Folder names must match `--dataset` (e.g. `BUSI`, `ISIC17`, `glas`).

---

## Training

Train the proposed model (default `--arch MNUK`):

```bash
python train.py --dataset BUSI --data_dir ./data --output_dir ./outputs
```

Useful options:

```bash
# Explicit proposed model
python train.py --arch MNUK --dataset ISIC17 --epochs 400 -b 8

# Ablation: disable EMA inside MNUK
python train.py --arch MNUK --no_ema true

# Baselines
python train.py --arch UKAN --dataset BUSI
python train.py --arch KM_UNet --dataset BUSI
python train.py --arch UKANPP --dataset BUSI   # CBAM variant (not A2R2)
```

Checkpoints, `config.yml`, TensorBoard logs, and a copy of `archs.py` / `train.py` are written to:

```text
outputs/<dataset>_MNUK_woDS/
├── config.yml
├── model.pth          # best IoU
├── log.csv
└── ...
```

Legacy experiment folders named `*_UKANPPA2R2_*` remain valid: the architecture is identical to `MNUK`.

---

## Validation

```bash
python val.py --name BUSI_MNUK_woDS --output_dir ./outputs
```

For an older run folder:

```bash
python val.py --name BUSI_UKANPPA2R2_woDS --output_dir ./outputs
```

This prints IoU / Dice / HD95, GFLOPs & params (on CUDA), and saves binary masks under `out_val/`.

GPU is recommended. For a light CPU debug pass: `--device cpu`.

---

## Cluster (optional)

Example PBS wrappers are provided as templates:

- `jobtrain.pbs` — training
- `jobval.pbs` — validation  

Edit mounts, Docker image, and paths for your site before submitting.

---

## Pretrained weights

Large pretrained weights and full validation dumps are **not** shipped in this repository.  
If you need them, contact: **pollobiam@gmail.com**

---

## Project structure

```text
MNUK/
├── archs.py          # UKAN, UKANPP, KM_UNet, MNUK (= UKANPPA2R2)
├── blocks.py         # A2R2 + AreaAttention
├── kan.py            # KAN layers
├── train.py          # training entry
├── val.py            # validation / complexity
├── dataset.py
├── losses.py
├── metrics.py
├── utils.py
├── assets/           # paper figures (A1, A2)
├── data/             # put datasets here (gitignored)
└── outputs/          # training runs (gitignored)
```

---

## Acknowledgments
We acknowledge the support of GPU cluster built by MCC Lab of Information Science and Technology Institution, USTC.
This project builds on ideas and code from:

- [KM_UNet](https://github.com/2760613195/KM_UNet)
- [U-KAN](https://github.com/CUHK-AIM-Group/U-KAN)
- [Convolutional-KANs](https://github.com/AntonioTepsich/Convolutional-KANs)
- [U-Mamba](https://u-mamba.github.io/)

---

## License

MIT — see [LICENSE](LICENSE).
