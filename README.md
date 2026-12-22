# EquiDerm: Equalizing Malignancy Detection Across Skin Tones in Foundation Models with a Few Labeled Dark-Skin Images

Official code for **EquiDerm** (IEEE EMBC 2027, under review).

Frozen foundation-model features are increasingly used for skin cancer detection, but at a common decision threshold they detect fewer cancers on dark skin. Erasing skin tone from the features closes the gap, yet with a fixed strength it mainly does so by lowering sensitivity on light skin. EquiDerm selects the erasure strength with a small set of labeled images of skin types V-VI, and needs no skin type at deployment.

## Method

1. **Frozen encoder + linear probe.** CLIP ViT-L/14, MONET or DINOv2 ViT-L/14; standardization, PCA to 256 dimensions, class-balanced logistic regression on three classes (benign, malignant, non-neoplastic).
2. **Tone erasure by iterative nullspace projection (INLP).** A linear skin-tone classifier is trained on the features and its row space is projected out, `k` times.
3. **Calibrated strength.** `k` is chosen from {0, 1, 2, 5, 10, 20} on a held-out split plus `n` labeled images of types V-VI: among the candidates that keep balanced accuracy within one point of `k = 0`, take the one with the smallest spread of malignancy sensitivity across skin-tone groups at a common threshold.

## Findings

Fitzpatrick17k, 16,040 images, sensitivity at 90% overall specificity, 5-fold cross-validation repeated 3 times.

| CLIP | Gap, all training images | Gap, no V-VI in training |
|---|---|---|
| ERM | -6.5 | -9.5 |
| INLP, fixed k = 20 | +1.8 | +0.2 |
| Group-specific thresholds (need skin type) | -1.8 | -3.4 |
| **EquiDerm, n = 100** | **-1.6 ± 0.3** | **-3.4 ± 1.0** |

Gap: sensitivity on types V-VI minus types I-II, in points.

- **Fixed-strength erasure levels down**: it lowers sensitivity on light skin by up to 6.3 points and costs up to 2.8 points of balanced accuracy.
- **The strength cannot be chosen from the training data alone**, because the disparity is not visible there: selection without V-VI images returns `k = 0` in 12 of 15 folds.
- **EquiDerm with 100 labeled V-VI images** matches group-specific thresholds at a cost of at most 0.3 points of balanced accuracy; 50 to 100 images are enough.
- **MONET shows no gap** and needs no correction; DINOv2 responds less consistently.
- Reweighting and GroupDRO do not reduce the gap.

## Repository structure

```
EquiDerm/
├── E01_mitigation.ipynb              # 1. baselines: ERM, reweighting, GroupDRO under varying shares of dark skin
├── E02_inlp_fairness.ipynb           # 2. fixed-strength INLP: sensitivity gap and leveling down
├── E03_auto_strength.ipynb           # 3. choosing the strength without target-group data
├── E04_calibration_budget.ipynb      # 4. EquiDerm: strength calibrated with n labeled V-VI images
├── results/                          # generated: *_summary.txt, CSV, LaTeX tables (large .npz/.npy files are not tracked)
└── figures/                          # generated figures (PDF + PNG)
```

Run the notebooks in order: E03 reuses the per-fold predictions saved by E02. Each notebook writes `results/<name>_summary.txt`.

## Requirements

```bash
conda create -n skin311 python=3.11 -y && conda activate skin311
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

Tested on a single NVIDIA GTX 1080 Ti (11 GB). Probes and INLP are fitted on the GPU.

## Data and expected layout

No images or annotations are redistributed here. Request [Fitzpatrick17k](https://github.com/mattgroh/fitzpatrick17k) from its authors.

```
skin/
├── FairDerm/data/               # meta.csv, summary.json, features/img_{clip_l14,monet,dinov2_l}.npy
└── EquiDerm/                    # this repository
```

The notebooks read the cleaned metadata, folds and frozen features from `../FairDerm/data`, which is produced by the data-preparation and feature-extraction notebooks of the [FairDerm](https://github.com/CH-YellowOrange/FairDerm) repository.

## Citation

```bibtex
@inproceedings{huang2027equiderm,
  title     = {EquiDerm: Equalizing Malignancy Detection Across Skin Tones in Foundation Models with a Few Labeled Dark-Skin Images},
  author    = {Huang, Cheng and Li, Yanmei and Hao, Zongbo and Chen, Anlong and Wang, Xiangxiang and Fan, Manping and Yu, Yongbin and Lin, Mao},
  booktitle = {Under review},
  year      = {2027}
}
```

## License

Code is released for research use. The datasets and pretrained encoders keep their own licenses.
