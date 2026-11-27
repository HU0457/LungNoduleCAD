# LungNoduleCAD: Two-Stage Decoupled Chest CT Pulmonary Nodule Detection & Malignancy Stratification

<p align="center">
  <a href="./README.md">简体中文</a> | <strong>English</strong>
</p>

<p align="center">
  <a href="#-beginner-friendly-quickstart"><img src="https://img.shields.io/badge/Track-Beginner_Quickstart-146C2E?style=flat-square" alt="Beginner Track"></a>
  <a href="#-technical--research-documentation"><img src="https://img.shields.io/badge/Track-Technical_%26_Research-0B57D0?style=flat-square" alt="Technical Track"></a>
  <a href="#2-public-datasets--directory-layout"><img src="https://img.shields.io/badge/Datasets-Kaggle_%2B_LIDC--IDRI-6E56CF?style=flat-square" alt="Datasets"></a>
  <img src="https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square" alt="PyTorch">
  <img src="https://img.shields.io/badge/Web_Inference-Pure_Local_JS-00639B?style=flat-square" alt="Web Inference">
  <img src="https://img.shields.io/badge/License-MIT-444746?style=flat-square" alt="MIT License">
</p>

> **Reading Guide**
> - **Beginners & Quick Demo**: Want a clear conceptual overview and a **1-minute zero-code local demo**? Start with the [Beginner-Friendly Quickstart](#-beginner-friendly-quickstart).
> - **Researchers & Engineers**: Interested in the **two-stage decoupled architecture, public dataset links, pHash anti-leakage auditing, 3D ablation benchmarks, temperature scaling calibration, and cross-platform verification**? Jump to [Technical & Research Documentation](#-technical--research-documentation).
> - **中文主文档**：请查看 **[README.md](./README.md)**。

![LungNoduleCAD System Architecture](outputs/figures/fig1_system_architecture.png)

---

## 🌱 Beginner-Friendly Quickstart

### 1. What Problem Does This System Solve?

Manual slice-by-slice reading of chest CT scans is time-consuming and susceptible to observer fatigue and subjectivity. To make automated screening transparent and modular, LungNoduleCAD decomposes the clinical workflow into two intuitive stages—**"locate the lesion first, then stratify malignancy risk"**:

1. **Stage 1 — Nodule Detection & Segmentation (CADe)**: Examines a 2D chest CT slice, predicts whether a pulmonary nodule is present, delineates its segmentation mask, and overlays a Class Activation Map (CAM) showing the exact anatomical region driving the decision.
2. **Stage 2 — Malignancy Risk Stratification (CADx)**: Evaluates a 3D nodule volume jointly with quantitative morphological descriptors, outputs a calibrated malignancy probability, and maps it to [ACR Lung-RADS](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/Lung-RADS) follow-up recommendations.

All **pre-trained model checkpoints** and a **single-file browser inference app** are bundled in this repository so you can test the system immediately without training from scratch.

### 2. Zero-Code Demo: 1-Minute Local In-Browser Inference

No Python environment and no GPU required:

1. Clone or download this repository.
2. Open `web/lungnodulecad_ct_v2.0.html` (or root `index.html`) directly in Chrome, Edge, or Safari.
3. The page embeds folded 2D CNN weights alongside 3 sample chest CT slices:
   - **Inspect Demo Cases**: Click the top case buttons to view real-time nodule probability, CAM heatmaps, peak localization boxes, and Lung-RADS categories;
   - **Upload Your Own CT Slice**: Click **"Upload Local CT Image"** to run inference on any local PNG/JPG chest CT slice (~50–120 ms locally in your browser; images never leave your device);
   - **Interactive Controls & Export**: Toggle Chinese/English UI, light/dark mode, interactive threshold tuning on the clinical dashboard, and one-click `.TXT`, `.MD`, or visual `.PNG` report export.

> Tip: A root `index.html` redirect is included. After pushing to GitHub, enable GitHub Pages (`Settings -> Pages`, root of `main` branch) to launch the in-browser inference app directly from your repository Pages URL.

### 3. Local Environment Check & Python CLI Inference

To verify your local environment and run the full PyTorch `.pt` checkpoints for **2D classification + ResUNet2D segmentation + Grad-CAM**:

**Step 1: Install dependencies & run the one-command self-check** (Python 3.9–3.12 recommended; no dataset download required)
```bash
pip install -r requirements.txt
python3 scripts/check_env.py
```
`check_env.py` validates required packages, CPU/CUDA availability, all 4 bundled checkpoints, and executes a lightweight forward-pass smoke test.

**Step 2: Run single-slice inference**
```bash
python3 scripts/infer_ct_slice.py --image path/to/your_ct_slice.png --out outputs/my_infer_vis.png
```
Or via the unified CLI entrypoint:
```bash
python3 main.py --mode infer --image path/to/your_ct_slice.png --out outputs/my_infer_vis.png
```

The command prints structured JSON output (nodule probability, segmented pixel area, equivalent diameter, and Lung-RADS category) and saves an annotated visualization to `outputs/my_infer_vis.png`.

### 4. Key Concepts at a Glance

| Term | Plain-English Explanation |
| :--- | :--- |
| **CADe / CADx** | CADe (Computer-Aided Detection) focuses on finding and localizing lesions; CADx (Computer-Aided Diagnosis) focuses on assessing benign vs. malignant risk. |
| **pHash Anti-Leakage** | Adjacent CT slices from the same patient look nearly identical. Naive random splits leak near-duplicates across train and test sets, artificially inflating accuracy. Grouping similar slices via perceptual hashing (pHash) before splitting ensures honest evaluation. |
| **ROC-AUC / Dice** | ROC-AUC evaluates overall classification discrimination (closer to 1.0 is better); Dice measures spatial overlap between predicted and ground-truth segmentation masks (0 to 1). |
| **Grad-CAM Heatmap** | Opens the neural network "black box" by highlighting pixels that most strongly influence the prediction, verifying that the model attends to the nodule rather than background artifacts. |
| **Temperature Scaling** | A post-hoc scalar $T$ applied to logits before sigmoid to calibrate overconfident neural predictions without changing ranking performance. |
| **ACR Lung-RADS** | Standardized chest CT reporting and management categories published by the [American College of Radiology (ACR)](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/Lung-RADS). |

---

## 🔬 Technical & Research Documentation

### 1. Architecture Design & Methodology

Public chest CT benchmarks rarely provide both high-resolution 2D segmentation masks and pathology-verified 3D malignancy labels within a single cohort. Moreover, 2D slice datasets lacking explicit Patient IDs are prone to severe patient-level leakage under random splitting.

Guided by **"low coupling, high cohesion, and strict reproducibility,"** LungNoduleCAD implements a **two-stage decoupled architecture with dual-dataset synergy**:

1. **Stage 1 (CADe — 2D Detection, Segmentation & Anti-Leakage Audit)**: Built on Kaggle [`ucimachinelearning/lung-nodule-dataset`](https://www.kaggle.com/datasets/ucimachinelearning/lung-nodule-dataset) (30,572 256×256 PNGs: 20,432 classification slices + 5,070 paired segmentation images/masks). To eliminate patient-level leakage, we compute **64-bit DCT perceptual hashes (pHash)** and cluster slices via Union-Find at Hamming distance $\le 8$. Across a 2,000-slice audit, **713 exact duplicate pairs** and **8,791 near-duplicate pairs** were identified, enabling strict cluster-level stratified splitting. Classification uses `CompactSliceCNN` and segmentation uses `ResUNet2D` trained with combined Dice + BCE loss.
2. **Stage 2 (CADx — 3D Malignancy Stratification & Probability Calibration)**: Built on [MedMNIST v2 `NoduleMNIST3D`](https://medmnist.com/) derived from [TCIA LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/) ($N=1,633$, official patient-level disjoint split: train 1,158 / val 165 / test 310). We systematically benchmark a 2D central-slice baseline (Model A), a 3D ResNet (Model B), and a 3D ResNet + 6D morphology MLP fusion model (Model C), followed by validation-fitted **Temperature Scaling ($T = 0.7527$)** assessed via ROC-AUC, Expected Calibration Error (ECE), Brier Score, and Decision Curve Analysis (DCA).
3. **Zero-Backend Edge Deployment (WebApp)**: `BatchNorm2d` statistics in `CompactSliceCNN` are mathematically folded into `Conv2d` kernels and serialized as IEEE-754 FP16 Base64 inside `web/lungnodulecad_ct_v2.0.html`. Pure `Float32Array` browser inference reproduces PyTorch logits within a maximum absolute error of `0.0037`, delivering privacy-preserving local inference with zero server overhead.

### 2. Public Datasets & Directory Layout

Raw datasets are excluded from Git via `.gitignore` due to size and licensing policies. To reproduce auditing and training from scratch, obtain the public datasets from their official portals below:

| Dataset | Stage | Scale & Annotations | Official Links | Target Local Path |
| :--- | :--- | :--- | :--- | :--- |
| **Kaggle Lung Nodule Dataset** | Stage 1 (CADe) | 30,572 256×256 PNGs (20,432 cls + 5,070 seg pairs) | [Kaggle Dataset Page](https://www.kaggle.com/datasets/ucimachinelearning/lung-nodule-dataset) | `data/kaggle_lung_nodule/` |
| **MedMNIST v2 (`NoduleMNIST3D`)** | Stage 2 (CADx) | 1,633 28×28×28 3D nodule volumes (1,158 / 165 / 310) | [MedMNIST Site](https://medmnist.com/) · [Zenodo Download](https://zenodo.org/records/10519652) · [GitHub](https://github.com/MedMNIST/MedMNIST) | `data/lidc_idri/nodulemnist3d.npz` |
| **TCIA LIDC-IDRI (Source Cohort)** | Stage 2 Source / Ext. | 1,018 thoracic CT DICOM scans with 4-radiologist XML | [TCIA LIDC-IDRI Collection](https://www.cancerimagingarchive.net/collection/lidc-idri/) | Optional (for custom DICOM resampling) |
| **LUNA16 Challenge (Benchmark)** | Literature Reference | 888 curated LIDC-IDRI thin-slice CTs & FROC benchmark | [LUNA16 Official Site](https://luna16.grand-challenge.org/) · [Download Page](https://luna16.grand-challenge.org/Download/) | Reference benchmark only |

> **Quick Download for `NoduleMNIST3D`**: In addition to downloading `nodulemnist3d.npz` directly from [Zenodo](https://zenodo.org/records/10519652), you can fetch it automatically via the official Python package:
> ```bash
> pip install medmnist
> python3 -c "from medmnist import NoduleMNIST3D; NoduleMNIST3D(split='train', download=True, root='./data/lidc_idri')"
> ```

Expected local `data/` directory structure:
```text
data/
├── kaggle_lung_nodule/
│   ├── Lung_CT_Class_Dataset/    # Stage 1 2D classification slices (Healthy / Lung_Nodule)
│   └── Lung_Nodule_Dataset/      # Stage 1 2D segmentation images and masks
└── lidc_idri/
    └── nodulemnist3d.npz         # Stage 2 3D nodule volumes and malignancy labels
```

### 3. Pre-Trained Checkpoints (`outputs/checkpoints/`)

| Checkpoint File | Architecture | Exact Params / Tensors | File Size | Key Test Metrics |
| :--- | :--- | :--- | :--- | :--- |
| `stage1_cls2d_kaggle.pt` | CompactSliceCNN (`1→16→32→64→128`) | 98,005 / 26 tensors | 391.8 KB | Anti-Leakage Acc 93.88%, AUC 0.9987 |
| `stage1_cls2d_web_weights.json` | BN-Folded Conv2d×4 (FP16 Base64) | 97,281 folded params / 4 layers | 295.3 KB | Max abs diff vs. PyTorch: 0.0037 |
| `stage1_resunet2d_kaggle.pt` | ResUNet2D (`base_ch=16`, Dice+BCE) | 506,806 / 134 tensors | 2,024.5 KB | Median Dice 0.5493, Max 0.879 ($N=120$) |
| `stage2_cadx3d_lidc.pt` | 3D ResNet + 6D Morph MLP + $T=0.7527$ | 319,799 / 68 tensors | 1,271.5 KB | AUC 0.8618 (Pure 3D 0.8880), Spec +13.0% |

### 4. Experimental Results & Ablation Analysis

#### 4.1 Stage 1: Kaggle 2D Classification (Random Split vs. pHash Cluster Split)

| Split Protocol | Accuracy | Balanced Acc | Sensitivity | Specificity | F1-Score | FNR | ROC-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Random Slice Split (Leaky) | 96.00% | 96.15% | 93.71% | 98.58% | 96.13% | 6.29% | 0.9956 |
| **pHash Cluster Split (Leakage-Free)** | **93.88%** | **94.92%** | **89.83%** | **100.00%** | **94.64%** | **10.17%** | **0.9987** |

> **Key Takeaway**: Enforcing cluster-level anti-leakage shifts the False Negative Rate (FNR) from 6.29% to 10.17%, confirming that naive random splits systematically underestimate missed-nodule risk in 2D CT datasets.

#### 4.2 Stage 2: TCIA LIDC-IDRI Independent Test Set ($N=310$, Threshold = 0.30)

| Model Configuration | ROC-AUC | Balanced Acc | Sensitivity | Specificity | Brier Score |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Model A: 2D Central Slice | 0.8877 | 76.38% | 92.19% | 60.57% | 0.1406 |
| Model B: 3D ResNet (Image-Only) | **0.8880** | **78.65%** | 90.62% | **66.67%** | **0.1309** |
| Model C: 3D Fusion (Uncalibrated) | 0.8618 | 68.56% | **96.88%** | 40.24% | 0.1754 |
| Model C: 3D Fusion (Temp. Scaled $T=0.7527$) | 0.8618 | 72.72% | 92.19% | 53.25% (+13.0%) | 0.1707 |

> **Key Takeaway**: Volumetric 3D context improves specificity (+6.1%) and Brier Score over the 2D central-slice baseline, while post-hoc temperature scaling ($T = 0.7527$) raises 3D fusion specificity by +13.0% while retaining high clinical sensitivity (92.19%).

<details>
<summary>Expand Visual Previews & Included 300 DPI Experimental Figures (<code>outputs/figures/</code>)</summary>

| Dual-Stage Grad-CAM Interpretability | Stage 2 ROC & Decision Curve Analysis (DCA) |
| :---: | :---: |
| ![Dual-Stage Grad-CAM](outputs/figures/fig3_dual_stage_gradcam.png) | ![ROC and DCA](outputs/figures/fig5_roc_dca.png) |

| 64-bit pHash Anti-Leakage Audit | ResUNet2D Pulmonary Nodule Segmentation |
| :---: | :---: |
| ![pHash Anti-Leakage Audit](outputs/figures/fig6_phash_anti_leakage.png) | ![ResUNet2D Segmentation](outputs/figures/fig7_stage1_segmentation_vis.png) |

Additional high-resolution figures bundled in `outputs/figures/`:
- `fig1_system_architecture.png`: Two-stage decoupled & dual-dataset synergy architecture
- `fig2_stage1_classification_benchmark.png`: Stage 1 random vs. anti-leakage vs. literature benchmarks
- `fig4_calibration_brier.png`: Reliability diagrams and Brier Score before/after temperature scaling

</details>

### 5. Repository Layout

```text
LungNoduleCAD/
├── README.md                                # Primary Chinese README (Beginner + Technical)
├── README_EN.md                             # English README (Beginner + Technical)
├── index.html                               # Root redirect for GitHub Pages deployment
├── LICENSE                                  # MIT License
├── .gitignore                               # Ignores raw datasets, caches, and IDE artifacts
├── requirements.txt                         # Python dependencies
├── main.py                                  # Unified CLI entrypoint
├── config/
│   └── default_config.yaml                  # Global hyperparameters, HU windows, seeds & thresholds
├── web/
│   └── lungnodulecad_ct_v2.0.html           # Self-contained bilingual local inference WebApp (FP16)
├── src/
│   ├── utils/                               # Deterministic seed locking & structured logging
│   ├── data/                                # Kaggle pHash anti-leakage audit & CT preprocessing
│   ├── models/                              # Stage 1 ResUNet2D/CNN & Stage 2 3D Fusion + Lung-RADS
│   ├── eval/                                # ROC / Calibration / Brier / DCA & plotting
│   └── explain/                             # 2D / 3D Grad-CAM modules
├── scripts/
│   ├── check_env.py                         # One-command environment, checkpoint & smoke test
│   ├── train_stage1_kaggle.py               # Stage 1 audit, classification & segmentation training
│   ├── train_stage2_lidc.py                 # Stage 2 LIDC-IDRI ablation & temperature scaling
│   ├── infer_ct_slice.py                    # Local single-slice PyTorch CLI inference
│   └── verify_metrics.m                     # Standalone MATLAB cross-verification (AUC/Brier/DCA)
└── outputs/
    ├── checkpoints/                         # Trained .pt and .json model weights
    ├── figures/                             # 300 DPI experimental figures
    ├── stage1_kaggle_metrics.json           # Stage 1 benchmark summary
    ├── stage2_lidc_metrics.json             # Stage 2 ablation & calibration summary
    └── stage2_test_predictions.csv          # Per-case test probabilities for MATLAB verification
```

### 6. Reproduction & Cross-Platform Verification

1. **Install dependencies & run self-check** (tested on Python 3.11 + PyTorch 2.1+; install CUDA-enabled PyTorch if using an NVIDIA GPU):
   ```bash
   pip install -r requirements.txt
   python3 scripts/check_env.py
   ```
2. **Prepare public datasets**: Download Kaggle 2D and MedMNIST v2 `NoduleMNIST3D` via the links in Section 2 and place them under `data/`.
3. **Run anti-leakage audit and two-stage training** (global seed fixed to `42` in `config/default_config.yaml`):
   ```bash
   python3 main.py --mode audit --config config/default_config.yaml
   python3 scripts/train_stage1_kaggle.py
   python3 scripts/train_stage2_lidc.py
   ```
4. **Independent MATLAB Cross-Verification (optional, MATLAB R2021b+, no extra toolboxes)**:
   ```matlab
   cd scripts
   verify_metrics('../outputs/stage2_test_predictions.csv')
   ```

### 7. Key Configuration (`config/default_config.yaml`)

| Key | Default | Description |
| :--- | :--- | :--- |
| `project.seed` | `42` | Global deterministic seed (Python / NumPy / PyTorch) |
| `data.kaggle_root` | `./data/kaggle_lung_nodule` | Local Kaggle dataset directory |
| `data.phash_hamming_threshold` | `8` | 64-bit pHash Hamming threshold for approximate patient clustering |
| `preprocess.lung_window_min_hu / max_hu` | `-1000 / 400` | Chest CT lung window HU clipping range |
| `stage1_cade.dice_weight / bce_weight` | `0.6 / 0.4` | Combined Dice + BCE segmentation loss weights |
| `evaluation.risk_threshold` | `0.35` | High-sensitivity clinical decision threshold (tunable via DCA) |

### 8. Limitations & Future Directions

While the framework establishes an end-to-end closed loop from anti-leakage auditing to in-browser inference, several limitations remain for future work:
1. **In-Browser 3D Volumetric Support**: Extending edge inference beyond 2D slices via WebAssembly / ONNX Runtime Web to support full 3D DICOM series locally;
2. **Full-Scale High-Resolution Training**: Scaling `scripts/train_stage1_kaggle.py` to 256×256 resolution over all 20,432 slices (30–50 epochs on GPU) to improve small and ground-glass nodule (GGN) delineation;
3. **Multi-Center External Validation**: Validating calibration stability and domain generalization across multi-vendor CT scanners and prospective clinical cohorts.

### 9. Frequently Asked Questions (FAQ)

- **Missing CJK glyphs in Matplotlib figures on Linux**: `src/eval/clinical_metrics.py` automatically searches for `Noto Sans CJK`, `SimHei`, and `Microsoft YaHei`. Install `sudo apt-get install fonts-noto-cjk` on Linux if Chinese labels render as boxes.
- **How does in-browser inference run without a backend?**: During export, `BatchNorm2d` parameters are algebraically folded into `Conv2d` kernels and stored as FP16 Base64. Pure `Float32Array` JavaScript executes convolution, ReLU, Global Average Pooling, and CAM computation directly inside the browser.
- **Can I run the code without a dedicated GPU?**: Yes. `check_env.py`, single-slice CLI inference (`infer_ct_slice.py`), pHash anti-leakage auditing, and Stage 2 3D training all run cleanly on CPU; a GPU is only recommended for full-scale Stage 1 2D segmentation training.

### 10. References & Citation

1. National Lung Screening Trial Research Team. *Reduced lung-cancer mortality with low-dose computed tomographic screening*. New England Journal of Medicine, 2011, 365(5): 395-409.
2. Armato S G, McLennan G, Bidaut L, et al. *The Lung Image Database Consortium (LIDC) and Image Database Resource Initiative (IDRI): a completed reference database of lung nodules on CT scans*. Medical Physics, 2011, 38(2): 915-931. ([TCIA LIDC-IDRI](https://www.cancerimagingarchive.net/collection/lidc-idri/))
3. Setio A A A, Traverso A, de Bel T, et al. *Validation, comparison, and combination of algorithms for automatic detection of pulmonary nodules in CT images: the LUNA16 challenge*. Medical Image Analysis, 2017, 42: 1-13. ([LUNA16 Challenge](https://luna16.grand-challenge.org/))
4. Yang J, Shi R, Wei D, et al. *MedMNIST v2: a large-scale lightweight benchmark for 2D and 3D biomedical image classification*. Scientific Data, 2023, 10(1): 41. ([MedMNIST](https://medmnist.com/))
5. Selvaraju R R, Cogswell M, Das A, et al. *Grad-CAM: visual explanations from deep networks via gradient-based localization*. IEEE ICCV, 2017: 618-626.
6. Christensen J, Prosper A E, Wu C C, et al. *ACR Lung-RADS v2022: assessment categories and management recommendations*. Journal of the American College of Radiology, 2024, 21(3): 473-488. ([ACR Lung-RADS](https://www.acr.org/Clinical-Resources/Clinical-Tools-and-Reference/Reporting-and-Data-Systems/Lung-RADS))

If you find this repository helpful in your research or engineering workflow, you may cite it as:

```bibtex
@misc{lungnodulecad2026,
  title  = {LungNoduleCAD: Two-Stage Decoupled Chest CT Pulmonary Nodule Detection and Malignancy Stratification},
  author = {LungNoduleCAD Contributors},
  year   = {2026},
  note   = {Open-source two-stage CADe/CADx pipeline with pHash anti-leakage auditing and in-browser edge inference}
}
```

---

> **License & Disclaimer**: Released under the [MIT License](./LICENSE). All source code, pre-trained checkpoints, and the in-browser inference application in this repository are strictly for medical imaging research and educational demonstration. **Not intended for clinical diagnosis or patient care.**
