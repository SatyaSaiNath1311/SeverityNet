# 🩺 SeverityNet (SeverityProto)

**A Severity-Aware Multi-Architecture Deep Learning Framework with Grad-CAM Explainability for Skin Lesion Grading**

SeverityNet benchmarks four CNN/transformer-style backbones on the DermaMNIST skin-lesion dataset, maps each of the 7 diagnostic classes to a clinical severity tier (Low / Medium / High), and wraps the best model in a full explainability + robustness evaluation suite, plus an interactive Gradio diagnostic demo with Grad-CAM visual explanations.

---

## 🏆 Headline Results

| Model | Params (M) | Accuracy | Balanced Acc. | Macro F1 | Cohen's κ | ROC-AUC |
|---|---|---|---|---|---|---|
| EfficientNet-B2 | 7.71 | 68.53% | 76.00% | 61.15% | 0.5083 | 0.9456 |
| DenseNet121 | 7.61 | 71.02% | 78.49% | 62.14% | 0.5451 | 0.9530 |
| ResNet50 | 24.69 | 75.51% | 79.42% | 70.78% | 0.6022 | 0.9635 |
| **ConvNeXt-Tiny — best** | **27.83** | **78.55%** | **85.96%** | **79.54%** | **0.6532** | **0.9715** |

**Final test set (ConvNeXt-Tiny):** Accuracy 78.55% · Balanced Accuracy 85.96% · Macro Precision 76.80% · Macro Recall 85.96% · Macro F1 79.54% · Weighted F1 80.29% · Cohen's κ 0.6532 · ROC-AUC 0.9715.

**Per-class F1:** Vascular lesions 93.3% · Dermatofibroma 91.7% · Melanocytic nevi 84.8% · Basal cell carcinoma 82.5% · Benign keratosis-like 73.0% · Actinic keratoses 72.6% · **Melanoma 58.9%** (the hardest, most clinically critical class — high recall at 89.2% but lower precision, i.e. the model over-flags melanoma rather than missing it).

---

## 🧠 How It Works

1. **Severity mapping** — each of the 7 DermaMNIST classes is assigned a clinical severity tier:
   - **High**: Melanoma, Basal cell carcinoma, Actinic keratoses & intraepithelial carcinoma
   - **Medium**: Vascular lesions
   - **Low**: Melanocytic nevi, Benign keratosis-like lesions, Dermatofibroma
2. **Multi-architecture benchmarking** — EfficientNet-B2, ResNet50, ConvNeXt-Tiny, and DenseNet121, each with a custom classification head and a different loss function/training recipe (Focal Loss, Label Smoothing CE, Weighted CE), two-stage fine-tuning (frozen backbone → full unfreeze), EMA weight averaging, AMP mixed precision, and cosine-annealing LR.
3. **Explainability** — Grad-CAM heatmaps over the convolutional backbones, plus t-SNE/UMAP feature-embedding visualizations to inspect class separability.
4. **Robustness evaluation** — the best model is stress-tested against Gaussian noise, blur, brightness/contrast shifts, and salt-and-pepper noise to check stability under distribution shift.

---

## 📊 Dataset

**DermaMNIST** (64×64 source images, upscaled to 224×224 for training), 7 diagnostic classes:

| Class | Severity | Train | Val | Test | Total | % of data |
|---|---|---|---|---|---|---|
| Actinic keratoses & IC | High | 228 | 33 | 66 | 327 | 3.3% |
| Basal cell carcinoma | High | 359 | 52 | 103 | 514 | 5.1% |
| Benign keratosis-like | Low | 769 | 110 | 220 | 1,099 | 11.0% |
| Dermatofibroma | Low | 80 | 12 | 23 | 115 | 1.1% |
| Melanoma | High | 779 | 111 | 223 | 1,113 | 11.1% |
| Melanocytic nevi | Low | 4,693 | 671 | 1,341 | 6,705 | 67.0% |
| Vascular lesions | Medium | 99 | 14 | 29 | 142 | 1.4% |
| **Total** | | **7,007** | **1,003** | **2,005** | **10,015** | |

Class imbalance ratio: **~58:1** (Melanocytic nevi vs. Dermatofibroma) — handled with a combined strategy: `WeightedRandomSampler` + inverse-frequency class weights + Focal Loss. A full data-quality audit (NaN/Inf, duplicate, label-range, near-uniform image checks) passed clean on all splits.

---

## 🏗️ Repository Contents

| File | Description |
|---|---|
| `dl-project final.ipynb` | Full pipeline: data loading & EDA, quality verification, augmentation, imbalance handling, 4-model training (EfficientNet-B2, ResNet50, ConvNeXt-Tiny, DenseNet121), test evaluation, confusion matrices, error analysis, t-SNE/UMAP embeddings, Grad-CAM, hyperparameter tuning, 5-fold stratified cross-validation, ablation study (6 configs), loss-function comparison (5 losses), imbalance-strategy comparison (5 strategies), resolution comparison (4 resolutions), ROC/statistical significance testing, best-model selection, robustness testing, and final model export. |
| `dl-gradio.ipynb` | Interactive Gradio app: upload a skin lesion image, choose a backbone (EfficientNet-B2 / ResNet50 / ConvNeXt-Tiny / DenseNet121), and get a predicted class + severity tier + clinical note + Grad-CAM heatmap overlay + per-class probability chart. |

---

## 🔬 Evaluation Suite

The project goes well beyond a single train/test split, covering:
- ✅ Ablation study (6 configurations — EMA, sampler, focal loss, augmentation, two-stage fine-tuning, each removed in turn)
- ✅ Hyperparameter tuning (8 configurations, on a dedicated held-out HP validation split)
- ✅ 5-fold stratified cross-validation (train+val combined, test held out)
- ✅ Loss function comparison (5 losses: Plain CE, Weighted CE, Label Smoothing CE, Focal Loss γ=1/γ=2)
- ✅ Class-imbalance strategy comparison (5 strategies)
- ✅ Image resolution comparison (64 / 128 / 224 / 256 px)
- ✅ ROC curves + statistical significance testing across all 4 architectures
- ✅ Robustness testing under Gaussian noise, blur, brightness/contrast shift, and salt-and-pepper noise (ConvNeXt-Tiny stays within ~1–5 points of its clean Macro F1 under most perturbations; salt-and-pepper noise is the most damaging, dropping F1 by ~26 points)

---

## 🚀 Running the Demo

```bash
pip install gradio timm torch torchvision opencv-python-headless
```

Point `CHECKPOINT_PATHS` in `dl-gradio.ipynb` at your trained `.pth` checkpoints for each architecture, then run the notebook. The app provides:
- Image upload + architecture selector + confidence threshold slider
- Predicted class, severity tier (🔴 High / 🟠 Medium / 🟢 Low), and a clinical note
- Grad-CAM heatmap overlay showing which image regions drove the prediction
- Per-class probability bar chart



---

## 📦 Exported Artifacts

The best model (**ConvNeXt-Tiny**) is exported with full metadata (architecture, class names, severity map, normalization stats, training config, and test metrics) for easy reload and inference via the included `SkinLesionInferencePipeline` class, which supports both single-image and batch prediction.
