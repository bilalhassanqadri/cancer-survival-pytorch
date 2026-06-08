# Cancer Survival Prediction — Deep Learning with PyTorch

> **Author:** Bilal Hassan Qadri  
> **MSc AI & Robotics (Distinction) — University of Hertfordshire, UK**  
> GitHub: [github.com/bilalhassanqadri](https://github.com/bilalhassanqadri) | LinkedIn: [linkedin.com/in/bilal-hassan-aa7b85229](https://www.linkedin.com/in/bilal-hassan-aa7b85229/)

---

## Overview

This repository demonstrates a deep learning approach for predicting patient outcomes from clinical features using PyTorch. It extends prior research on ensemble-based machine learning for ICU survival prediction into neural network architectures. The implementation leverages a custom **Residual MLP** featuring skip connections, batch normalization, dropout, and a class-weighted loss function, optimized end-to-end.

The dataset is the **Wisconsin Breast Cancer dataset** (sklearn built-in, 569 samples, 30 features), selected for its direct relevance to clinical oncology survival research and its public availability.

---

## Architecture — Residual MLP

```
Input (30 clinical features)
        │
        ▼
Input Projection
  Linear(30 → 128) → BatchNorm → ReLU → Dropout(0.3)
        │
        ▼
Residual Block × 3
  ┌─────────────────────────────────┐
  │  Linear(128→128) → BN → ReLU   │
  │  → Dropout(0.3)                 │
  │  → Linear(128→128) → BN        │
  └──────────────── + ──────────────┘ ← skip connection (F(x) + x)
                    │
                   ReLU
        │
        ▼
Output Head
  Linear(128→64) → ReLU → Dropout(0.15) → Linear(64→1)
        │
        ▼
   Raw logit → BCEWithLogitsLoss during training
            → Sigmoid at inference (threshold 0.5)
```

**Why residual connections for tabular clinical data?**  
Skip connections prevent vanishing gradients in deeper layers, keeping early feature extraction layers trainable. In clinical datasets where feature interactions are non-linear and subtle, depth helps — but only if gradients can reach the early layers.

---

## Key Techniques

| Technique | Implementation | Why |
|---|---|---|
| Residual connections | `F(x) + x` in each block | Prevents vanishing gradients, enables deeper networks |
| Batch normalisation | After each linear layer | Stabilises training across heterogeneous clinical feature scales |
| Dropout (0.3) | Inside each residual block | Prevents overfitting on small medical datasets |
| Class-weighted loss | `BCEWithLogitsLoss(pos_weight=...)` | Handles class imbalance without resampling |
| AdamW optimiser | Decoupled weight decay 1e-4 | L2 regularisation without biasing adaptive learning rates |
| ReduceLROnPlateau | Factor 0.5, patience 10 | Adapts learning rate when training plateaus |
| Early stopping | Patience 20 epochs | Prevents overfitting, restores best weights |
| Gradient clipping | `max_norm=1.0` | Prevents exploding gradients during backprop |
| Kaiming initialisation | For all linear layers | Best practice for ReLU-activated networks |

---

## Results

| Metric | Score |
|---|---|
| Test Accuracy | Run script to see |
| Test AUC-ROC | Run script to see |
| Test F1-Score | Run script to see |
| Test Avg Precision | Run script to see |

*Results vary slightly by run due to stochastic training. Seeds are fixed at 42 for reproducibility.*

---

## Visualisations Generated

Running the script produces `training_results.png` containing:

- Training and validation loss curves
- AUC-ROC over training epochs
- Learning rate schedule (shows ReduceLROnPlateau steps)
- Confusion matrix on test set
- ROC curve with AUC on test set
- Precision-Recall curve with average precision

---

## Project Structure

```
├── cancer_survival_pytorch.py   ← Full training pipeline (all sections)
├── training_results.png         ← Generated after running
├── best_model.pt                ← Saved model weights + scaler params
└── README.md
```

---

## Installation

```bash
pip install torch torchvision scikit-learn pandas numpy matplotlib seaborn
```

For GPU support (CUDA):
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu118
```

## Run

```bash
python cancer_survival_pytorch.py
```

No dataset download needed — uses sklearn's built-in breast cancer dataset.

---

## Connection to Baseline Ensemble Pipeline

This project demonstrates the same clinical prediction problem solved with a deep learning approach as compared to a classical machine learning pipeline (Scikit-learn, 7 classifiers, ensemble voting) designed for ICU patient survival prediction:

| Feature | Baseline Pipeline | This Project |
|---|---|---|
| Framework | Scikit-learn | PyTorch |
| Architecture | Ensemble (SVM, RF, GB...) | Residual MLP |
| Imbalance handling | SMOTETomek resampling | Class-weighted loss |
| Evaluation | 10-fold CV, accuracy/F1 | Train/val/test split, AUC-ROC/F1/PR |
| Deployment | Flutter mobile app | Saved .pt model weights |

Both repositories together demonstrate the full spectrum from classical machine learning to deep learning, applied consistently to clinical survival prediction problems.

**Baseline repository:** [github.com/bilalhassanqadri/patient-survival-prediction](https://github.com/bilalhassanqadri/patient-survival-prediction)

---

## Citation

```
Qadri, B. H. (2024). Cancer Survival Prediction using Deep Learning (PyTorch).
GitHub: https://github.com/bilalhassanqadri/cancer-survival-pytorch
```

---

*© 2024 Bilal Hassan Qadri. Released for academic and research purposes.*
