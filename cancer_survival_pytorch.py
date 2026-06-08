"""
=============================================================================
Cancer Survival Prediction using Deep Learning — PyTorch Implementation
Author : Bilal Hassan Qadri
MSc AI & Robotics, University of Hertfordshire (Distinction)

This project extends prior research in ensemble-based machine learning for clinical
survival prediction into deep learning methodologies utilizing PyTorch. The objective
remains the prediction of patient outcomes from clinical features; however, this
implementation leverages a multi-layer neural network architecture featuring residual
connections, batch normalization, and dropout, optimized end-to-end.

Why this architecture?
  Clinical tabular data is dense, heterogeneous, and imbalanced. A deep
  network needs residual connections to avoid vanishing gradients on deeper
  layers, batch normalisation to stabilise training across feature scales,
  and heavy dropout to prevent overfitting on medical datasets where N is
  often small relative to feature count.

Dataset used: Wisconsin Breast Cancer Dataset (sklearn built-in)
  - 569 samples, 30 features, binary target (malignant/benign)
  - Directly relevant to cancer research (Baryawno lab domain)
  - Publicly available, no data sharing agreement required

Key techniques demonstrated:
  1. Custom PyTorch Dataset class for tabular clinical data
  2. Residual MLP architecture with skip connections
  3. Class-weighted loss for imbalanced target handling
  4. Learning rate scheduler (ReduceLROnPlateau)
  5. Early stopping to prevent overfitting
  6. Comprehensive evaluation: accuracy, AUC-ROC, F1, confusion matrix
  7. Training curve visualisation
  8. Reproducible with fixed random seeds throughout
=============================================================================
"""

import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns

# PyTorch core
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

# Sklearn utilities
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, roc_auc_score, f1_score,
    confusion_matrix, classification_report,
    roc_curve, precision_recall_curve, average_precision_score
)

# ── Reproducibility ───────────────────────────────────────────────────────────
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
torch.backends.cudnn.deterministic = True

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"\nRunning on device: {DEVICE}")


# =============================================================================
# SECTION 1 — Data Loading and Preprocessing
# =============================================================================
# The Wisconsin Breast Cancer dataset is utilized as a clean, publicly available
# proxy for the clinical feature data typical of cancer research.
# Features are computed from digitized images of a fine needle aspirate (FNA)
# of a breast mass, characterizing cell nuclei present in the image.
# This methodology aligns with digital histopathology frameworks utilized in
# pan-cancer research pipelines (e.g., Baryawno Lab).

print("\n" + "=" * 65)
print("SECTION 1: Data loading and preprocessing")
print("=" * 65)

data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name='survival')

# In the original dataset: 0 = malignant, 1 = benign
# We reframe as survival context: 1 = survived (benign), 0 = did not (malignant)
print(f"\n  Dataset: Wisconsin Breast Cancer (sklearn built-in)")
print(f"  Samples : {X.shape[0]}")
print(f"  Features: {X.shape[1]}")
print(f"  Target distribution:")
print(f"    Class 0 (malignant): {(y==0).sum()} ({(y==0).mean()*100:.1f}%)")
print(f"    Class 1 (benign)   : {(y==1).sum()} ({(y==1).mean()*100:.1f}%)")
print(f"\n  Mild class imbalance present — handled via class-weighted loss")

# Stratified split: 70% train, 15% validation, 15% test
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=SEED, stratify=y
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=SEED, stratify=y_temp
)
# 0.176 of 0.85 ≈ 0.15 of total → gives 70/15/15 split

print(f"\n  Split: {len(X_train)} train / {len(X_val)} val / {len(X_test)} test")

# Feature scaling — fit on train only, transform all sets
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_val_s   = scaler.transform(X_val)
X_test_s  = scaler.transform(X_test)

# Compute class weights for the loss function
# This handles imbalance at the loss level, complementing the data itself
n_neg = (y_train == 0).sum()
n_pos = (y_train == 1).sum()
pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32).to(DEVICE)
print(f"\n  Class weight for positive class (benign): {pos_weight.item():.3f}")


# =============================================================================
# SECTION 2 — Custom PyTorch Dataset
# =============================================================================
# Wrapping tabular data in a PyTorch Dataset class enables DataLoader
# integration, which handles batching, shuffling, and memory-efficient
# iteration automatically. This is the standard pattern for any PyTorch
# training pipeline and makes the code extensible to larger datasets.

class ClinicalDataset(Dataset):
    """
    PyTorch Dataset for tabular clinical feature data.

    Converts numpy arrays to float32 tensors for GPU compatibility.
    Labels are float32 for BCEWithLogitsLoss compatibility.
    """
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.X = torch.tensor(features, dtype=torch.float32)
        self.y = torch.tensor(labels.values
                              if hasattr(labels, 'values') else labels,
                              dtype=torch.float32)

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


# DataLoaders — shuffle training data each epoch, not val/test
BATCH_SIZE = 32

train_loader = DataLoader(
    ClinicalDataset(X_train_s, y_train),
    batch_size=BATCH_SIZE, shuffle=True,  drop_last=False
)
val_loader = DataLoader(
    ClinicalDataset(X_val_s, y_val),
    batch_size=BATCH_SIZE, shuffle=False
)
test_loader = DataLoader(
    ClinicalDataset(X_test_s, y_test),
    batch_size=BATCH_SIZE, shuffle=False
)

print(f"\n  DataLoaders created — batch size: {BATCH_SIZE}")


# =============================================================================
# SECTION 3 — Residual MLP Architecture
# =============================================================================
# Why residual connections for tabular data?
#   In deep networks, gradients can vanish in early layers, preventing learning.
#   A residual (skip) connection adds the input of a block directly to its
#   output: output = F(x) + x. This means gradients flow directly through
#   the skip connection, keeping early layers trainable even when the network
#   is deep.
#
# Architecture overview:
#   Input (30 features)
#     → Input projection layer (30 → hidden_dim)
#     → 3 × Residual blocks [Linear → BN → ReLU → Dropout → Linear → BN]
#     → Output head (hidden_dim → 1)
#   Output is a raw logit — sigmoid applied at inference time

class ResidualBlock(nn.Module):
    """
    A single residual block for tabular data.
    Structure: Linear → BatchNorm → ReLU → Dropout → Linear → BatchNorm
    Skip connection: adds input to output before final activation.
    """
    def __init__(self, dim: int, dropout_rate: float = 0.3):
        super().__init__()
        self.block = nn.Sequential(
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(dim, dim),
            nn.BatchNorm1d(dim),
        )
        self.activation = nn.ReLU()

    def forward(self, x):
        # Residual connection: F(x) + x
        return self.activation(self.block(x) + x)


class ClinicalResidualMLP(nn.Module):
    """
    Residual MLP for binary clinical outcome prediction.

    Architecture:
      - Input projection: maps raw features to hidden_dim
      - N residual blocks with skip connections
      - Output head: projects to single logit for BCEWithLogitsLoss

    Args:
        input_dim   : number of input features (30 for breast cancer)
        hidden_dim  : width of all hidden layers (default 128)
        n_blocks    : number of residual blocks (default 3)
        dropout_rate: dropout probability within each block (default 0.3)
    """
    def __init__(self,
                 input_dim:    int   = 30,
                 hidden_dim:   int   = 128,
                 n_blocks:     int   = 3,
                 dropout_rate: float = 0.3):
        super().__init__()

        # Project input features into the hidden dimension space
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )

        # Stack of residual blocks
        self.res_blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout_rate)
              for _ in range(n_blocks)]
        )

        # Output head — single logit (no sigmoid here; BCEWithLogitsLoss
        # applies sigmoid internally for numerical stability)
        self.output_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout_rate / 2),
            nn.Linear(hidden_dim // 2, 1)
        )

        # Initialise weights with Kaiming uniform (best practice for ReLU nets)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, nonlinearity='relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x = self.res_blocks(x)
        return self.output_head(x).squeeze(1)


# Instantiate model
INPUT_DIM  = X_train_s.shape[1]   # 30 features
HIDDEN_DIM = 128
N_BLOCKS   = 3
DROPOUT    = 0.3

model = ClinicalResidualMLP(
    input_dim    = INPUT_DIM,
    hidden_dim   = HIDDEN_DIM,
    n_blocks     = N_BLOCKS,
    dropout_rate = DROPOUT
).to(DEVICE)

# Count trainable parameters
total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n" + "=" * 65)
print("SECTION 3: Model architecture")
print("=" * 65)
print(model)
print(f"\n  Total trainable parameters: {total_params:,}")


# =============================================================================
# SECTION 4 — Training Configuration
# =============================================================================
# Loss: BCEWithLogitsLoss with pos_weight for class imbalance
#   Combines sigmoid + binary cross-entropy in one numerically stable op.
#   pos_weight upweights the minority class loss to compensate for imbalance.
#
# Optimiser: AdamW (Adam with decoupled weight decay)
#   Weight decay acts as L2 regularisation, reducing overfitting on small
#   clinical datasets.
#
# Scheduler: ReduceLROnPlateau
#   Reduces learning rate by factor 0.5 when validation loss stops improving.
#   This adapts the learning rate automatically without manual tuning.
#
# Early stopping: stops training if val loss does not improve for 20 epochs.
#   Saves the best model weights seen during training.

LEARNING_RATE = 1e-3
WEIGHT_DECAY  = 1e-4
N_EPOCHS      = 200
PATIENCE      = 20          # early stopping patience

criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
optimizer = optim.AdamW(model.parameters(),
                        lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='min', factor=0.5, patience=10, verbose=False
)

print(f"\n" + "=" * 65)
print("SECTION 4: Training configuration")
print("=" * 65)
print(f"  Loss         : BCEWithLogitsLoss (pos_weight={pos_weight.item():.3f})")
print(f"  Optimiser    : AdamW (lr={LEARNING_RATE}, weight_decay={WEIGHT_DECAY})")
print(f"  Scheduler    : ReduceLROnPlateau (factor=0.5, patience=10)")
print(f"  Max epochs   : {N_EPOCHS}")
print(f"  Early stop   : patience={PATIENCE} epochs")


# =============================================================================
# SECTION 5 — Training Loop
# =============================================================================

def run_epoch(model, loader, criterion, optimizer=None, train=True):
    """
    Run one epoch of training or evaluation.

    Args:
        model    : the PyTorch model
        loader   : DataLoader for this split
        criterion: loss function
        optimizer: pass None for eval mode (no weight updates)
        train    : if True, computes gradients and updates weights

    Returns:
        avg_loss : mean loss over all batches
        all_preds: predicted probabilities (numpy)
        all_labels: true labels (numpy)
    """
    model.train() if train else model.eval()

    total_loss = 0.0
    all_preds, all_labels = [], []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
        for X_batch, y_batch in loader:
            X_batch = X_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE)

            logits = model(X_batch)
            loss   = criterion(logits, y_batch)

            if train:
                optimizer.zero_grad()
                loss.backward()
                # Gradient clipping — prevents exploding gradients
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            total_loss  += loss.item() * len(y_batch)
            probs        = torch.sigmoid(logits).cpu().numpy()
            all_preds   .extend(probs)
            all_labels  .extend(y_batch.cpu().numpy())

    avg_loss = total_loss / len(loader.dataset)
    return avg_loss, np.array(all_preds), np.array(all_labels)


print(f"\n" + "=" * 65)
print("SECTION 5: Training")
print("=" * 65)

# Training history storage
history = {
    'train_loss': [], 'val_loss'  : [],
    'train_auc' : [], 'val_auc'   : [],
    'lr'        : []
}

best_val_loss   = float('inf')
best_weights    = None
epochs_no_improve = 0

for epoch in range(1, N_EPOCHS + 1):

    train_loss, train_preds, train_labels = run_epoch(
        model, train_loader, criterion, optimizer, train=True
    )
    val_loss, val_preds, val_labels = run_epoch(
        model, val_loader, criterion, train=False
    )

    train_auc = roc_auc_score(train_labels, train_preds)
    val_auc   = roc_auc_score(val_labels,   val_preds)
    current_lr = optimizer.param_groups[0]['lr']

    history['train_loss'].append(train_loss)
    history['val_loss']  .append(val_loss)
    history['train_auc'] .append(train_auc)
    history['val_auc']   .append(val_auc)
    history['lr']        .append(current_lr)

    scheduler.step(val_loss)

    # Early stopping check
    if val_loss < best_val_loss - 1e-4:
        best_val_loss       = val_loss
        best_weights        = {k: v.clone() for k, v in model.state_dict().items()}
        epochs_no_improve   = 0
    else:
        epochs_no_improve += 1

    if epoch % 20 == 0 or epoch == 1:
        print(f"  Epoch {epoch:>3} | "
              f"Train loss: {train_loss:.4f} | Val loss: {val_loss:.4f} | "
              f"Train AUC: {train_auc:.4f} | Val AUC: {val_auc:.4f} | "
              f"LR: {current_lr:.2e}")

    if epochs_no_improve >= PATIENCE:
        print(f"\n  Early stopping at epoch {epoch} "
              f"(no improvement for {PATIENCE} epochs)")
        break

# Restore best weights
model.load_state_dict(best_weights)
print(f"\n  Best model restored — val loss: {best_val_loss:.4f}")


# =============================================================================
# SECTION 6 — Test Set Evaluation
# =============================================================================

print(f"\n" + "=" * 65)
print("SECTION 6: Final evaluation on held-out test set")
print("=" * 65)

_, test_probs, test_labels = run_epoch(
    model, test_loader, criterion, train=False
)

# Convert probabilities to binary predictions at 0.5 threshold
test_preds = (test_probs >= 0.5).astype(int)

acc  = accuracy_score (test_labels, test_preds)
auc  = roc_auc_score  (test_labels, test_probs)
f1   = f1_score       (test_labels, test_preds)
ap   = average_precision_score(test_labels, test_probs)

print(f"\n  Test Accuracy          : {acc:.4f}")
print(f"  Test AUC-ROC           : {auc:.4f}")
print(f"  Test F1-Score          : {f1:.4f}")
print(f"  Test Avg Precision     : {ap:.4f}")
print(f"\n{classification_report(test_labels, test_preds, target_names=['Malignant','Benign'])}")


# =============================================================================
# SECTION 7 — Visualisations
# =============================================================================

print(f"\n" + "=" * 65)
print("SECTION 7: Generating visualisations")
print("=" * 65)

fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.4, wspace=0.35)

epochs_range = range(1, len(history['train_loss']) + 1)

# ── Plot 1: Training and validation loss ─────────────────────────────────────
ax1 = fig.add_subplot(gs[0, 0])
ax1.plot(epochs_range, history['train_loss'], label='Train loss',
         color='steelblue', linewidth=1.5)
ax1.plot(epochs_range, history['val_loss'],   label='Val loss',
         color='darkorange', linewidth=1.5)
ax1.set_title('Training & Validation Loss', fontweight='bold')
ax1.set_xlabel('Epoch')
ax1.set_ylabel('BCEWithLogitsLoss')
ax1.legend()
ax1.grid(alpha=0.3)

# ── Plot 2: AUC-ROC over epochs ───────────────────────────────────────────────
ax2 = fig.add_subplot(gs[0, 1])
ax2.plot(epochs_range, history['train_auc'], label='Train AUC',
         color='steelblue', linewidth=1.5)
ax2.plot(epochs_range, history['val_auc'],   label='Val AUC',
         color='darkorange', linewidth=1.5)
ax2.axhline(0.95, color='red', linestyle='--', alpha=0.5, label='0.95 reference')
ax2.set_title('AUC-ROC Over Training', fontweight='bold')
ax2.set_xlabel('Epoch')
ax2.set_ylabel('AUC-ROC')
ax2.set_ylim(0.5, 1.05)
ax2.legend()
ax2.grid(alpha=0.3)

# ── Plot 3: Learning rate schedule ────────────────────────────────────────────
ax3 = fig.add_subplot(gs[0, 2])
ax3.semilogy(epochs_range, history['lr'], color='purple', linewidth=1.5)
ax3.set_title('Learning Rate Schedule', fontweight='bold')
ax3.set_xlabel('Epoch')
ax3.set_ylabel('Learning Rate (log scale)')
ax3.grid(alpha=0.3)

# ── Plot 4: Confusion matrix ──────────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1, 0])
cm  = confusion_matrix(test_labels, test_preds)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax4,
            xticklabels=['Malignant','Benign'],
            yticklabels=['Malignant','Benign'])
ax4.set_title('Confusion Matrix — Test Set', fontweight='bold')
ax4.set_xlabel('Predicted')
ax4.set_ylabel('Actual')

# ── Plot 5: ROC curve ─────────────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1, 1])
fpr, tpr, _ = roc_curve(test_labels, test_probs)
ax5.plot(fpr, tpr, color='steelblue', linewidth=2,
         label=f'ROC (AUC = {auc:.4f})')
ax5.plot([0,1],[0,1], 'k--', linewidth=1, alpha=0.5, label='Random classifier')
ax5.fill_between(fpr, tpr, alpha=0.1, color='steelblue')
ax5.set_title('ROC Curve — Test Set', fontweight='bold')
ax5.set_xlabel('False Positive Rate')
ax5.set_ylabel('True Positive Rate')
ax5.legend()
ax5.grid(alpha=0.3)

# ── Plot 6: Precision-Recall curve ───────────────────────────────────────────
ax6 = fig.add_subplot(gs[1, 2])
prec, rec, _ = precision_recall_curve(test_labels, test_probs)
ax6.plot(rec, prec, color='darkorange', linewidth=2,
         label=f'PR (AP = {ap:.4f})')
ax6.fill_between(rec, prec, alpha=0.1, color='darkorange')
ax6.set_title('Precision-Recall Curve — Test Set', fontweight='bold')
ax6.set_xlabel('Recall')
ax6.set_ylabel('Precision')
ax6.legend()
ax6.grid(alpha=0.3)

plt.suptitle(
    f'Clinical Cancer Survival Prediction — Residual MLP\n'
    f'Test Accuracy: {acc:.4f}  |  AUC-ROC: {auc:.4f}  |  F1: {f1:.4f}',
    fontsize=13, fontweight='bold'
)

plt.savefig('training_results.png', dpi=150, bbox_inches='tight')
plt.show()
print("  Saved: training_results.png")

# Save model weights
torch.save({
    'model_state_dict' : model.state_dict(),
    'optimizer_state'  : optimizer.state_dict(),
    'scaler_mean'      : scaler.mean_,
    'scaler_scale'     : scaler.scale_,
    'feature_names'    : list(data.feature_names),
    'test_auc'         : auc,
    'test_accuracy'    : acc,
}, 'best_model.pt')
print("  Saved: best_model.pt")

print(f"\n" + "=" * 65)
print("Training complete.")
print(f"  Final test AUC-ROC  : {auc:.4f}")
print(f"  Final test accuracy : {acc:.4f}")
print(f"  Model saved to      : best_model.pt")
print("=" * 65)
