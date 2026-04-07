import os
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from monai.metrics import DiceMetric

from dataset import FeTADataset, train_transforms, val_transforms
from model import HybridFetalNet
from loss import TopologyMultiTaskLoss

# ---------------------------------------------------------------------------
# FIXES vs original:
#
#  1. Loss weights changed to α=1.0, β=0.3, γ=0.1.
#     The old α=3.0 pushed the total to 2.77 from Dice alone, giving near-zero
#     gradient through a saturated loss — the root cause of the collapse.
#
#  2. GA head warm-start freeze: for the first FREEZE_EPOCHS the regression
#     head parameters are frozen so the shared encoder learns segmentation
#     features before the regression head competes for gradient budget.
#
#  3. Gradient clipping (max_norm=1.0) prevents large combined updates from
#     both task heads destabilising the shared encoder weights.
#
#  4. criterion.step() is called at the end of every epoch so the built-in
#     CrossEntropy warm-start inside TopologyMultiTaskLoss deactivates itself
#     automatically after WARMUP_EPOCHS.
#
#  5. Added a proper validation loop that logs the REAL Dice score (not Dice
#     loss) using MONAI's DiceMetric. "Dice: 0.9228" in the original logs was
#     the loss, not the score — actual performance was ~7.7%.
#
#  6. OneCycleLR scheduler replaces the flat 1e-4 LR for faster convergence.
#
#  7. Train/val split (80/20) so there is an honest held-out set.
#
#  8. Model checkpoint saves the best validation Dice score, not just the
#     final epoch.
# ---------------------------------------------------------------------------

# ── Hyper-parameters ─────────────────────────────────────────────────────────
DATA_DIR      = r"C:\Users\Asus\Desktop\Fetal_Hybrid_Net\data\feta_2.4"
TSV_FILE      = r"C:\Users\Asus\Desktop\Fetal_Hybrid_Net\data\feta_2.4\participants.tsv"
SAVE_PATH     = "fetal_hybrid_best.pth"

EPOCHS        = 100
BATCH_SIZE    = 2
LR_MAX        = 3e-4          # OneCycleLR peak LR
NUM_CLASSES   = 8

# FIX 1
ALPHA         = 1.0           # Dice weight
BETA          = 0.3           # clDice weight
GAMMA         = 0.1           # GA regression weight

WARMUP_EPOCHS = 20            # CE anchor active for first 20 epochs (in loss.py)
FREEZE_EPOCHS = 15            # GA head frozen for first 15 epochs   (FIX 2)

VAL_SPLIT     = 0.2           # 20% held-out validation set


# ── Helpers ───────────────────────────────────────────────────────────────────

def set_ga_head_frozen(model, frozen=True):
    # Match the name used in model.py
    for p in model.ga_head.parameters(): 
        p.requires_grad = not frozen


def compute_real_dice(pred_logits: torch.Tensor, true_labels: torch.Tensor,
                      metric: DiceMetric) -> None:
    """
    FIX 5: accumulate the REAL Dice score (not Dice loss) into MONAI metric.
    pred_logits : (B, C, D, H, W)
    true_labels : (B, 1, D, H, W)  int
    """
    pred_cls  = pred_logits.argmax(dim=1, keepdim=True)               # (B,1,D,H,W)
    pred_oh   = F.one_hot(pred_cls.squeeze(1), NUM_CLASSES)           # (B,D,H,W,C)
    pred_oh   = pred_oh.permute(0, 4, 1, 2, 3).float()               # (B,C,D,H,W)
    true_oh   = F.one_hot(true_labels.squeeze(1).long(), NUM_CLASSES) # (B,D,H,W,C)
    true_oh   = true_oh.permute(0, 4, 1, 2, 3).float()               # (B,C,D,H,W)
    metric(y_pred=pred_oh, y=true_oh)


# ── Main training loop ────────────────────────────────────────────────────────

def train() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Dataset & split ───────────────────────────────────────────────────
    full_ds = FeTADataset(data_dir=DATA_DIR, tsv_path=TSV_FILE, transform=None)
    n_val   = max(1, int(len(full_ds) * VAL_SPLIT))
    n_train = len(full_ds) - n_val
    train_indices, val_indices = random_split(
        range(len(full_ds)), [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # Apply correct transforms per split
    class SubsetWithTransform(torch.utils.data.Dataset):
        def __init__(self, dataset, indices, transform):
            self.dataset   = dataset
            self.indices   = list(indices)
            self.transform = transform
            # Temporarily swap the dataset's transform
        def __len__(self): return len(self.indices)
        def __getitem__(self, i):
            old_t = self.dataset.transform
            self.dataset.transform = self.transform
            item = self.dataset[self.indices[i]]
            self.dataset.transform = old_t
            return item

    train_ds = SubsetWithTransform(full_ds, train_indices, train_transforms)
    val_ds   = SubsetWithTransform(full_ds, val_indices,   val_transforms)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True,  num_workers=0, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=1,          shuffle=False, num_workers=0)

    print(f"Train: {len(train_ds)} subjects | Val: {len(val_ds)} subjects")

    # ── Model ─────────────────────────────────────────────────────────────
    model = HybridFetalNet(in_channels=1, num_classes=NUM_CLASSES).to(device)

    # Quick shape probe — catches decoder wiring bugs before wasting GPU time
    with torch.no_grad():
        _x = torch.randn(1, 1, 64, 64, 64).to(device)
        _seg, _ga = model(_x)
        assert _seg.shape == (1, NUM_CLASSES, 64, 64, 64), \
            f"Segmentation head shape wrong: {_seg.shape}"
        assert _ga.shape in [(1, 1), (1,)], \
            f"GA head shape wrong: {_ga.shape}"
    print(f"Model shape probe OK — seg={_seg.shape}, ga={_ga.shape}")

    # ── Loss, optimiser, scheduler ────────────────────────────────────────
    # FIX 1: corrected weights
    criterion = TopologyMultiTaskLoss(
        num_classes   = NUM_CLASSES,
        alpha         = ALPHA,
        beta          = BETA,
        gamma         = GAMMA,
        warmup_epochs = WARMUP_EPOCHS,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=LR_MAX / 10)

    # FIX 6: OneCycleLR — 10% warm-up then cosine decay
    scheduler = optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr       = LR_MAX,
        steps_per_epoch = len(train_loader),
        epochs       = EPOCHS,
        pct_start    = 0.1,
        anneal_strategy = "cos",
    )

    # FIX 5: MONAI Dice metric for real score logging
    dice_metric = DiceMetric(include_background=False, reduction="mean")

    best_val_dice = 0.0

    print("\n=========================================")
    print("  HYBRID FETAL NET — TRAINING START")
    print(f"  α={ALPHA}  β={BETA}  γ={GAMMA}")
    print(f"  CE warm-start: {WARMUP_EPOCHS} epochs")
    print(f"  GA head freeze: {FREEZE_EPOCHS} epochs")
    print("=========================================\n")

    for epoch in range(EPOCHS):

        # ── FIX 2: GA head freeze schedule ───────────────────────────────
        if epoch == 0:
            set_ga_head_frozen(model, frozen=True)
            print(f"[Epoch 1] GA head FROZEN for {FREEZE_EPOCHS} epochs.")
        elif epoch == FREEZE_EPOCHS:
            set_ga_head_frozen(model, frozen=False)
            print(f"[Epoch {epoch+1}] GA head UNFROZEN — joint training begins.")

        # ── Training pass ─────────────────────────────────────────────────
        model.train()
        epoch_loss = 0.0

        for batch_idx, (images, labels, gas) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.to(device)
            gas    = gas.to(device)

            optimizer.zero_grad()
            pred_masks, pred_gas = model(images)

            loss, d_loss, cl_loss, ga_loss = criterion(
                pred_masks, labels, pred_gas, gas
            )

            loss.backward()

            # FIX 3: gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            epoch_loss += loss.item()

            if batch_idx % 5 == 0:
                lr_now = scheduler.get_last_lr()[0]
                warmup_tag = " [CE warm-start]" if criterion.in_warmup else ""
                print(
                    f"  Ep {epoch+1:03d} | Batch {batch_idx:02d}/{len(train_loader)} "
                    f"| Loss {loss.item():.4f} "
                    f"(Dice-loss {d_loss.item():.4f}, "
                    f"clDice {cl_loss.item():.4f}, "
                    f"GA {ga_loss.item():.4f}) "
                    f"| LR {lr_now:.2e}"
                    f"{warmup_tag}"
                )

        avg_train_loss = epoch_loss / len(train_loader)

        # ── FIX 4: advance CE warm-start counter ─────────────────────────
        criterion.step()

        # ── Validation pass ───────────────────────────────────────────────
        model.eval()
        val_loss = 0.0
        dice_metric.reset()

        with torch.no_grad():
            for images, labels, gas in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                gas    = gas.to(device)

                pred_masks, pred_gas = model(images)

                loss, d_loss, cl_loss, ga_loss = criterion(
                    pred_masks, labels, pred_gas, gas
                )
                val_loss += loss.item()

                # FIX 5: accumulate REAL Dice score (not Dice loss)
                compute_real_dice(pred_masks, labels, dice_metric)

        avg_val_loss  = val_loss / len(val_loader)
        real_dice     = dice_metric.aggregate().item()   # ← the number you care about
        dice_metric.reset()

        print(
            f">>> Epoch {epoch+1:03d} | "
            f"Train loss {avg_train_loss:.4f} | "
            f"Val loss {avg_val_loss:.4f} | "
            f"Val Dice SCORE {real_dice:.4f}  "          # ← this is 1 = perfect
            f"({'↑ best' if real_dice > best_val_dice else ''})\n"
        )

        # FIX 8: save only when validation Dice improves
        if real_dice > best_val_dice:
            best_val_dice = real_dice
            torch.save(model.state_dict(), SAVE_PATH)

    print(f"Training complete. Best val Dice score: {best_val_dice:.4f}")
    print(f"Model saved to: {SAVE_PATH}")


if __name__ == "__main__":
    train()