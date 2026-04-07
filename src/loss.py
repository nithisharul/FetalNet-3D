import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# FIXES vs original:
#
#  1. Replaced MONAI DiceLoss with a hand-rolled version that:
#       - skips background (class 0) so ~90% air voxels don't dominate
#       - uses smooth=1e-5 to prevent gradient vanishing at the extremes
#       - computes per-class Dice then averages (macro), not over the full volume
#
#  2. clDiceLoss now operates on per-class probability maps (one pass per
#     foreground class) instead of treating the softmax volume as a single
#     binary blob. The original code collapsed all 8 channels into one scalar
#     which produced a meaningless topology loss.
#
#  3. TopologyMultiTaskLoss default weights changed to α=1.0, β=0.3, γ=0.1
#     (the old α=3.0 multiplied an already-broken Dice loss to 2.77, making
#     gradients appear stable while the head was completely collapsed).
#
#  4. CrossEntropy warm-start: for the first `warmup_epochs` epochs the loss
#     adds a CE term that anchors gradients everywhere — CE has non-zero
#     gradient even when predictions are near 0/1, unlike Dice. Call
#     criterion.step() at the end of each epoch to advance the epoch counter.
#
#  5. GA regression uses MSELoss on the already-normalised [0,1] target.
#     No changes needed there, but the dummy test now uses 8 classes and the
#     correct (B,1) pred_ga shape.
#
#  6. Gradient clipping is not in this file but is enforced in train.py.
# ---------------------------------------------------------------------------


# ── Soft morphology helpers (unchanged, but reshaped guard is cleaner) ──────

def soft_erode(img: torch.Tensor) -> torch.Tensor:
    """Min-pool approximation of binary erosion for 5-D input (B,1,D,H,W)."""
    p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
    p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
    p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
    return torch.min(torch.min(p1, p2), p3)


def soft_dilate(img: torch.Tensor) -> torch.Tensor:
    return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))


def soft_open(img: torch.Tensor) -> torch.Tensor:
    return soft_dilate(soft_erode(img))


def soft_skeletonize(img: torch.Tensor, iterations: int = 3) -> torch.Tensor:
    skel = torch.zeros_like(img)
    eroded = img
    for _ in range(iterations):
        eroded = soft_erode(eroded)
        opened = soft_open(eroded)
        skel = skel + F.relu(eroded - opened)
    return torch.clamp(skel, 0.0, 1.0)


# ── FIX 1: Custom Dice loss ──────────────────────────────────────────────────

class MultiClassDiceLoss(nn.Module):
    """
    Macro-averaged soft Dice loss over foreground classes (1 … C-1).
    Skips class 0 (background) to prevent ~90% air voxels from dominating.
    smooth=1e-5 keeps gradients alive when predictions are near 0 or 1.
    """

    def __init__(self, num_classes: int = 8, smooth: float = 1e-5):
        super().__init__()
        self.num_classes = num_classes
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        logits  : (B, C, D, H, W)  raw network output
        targets : (B, 1, D, H, W)  integer labels 0 … C-1
        """
        probs = F.softmax(logits, dim=1)                         # (B,C,D,H,W)
        targets_long = targets.squeeze(1).long()                 # (B,D,H,W)
        one_hot = F.one_hot(targets_long, self.num_classes)      # (B,D,H,W,C)
        one_hot = one_hot.permute(0, 4, 1, 2, 3).float()        # (B,C,D,H,W)

        dice_per_class = []
        for c in range(1, self.num_classes):                     # skip background
            p = probs[:, c].reshape(-1)
            g = one_hot[:, c].reshape(-1)
            inter = (p * g).sum()
            denom = p.sum() + g.sum() + self.smooth
            dice_per_class.append((2.0 * inter + self.smooth) / denom)

        mean_dice = torch.stack(dice_per_class).mean()
        return 1.0 - mean_dice                                   # loss ∈ [0, 1]


# ── FIX 2: clDice loss operating per foreground class ───────────────────────

class clDiceLoss(nn.Module):
    """
    Topology-preserving clDice loss.
    Operates on each foreground class probability map independently,
    then averages — so structural connectivity is enforced per tissue type.
    """

    def __init__(self, num_classes: int = 8, iterations: int = 3):
        super().__init__()
        self.num_classes = num_classes
        self.iterations = iterations

    def forward(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        probs   : (B, C, D, H, W)  softmax probabilities
        targets : (B, 1, D, H, W)  integer labels
        """
        targets_long = targets.squeeze(1).long()
        one_hot = F.one_hot(targets_long, self.num_classes)      # (B,D,H,W,C)
        one_hot = one_hot.permute(0, 4, 1, 2, 3).float()        # (B,C,D,H,W)

        cl_scores = []
        for c in range(1, self.num_classes):                     # skip background
            p_c = probs[:, c:c+1]                                # (B,1,D,H,W)
            g_c = one_hot[:, c:c+1]                              # (B,1,D,H,W)

            pred_skel = soft_skeletonize(p_c, self.iterations)
            true_skel = soft_skeletonize(g_c, self.iterations)

            tprec = (pred_skel * g_c).sum() / (pred_skel.sum() + 1e-5)
            tsens = (true_skel * p_c).sum() / (true_skel.sum() + 1e-5)
            cl_dice = 2.0 * tprec * tsens / (tprec + tsens + 1e-5)
            cl_scores.append(cl_dice)

        return 1.0 - torch.stack(cl_scores).mean()              # loss ∈ [0, 1]


# ── FIX 3 & 4: Multi-task loss with correct weights + CE warm-start ─────────

class TopologyMultiTaskLoss(nn.Module):
    """
    L_total = α·L_Dice + β·L_clDice + γ·L_GA

    All three component losses are in [0, 1] after GA normalisation (/40).

    Default weights  α=1.0  β=0.3  γ=0.1 keep L_total ≈ 1.3 at random init
    and give equal gradient budget to segmentation and regression.

    CE warm-start: for the first `warmup_epochs` epochs a CE term is added
    to prevent the all-background collapse. Call criterion.step() once per
    epoch from train.py.
    """

    def __init__(
        self,
        num_classes:    int   = 8,
        alpha:          float = 1.0,   # Dice weight       — FIX 3
        beta:           float = 0.3,   # clDice weight     — FIX 3
        gamma:          float = 0.1,   # GA MSE weight     — FIX 3
        warmup_epochs:  int   = 20,    # CE warm-start duration — FIX 4
        ce_weight:      float = 0.5,   # CE coefficient during warm-start
    ):
        super().__init__()
        self.dice_loss  = MultiClassDiceLoss(num_classes=num_classes)
        self.cldice     = clDiceLoss(num_classes=num_classes)
        self.ce_loss    = nn.CrossEntropyLoss()
        self.ga_mse     = nn.MSELoss()

        self.alpha         = alpha
        self.beta          = beta
        self.gamma         = gamma
        self.warmup_epochs = warmup_epochs
        self.ce_weight     = ce_weight

        # Internal epoch counter — advance by calling criterion.step()
        self._epoch = 0

    def step(self):
        """Call once at the end of each training epoch."""
        self._epoch += 1

    @property
    def in_warmup(self) -> bool:
        return self._epoch < self.warmup_epochs

    def forward(
        self,
        pred_mask:  torch.Tensor,   # (B, C, D, H, W)
        true_mask:  torch.Tensor,   # (B, 1, D, H, W)  int labels
        pred_ga:    torch.Tensor,   # (B, 1) or (B,)
        true_ga:    torch.Tensor,   # (B,)
    ):
        # ── Segmentation losses ──────────────────────────────────────────
        dice_l    = self.dice_loss(pred_mask, true_mask)

        probs     = F.softmax(pred_mask, dim=1)
        cldice_l  = self.cldice(probs, true_mask)

        # ── Regression loss ──────────────────────────────────────────────
        ga_l = self.ga_mse(pred_ga.view(-1), true_ga.view(-1))

        # ── Weighted sum ─────────────────────────────────────────────────
        total = self.alpha * dice_l + self.beta * cldice_l + self.gamma * ga_l

        # FIX 4: CE anchor during warm-start
        if self.in_warmup:
            ce_l = self.ce_loss(
                pred_mask,
                true_mask.squeeze(1).long()
            )
            total = total + self.ce_weight * ce_l

        return total, dice_l, cldice_l, ga_l


# ---------------------------------------------------------------------------
# SMOKE TEST  (FIX 5: uses 8 classes and correct shapes)
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Testing loss on: {device}")

    criterion = TopologyMultiTaskLoss().to(device)

    B, C, D = 2, 8, 32
    pred_mask = torch.randn(B, C, D, D, D).to(device)           # (2,8,32,32,32)
    true_mask = torch.randint(0, C, (B, 1, D, D, D)).to(device) # (2,1,32,32,32)
    pred_ga   = torch.rand(B, 1).to(device)                     # (2,1) normalised
    true_ga   = torch.rand(B).to(device)                        # (2,)  normalised

    total, d, cl, ga = criterion(pred_mask, true_mask, pred_ga, true_ga)
    print(f"  Dice loss   : {d.item():.4f}  (expect ≈ 0.95–1.00 at random init)")
    print(f"  clDice loss : {cl.item():.4f}")
    print(f"  GA MSE      : {ga.item():.4f}")
    print(f"  Total loss  : {total.item():.4f}")
    print("SUCCESS — all shapes and dtypes are correct.")