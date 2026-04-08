# finetune_ga.py - STABILIZED VERSION
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split, Subset
import warnings
warnings.filterwarnings("ignore")

from src.model import HybridFetalNet
from src.dataset import FeTADataset, train_transforms, val_transforms

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CHECKPOINT = "fetal_hybrid_best.pth"         
SAVE_PATH  = "fetal_hybrid_best_ga_fixed.pth" 

DATA_DIR   = r"C:\Users\Asus\Desktop\Fetal_Hybrid_Net\data\feta_2.4"
TSV_FILE   = r"C:\Users\Asus\Desktop\Fetal_Hybrid_Net\data\feta_2.4\participants.tsv"
VAL_SPLIT  = 0.2

# FIX 1: Lower LR and more Epochs for stability
LR         = 5e-5   
EPOCHS     = 40     

class SubsetWithTransform(torch.utils.data.Dataset):
    def __init__(self, dataset, indices, transform):
        self.dataset = dataset
        self.indices = list(indices)
        self.transform = transform
    def __len__(self): return len(self.indices)
    def __getitem__(self, i):
        old_t = self.dataset.transform
        self.dataset.transform = self.transform
        item = self.dataset[self.indices[i]]
        self.dataset.transform = old_t
        return item

def main():
    print(f"[INFO] Using device: {DEVICE}")
    
    raw_sd = torch.load(CHECKPOINT, map_location=DEVICE)
    clean_sd = { (k[7:] if k.startswith("module.") else k): v for k, v in raw_sd.items() }

    model = HybridFetalNet(in_channels=1, num_classes=8)
    model.load_state_dict(clean_sd, strict=False)
    model.to(DEVICE)

    # Freeze Backbone
    for param in model.parameters():
        param.requires_grad = False
    for name, param in model.named_parameters():
        if "ga" in name.lower():
            param.requires_grad = True

    # Dataloaders
    full_ds = FeTADataset(data_dir=DATA_DIR, tsv_path=TSV_FILE, transform=None)
    n_val = max(1, int(len(full_ds) * VAL_SPLIT))
    train_indices, val_indices = random_split(
        range(len(full_ds)), [len(full_ds) - n_val, n_val],
        generator=torch.Generator().manual_seed(42)
    )
    train_ds = SubsetWithTransform(full_ds, train_indices, train_transforms)
    val_ds = SubsetWithTransform(full_ds, val_indices, val_transforms)
    
    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=0)

    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=1e-4)
    
    # FIX 3: ReduceLROnPlateau for smarter scheduling
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)
    loss_fn = nn.MSELoss()

    best_val_mae = float("inf")

    for epoch in range(1, EPOCHS + 1):
        model.train()
        train_maes = []
        for volume, _mask, ga_label in train_loader:
            volume, ga_label = volume.to(DEVICE), ga_label.float().to(DEVICE)
            
            optimizer.zero_grad()
            _, ga_out = model(volume)
            loss = loss_fn(ga_out.view(-1), ga_label.view(-1))
            loss.backward()

            # FIX 2: Gradient Clipping to prevent "bouncing"
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], max_norm=1.0)
            
            optimizer.step()
            train_maes.append((ga_out.detach().view(-1) - ga_label.view(-1)).abs().mean().item() * 40)

        model.eval()
        val_maes = []
        with torch.no_grad():
            for volume, _mask, ga_label in val_loader:
                volume, ga_label = volume.to(DEVICE), ga_label.float().to(DEVICE)
                _, ga_out = model(volume)
                val_maes.append((ga_out.view(-1) - ga_label.view(-1)).abs().mean().item() * 40)

        train_mae = sum(train_maes) / len(train_maes)
        val_mae = sum(val_maes) / len(val_maes)
        
        # FIX 3: Update scheduler based on Val MAE
        scheduler.step(val_mae)

        is_best = val_mae < best_val_mae
        if is_best:
            best_val_mae = val_mae
            torch.save(model.state_dict(), SAVE_PATH)

        # FIX 4: Correct LR printing logic
        current_lr = optimizer.param_groups[0]['lr']
        print(f"Ep {epoch:03d} | Train MAE {train_mae:.2f}w | Val MAE {val_mae:.2f}w | LR {current_lr:.2e}{' (↑ best)' if is_best else ''}")

    print(f"\nDone. Best val MAE: {best_val_mae:.2f} weeks saved to {SAVE_PATH}")

if __name__ == "__main__":
    main()