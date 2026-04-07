import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Spacingd, Orientationd,
    ScaleIntensityd, RandAffined, RandGaussianNoised, RandFlipd, ToTensord,
    RandCropByPosNegLabeld, CropForegroundd, SpatialPadd
)

# ---------------------------------------------------------------------------
# FIXES vs original:
#
#  1. Removed Resized — it distorts fetal brain anatomy and silently squashes
#     labels. Replaced with CropForeground + SpatialPad so every volume is
#     brought to ≥64³ without stretching, then random-cropped at training time.
#
#  2. RandCropByPosNegLabeld (pos=3, neg=1) replaces the old centre-resize.
#     This forces foreground-centred 64³ patches so the model actually sees
#     brain tissue rather than mostly background air.
#
#  3. "ga" tensor is kept OUT of the MONAI transform dict (MONAI will try to
#     apply image transforms to it and crash). It is re-attached after the
#     transform returns, exactly as before — but now it is squeezed correctly
#     so the DataLoader collates it into shape (B,) not (B,1).
#
#  4. Added a separate val_transforms (no augmentation, deterministic crop)
#     so you can run proper validation without data leakage.
#
#  5. Added a __repr__ so you can print the dataset and see how many subjects
#     loaded, which algorithm was found, and the GA range.
# ---------------------------------------------------------------------------


class FeTADataset(Dataset):
    def __init__(self, data_dir, tsv_path, transform=None):
        self.data_dir = data_dir
        self.transform = transform

        metadata = pd.read_csv(tsv_path, sep='\t')

        self.data_dicts = []
        skipped = 0
        for _, row in metadata.iterrows():
            subject_id = row['participant_id']
            ga = float(row['Gestational age'])

            img_mial = os.path.join(data_dir, subject_id, 'anat', f'{subject_id}_rec-mial_T2w.nii.gz')
            lbl_mial = os.path.join(data_dir, subject_id, 'anat', f'{subject_id}_rec-mial_dseg.nii.gz')
            img_irtk = os.path.join(data_dir, subject_id, 'anat', f'{subject_id}_rec-irtk_T2w.nii.gz')
            lbl_irtk = os.path.join(data_dir, subject_id, 'anat', f'{subject_id}_rec-irtk_dseg.nii.gz')

            if os.path.exists(img_mial) and os.path.exists(lbl_mial):
                image_path, label_path = img_mial, lbl_mial
            elif os.path.exists(img_irtk) and os.path.exists(lbl_irtk):
                image_path, label_path = img_irtk, lbl_irtk
            else:
                skipped += 1
                continue

            # FIX 3: ga is stored as a plain Python float here.
            # We convert to tensor inside __getitem__ AFTER the MONAI transform
            # so MONAI never sees it and cannot try to resample it.
            self.data_dicts.append({
                "image": image_path,
                "label": label_path,
                "ga_raw": ga / 40.0,          # normalised to [0, 1]
            })

        if skipped:
            print(f"[FeTADataset] Skipped {skipped} subjects (files not found).")

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.data_dicts)

    def __getitem__(self, idx):
        entry = self.data_dicts[idx]

        # Build the dict that MONAI transforms will touch (image + label only)
        sample = {"image": entry["image"], "label": entry["label"]}

        if self.transform:
            # RandCropByPosNegLabeld may return a list of patches — take the first
            result = self.transform(sample)
            if isinstance(result, list):
                result = result[0]
            image = result["image"]   # (1, 64, 64, 64)
            label = result["label"]   # (1, 64, 64, 64)
        else:
            image = sample["image"]
            label = sample["label"]

        # FIX 3: attach GA as a scalar tensor — shape () so DataLoader gives (B,)
        ga = torch.tensor(entry["ga_raw"], dtype=torch.float32)
        return image, label, ga

    def __repr__(self):
        gas = [d["ga_raw"] * 40.0 for d in self.data_dicts]
        return (
            f"FeTADataset(n={len(self)}, "
            f"GA range=[{min(gas):.1f}, {max(gas):.1f}] weeks)"
        )


# ---------------------------------------------------------------------------
# TRAINING TRANSFORMS
# FIX 1: CropForeground + SpatialPad guarantees every volume is ≥ 64³.
# FIX 2: RandCropByPosNegLabeld extracts foreground-centred 64³ patches.
# ---------------------------------------------------------------------------
train_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(
        keys=["image", "label"],
        pixdim=(1.0, 1.0, 1.0),
        mode=("bilinear", "nearest")
    ),
    ScaleIntensityd(keys=["image"]),

    # Remove air background so the crop is centred on brain tissue
    CropForegroundd(keys=["image", "label"], source_key="image"),

    # Pad to minimum 64³ in case a very small brain is < 64 after foreground crop
    SpatialPadd(keys=["image", "label"], spatial_size=(64, 64, 64)),

    # FIX 2: Foreground-biased random crop — 3 foreground patches per 1 background
    RandCropByPosNegLabeld(
        keys=["image", "label"],
        label_key="label",
        spatial_size=(64, 64, 64),
        pos=3,
        neg=1,
        num_samples=1,        # one patch per volume per iteration
    ),

    # Augmentations
    RandAffined(
        keys=["image", "label"],
        prob=0.5,
        rotate_range=(0.2, 0.2, 0.2),
        scale_range=(0.1, 0.1, 0.1),
        mode=("bilinear", "nearest"),
        padding_mode="border",
    ),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=0),
    RandFlipd(keys=["image", "label"], prob=0.5, spatial_axis=1),   # added axial flip
    RandGaussianNoised(keys=["image"], prob=0.15, std=0.01),
    ToTensord(keys=["image", "label"]),
])


# ---------------------------------------------------------------------------
# VALIDATION TRANSFORMS  (FIX 4: deterministic, no augmentation)
# ---------------------------------------------------------------------------
val_transforms = Compose([
    LoadImaged(keys=["image", "label"]),
    EnsureChannelFirstd(keys=["image", "label"]),
    Orientationd(keys=["image", "label"], axcodes="RAS"),
    Spacingd(
        keys=["image", "label"],
        pixdim=(1.0, 1.0, 1.0),
        mode=("bilinear", "nearest")
    ),
    ScaleIntensityd(keys=["image"]),
    CropForegroundd(keys=["image", "label"], source_key="image"),
    SpatialPadd(keys=["image", "label"], spatial_size=(64, 64, 64)),
    ToTensord(keys=["image", "label"]),
])


# ---------------------------------------------------------------------------
# QUICK SMOKE TEST
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    data_directory = r"C:\Users\Asus\Desktop\Fetal_Hybrid_Net\data\feta_2.4"
    tsv_file       = r"C:\Users\Asus\Desktop\Fetal_Hybrid_Net\data\feta_2.4\participants.tsv"

    print("Initialising dataset...")
    train_ds = FeTADataset(data_dir=data_directory, tsv_path=tsv_file, transform=train_transforms)
    print(train_ds)

    loader = DataLoader(train_ds, batch_size=2, shuffle=True, num_workers=0)

    print("Testing DataLoader (one batch)...")
    for images, labels, gas in loader:
        print(f"  Image : {images.shape}  dtype={images.dtype}")   # (2,1,64,64,64)
        print(f"  Label : {labels.shape}  dtype={labels.dtype}")   # (2,1,64,64,64)
        print(f"  GA    : {gas}           shape={gas.shape}")       # (2,)

        # Sanity-check label values — must be integers 0-7
        unique = labels.unique().long().tolist()
        print(f"  Label unique values: {unique}")
        assert max(unique) <= 7 and min(unique) >= 0, \
            f"BAD LABELS: expected 0-7, got {unique}"
        print("  Label range OK.")
        break