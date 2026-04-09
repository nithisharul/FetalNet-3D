import os
import warnings
warnings.filterwarnings("ignore")
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import gradio as gr
from monai.transforms import (
    Compose, LoadImaged, EnsureChannelFirstd, Spacingd,
    Orientationd, NormalizeIntensityd, CropForegroundd, Resized
)
import scipy.ndimage as ndimage

# ── Device ────────────────────────────────────────────────────────────────────
DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "fetal_hybrid_dual_stream.pth"
CLASS_LABELS = {
    1: "Extra-axial CSF",   2: "Cortical Gray Matter",
    3: "White Matter",      4: "Ventricles",
    5: "Cerebellum",        6: "Deep Gray Matter",
    7: "Brainstem",
}
print(f"[INFO] Device: {DEVICE}")

# ── Model ─────────────────────────────────────────────────────────────────────
try:
    from src.model import HybridFetalNet
    model = HybridFetalNet(in_channels=1, num_classes=8)
    if os.path.exists(MODEL_PATH):
        raw_sd   = torch.load(MODEL_PATH, map_location=DEVICE)
        clean_sd = {(k[7:] if k.startswith("module.") else k): v
                    for k, v in raw_sd.items()}
        missing, unexpected = model.load_state_dict(clean_sd, strict=False)
        print(f"[INFO] Loaded '{MODEL_PATH}' — missing: {len(missing)}, unexpected: {len(unexpected)}")
    else:
        print(f"[WARNING] '{MODEL_PATH}' not found.")
    model.to(DEVICE).eval()
    print(f"[INFO] Model ready on {DEVICE}")
except Exception as exc:
    print(f"[ERROR] Model load failed: {exc}")
    model = None

# ── Preprocessing ──────────────────────────────────────────────────────────────
_app_transforms = Compose([
    LoadImaged(keys=["image"]),
    EnsureChannelFirstd(keys=["image"]),
    Orientationd(keys=["image"], axcodes="RAS"),
    Spacingd(keys=["image"], pixdim=(1.0, 1.0, 1.0), mode=("bilinear",)),
    NormalizeIntensityd(keys=["image"], nonzero=True),
    CropForegroundd(keys=["image"], source_key="image"),
    Resized(keys=["image"], spatial_size=(96, 96, 96), mode="trilinear"),
])

def preprocess_volume(nifti_path: str):
    full_vol = _app_transforms({"image": nifti_path})["image"].unsqueeze(0).to(DEVICE)
    global_32 = F.interpolate(
        full_vol, size=(32, 32, 32), mode="trilinear", align_corners=False
    )
    return full_vol, global_32

# ── Morphological Bouncer (The Ultimate Hackathon Fix) ────────────────────────
def morphological_cleanup(pred_seg: np.ndarray, target_classes=[5, 7], thickness=2) -> np.ndarray:
    """
    Destroys thin hallucinated boundaries while preserving solid anatomical blobs.
    Binary Opening erodes the mask by `thickness`, destroying any structure
    thinner than that. It then dilates the surviving solid cores back to their 
    original size.
    """
    cleaned = pred_seg.copy()
    
    for cls in target_classes:
        class_mask = (cleaned == cls)
        if not np.any(class_mask):
            continue
            
        # Opening: Erode away the thin skin, then dilate the solid chunks back
        solid_structure = ndimage.binary_opening(class_mask, iterations=thickness)
        
        # The fake halo is whatever was destroyed by the opening
        fake_halo = class_mask & ~solid_structure
        
        # Wipe the fake halo from the segmentation
        cleaned[fake_halo] = 0
        
    return cleaned

# ── Visualization ─────────────────────────────────────────────────────────────
def render_slice(mri_volume: np.ndarray, mask_volume: np.ndarray, slice_idx: int):
    slice_idx  = int(np.clip(slice_idx, 0, mri_volume.shape[0] - 1))
    mri_slice  = mri_volume[slice_idx]
    mask_slice = mask_volume[slice_idx]

    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    ax.imshow(mri_slice, cmap="gray", origin="lower", aspect="equal")

    cmap_tab10 = plt.get_cmap("tab10")
    overlay    = np.zeros((*mask_slice.shape, 4), dtype=np.float32)
    for cid in CLASS_LABELS:
        region              = mask_slice == cid
        overlay[region, :3] = np.array(cmap_tab10(cid - 1))[:3]
        overlay[region, 3]  = 0.55
    ax.imshow(overlay, origin="lower", aspect="equal")

    ax.legend(
        handles=[
            mpatches.Patch(facecolor=cmap_tab10(cid - 1), edgecolor="white",
                           linewidth=0.4, label=f"{cid}: {label}")
            for cid, label in CLASS_LABELS.items()
        ],
        loc="lower right", fontsize=7, framealpha=0.65,
        facecolor="#0d1117", edgecolor="#444", labelcolor="white",
    )
    ax.set_title(f"Axial Slice  Z = {slice_idx}",
                 color="#c9d1d9", fontsize=10, pad=6, fontfamily="monospace")
    ax.axis("off")
    plt.tight_layout(pad=0.5)
    fig.canvas.draw()
    img_array = np.asarray(fig.canvas.buffer_rgba())[..., :3]
    plt.close(fig)
    return img_array

# ── Inference ─────────────────────────────────────────────────────────────────
def run_inference(nifti_file, real_age):
    if nifti_file is None:
        return None, None, "⚠️  Upload a NIfTI file first.", None, gr.update(interactive=False)
    if model is None:
        return None, None, "❌  Model failed to load — check terminal.", None, gr.update(interactive=False)
    try:
        file_path           = nifti_file if isinstance(nifti_file, str) else nifti_file.name
        full_vol, global_32 = preprocess_volume(file_path)

        with torch.no_grad():
            mask_logits, ga1 = model(full_vol, global_32)
            _, ga2 = model(torch.flip(full_vol, [2]), torch.flip(global_32, [2]))
            _, ga3 = model(torch.flip(full_vol, [3]), torch.flip(global_32, [3]))
            _, ga4 = model(torch.flip(full_vol, [2, 3]), torch.flip(global_32, [2, 3]))
            ga_avg = (ga1 + ga2 + ga3 + ga4) / 4.0

        pred_mask   = torch.argmax(mask_logits.squeeze(0), dim=0).cpu().numpy()
        guessed_age = ga_avg.item() * 40.0
        mri_np      = full_vol.squeeze().cpu().numpy()

        # ── STEP 1: MORPHOLOGICAL CLEANUP ────────────────────────────────────
        # Eliminates thin hallucinated skins of Cerebellum (5) and Brainstem (7)
        # without requiring coordinate "safe zones".
        pred_mask = morphological_cleanup(pred_mask, target_classes=[5, 7], thickness=2)

        # ── STEP 2: LCC CLEANUP ──────────────────────────────────────────────
        # Drops any leftover floating detached background noise.
        brain_binary = np.abs(mri_np) > 1e-4
        labeled, num_features = ndimage.label(brain_binary)
        if num_features > 0:
            sizes     = ndimage.sum(brain_binary, labeled, range(1, num_features + 1))
            main_blob = labeled == (np.argmax(sizes) + 1)
            main_blob = ndimage.binary_fill_holes(main_blob)
            pred_mask[~main_blob] = 0
        # ─────────────────────────────────────────────────────────────────────

        mid_z = mri_np.shape[0] // 2

        if real_age and float(real_age) > 0:
            error     = abs(float(real_age) - guessed_age)
            stats_txt = (f"🧠  AI Predicted GA  : {guessed_age:.2f} weeks\n"
                         f"📋  Real GA (input)  : {float(real_age):.2f} weeks\n"
                         f"📏  Margin of Error  : {error:.2f} weeks")
        else:
            stats_txt = f"🧠  AI Predicted GA  : {guessed_age:.2f} weeks"

        return (mri_np, pred_mask, stats_txt,
                render_slice(mri_np, pred_mask, mid_z),
                gr.update(value=mid_z, minimum=0,
                          maximum=mri_np.shape[0] - 1, step=1, interactive=True))

    except Exception as exc:
        import traceback; traceback.print_exc()
        return None, None, f"❌  Error: {str(exc)}", None, gr.update(interactive=False)

def update_slice(mri_vol, mask_vol, slice_idx):
    if mri_vol is None or mask_vol is None:
        return None
    return render_slice(mri_vol, mask_vol, int(slice_idx))

# ── UI ────────────────────────────────────────────────────────────────────────
_CSS = """
body, .gradio-container {
    background: #0d1117 !important; color: #c9d1d9 !important;
    font-family: 'JetBrains Mono', monospace !important;
}
#run-btn {
    background: linear-gradient(90deg,#1f6feb,#388bfd) !important;
    color: #fff !important; font-weight: 700 !important;
    border: none !important; border-radius: 8px !important; height: 44px !important;
}
#stats-box textarea {
    background: #0d1117 !important; color: #7ee787 !important;
    font-family: monospace !important; border: 1px solid #21262d !important;
    border-radius: 8px !important;
}
"""

with gr.Blocks(css=_CSS, title="FetalNet-3D") as demo:
    gr.HTML("""
    <div style="background:linear-gradient(135deg,#161b22,#0d1117);
                border-bottom:1px solid #21262d;padding:18px 24px 12px;">
      <h1 style="color:#58a6ff;font-size:1.4rem;font-weight:700;margin:0 0 4px;">
        🧠 FetalNet-3D — Dual-Stream Fetal Brain Analysis</h1>
      <p style="color:#8b949e;font-size:.75rem;margin:0;">
        96³ · Morphological Filtering + LCC Cleanup</p>
    </div>""")

    state_mri  = gr.State(value=None)
    state_mask = gr.State(value=None)

    with gr.Row(equal_height=False):
        with gr.Column(scale=1, min_width=280):
            file_in = gr.File(label="Upload NIfTI (.nii.gz)", file_types=[".nii", ".gz"])
            age_in  = gr.Number(label="Real GA (weeks) — optional", value=None, minimum=0, maximum=45, precision=2)
            btn     = gr.Button("▶  Run Inference", elem_id="run-btn", variant="primary")
            stats   = gr.Textbox(label="Prediction Results", lines=4, interactive=False, elem_id="stats-box")

        with gr.Column(scale=2, min_width=460):
            view   = gr.Image(label="96³ Native Resolution Reconstruction", type="numpy", height=500)
            slider = gr.Slider(0, 95, value=48, step=1, label="Axial Slice Explorer (Z-axis)", interactive=False)

    btn.click(run_inference, [file_in, age_in], [state_mri, state_mask, stats, view, slider])
    slider.change(update_slice, [state_mri, state_mask, slider], view)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861, show_error=True, share=False)