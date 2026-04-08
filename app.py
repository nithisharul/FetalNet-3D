# ==========================================
# app.py — Multi-Task 3D Fetal Brain MRI
# Segmentation + Gestational Age Regression
# ==========================================

import os
import sys
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import nibabel as nib
import torch
import torch.nn.functional as F
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import gradio as gr


# ==========================================
# 1. DEVICE & MODEL SETUP
# ==========================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[INFO] Using device: {DEVICE}")

MODEL_PATH = "fetal_hybrid_best_ga_fixed.pth"

CLASS_LABELS = {
    1: "Extra-axial CSF",
    2: "Cortical Gray Matter",
    3: "White Matter",
    4: "Ventricles",
    5: "Cerebellum",
    6: "Deep Gray Matter",
    7: "Brainstem",
}

try:
    from src.model import HybridFetalNet
    model = HybridFetalNet(in_channels=1, num_classes=8)
    if os.path.exists(MODEL_PATH):
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict, strict=False)
        print(f"[INFO] Weights loaded from '{MODEL_PATH}'")
    else:
        print(f"[WARNING] '{MODEL_PATH}' not found.")
    model.to(DEVICE)
    model.eval()
except Exception as e:
    print(f"[ERROR] Model loading failed: {e}")

# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def preprocess_volume(nifti_path: str, target_size=(64, 64, 64)) -> torch.Tensor:
    """
    Standardizes physical spacing, crops foreground, and normalizes.
    This fixes the 'Large Brain' bias causing the 9-week error.
    """
    img = nib.load(nifti_path)
    volume = img.get_fdata().astype(np.float32)
    
    # 1. PHYSICAL SPACING FIX (Critical for GA accuracy)
    # Ensures 1 pixel = 1 millimeter regardless of input resolution
    zoom = img.header.get_zooms()[:3]
    if not np.allclose(zoom, (1.0, 1.0, 1.0), atol=0.05):
        new_shape = tuple(max(1, int(s * z)) for s, z in zip(volume.shape, zoom))
        vol_t = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0)
        volume = F.interpolate(vol_t, size=new_shape, mode="trilinear").numpy()[0, 0]

    # 2. FOREGROUND CROPPING (Match Training)
    mask = volume > np.mean(volume)
    coords = np.array(np.nonzero(mask))
    if coords.size > 0:
        min_c, max_c = coords.min(axis=1), coords.max(axis=1)
        volume = volume[min_c[0]:max_c[0], min_c[1]:max_c[1], min_c[2]:max_c[2]]

    # 3. Z-SCORE NORMALIZATION
    volume = (volume - np.mean(volume)) / (np.std(volume) + 1e-8)

    # 4. FINAL RESIZE
    final_tensor = torch.from_numpy(volume).unsqueeze(0).unsqueeze(0)
    final_tensor = F.interpolate(final_tensor, size=target_size, mode="trilinear")
    
    return final_tensor

def render_slice(mri_volume, mask_volume, slice_idx):
    slice_idx = int(np.clip(slice_idx, 0, mri_volume.shape[0] - 1))
    mri_slice = mri_volume[slice_idx]
    mask_slice = mask_volume[slice_idx]

    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")
    ax.imshow(mri_slice, cmap="gray", origin="lower", aspect="equal")

    cmap_tab10 = plt.get_cmap("tab10")
    overlay = np.zeros((*mask_slice.shape, 4), dtype=np.float32)
    for class_id in CLASS_LABELS:
        colour_rgba = np.array(cmap_tab10(class_id - 1))
        region = mask_slice == class_id
        overlay[region, :3] = colour_rgba[:3]
        overlay[region, 3] = 0.55
    ax.imshow(overlay, origin="lower", aspect="equal")

    legend_patches = [
        mpatches.Patch(facecolor=cmap_tab10(cid - 1), label=f"{cid}: {label}")
        for cid, label in CLASS_LABELS.items()
    ]
    ax.legend(handles=legend_patches, loc="lower right", fontsize=7, facecolor="#0d1117", labelcolor="white")
    ax.axis("off")
    plt.tight_layout(pad=0.5)
    
    fig.canvas.draw()
    buf = fig.canvas.buffer_rgba()
    img_array = np.asarray(buf)[..., :3]
    plt.close(fig)
    return img_array

# ==========================================
# 3. INFERENCE PIPELINE
# ==========================================

def run_inference(nifti_file, real_age):
    if nifti_file is None:
        return (None, None, "⚠️ Please upload a NIfTI file.", None, gr.update(interactive=False))

    try:
        input_tensor = preprocess_volume(nifti_file).to(DEVICE)
        with torch.no_grad():
            mask_out, ga_out = model(input_tensor)

        predicted_mask = torch.argmax(mask_out.squeeze(0), dim=0).cpu().numpy()
        guessed_age = float(ga_out.item()) * 40.0

        if real_age and float(real_age) > 0:
            error = abs(float(real_age) - guessed_age)
            stats = f"🧠 AI Predicted GA : {guessed_age:.2f} weeks\n📋 Real GA : {float(real_age):.2f} weeks\n📏 Error : {error:.2f} weeks"
        else:
            stats = f"🧠 AI Predicted GA : {guessed_age:.2f} weeks"

        mri_volume = input_tensor.squeeze().cpu().numpy()
        mid_z = mri_volume.shape[0] // 2
        initial_image = render_slice(mri_volume, predicted_mask, mid_z)
        
        return mri_volume, predicted_mask, stats, initial_image, gr.update(value=mid_z, maximum=mri_volume.shape[0]-1, interactive=True)

    except Exception as exc:
        return (None, None, f"❌ Error: {str(exc)}", None, gr.update(interactive=False))

def update_slice(mri_vol, mask_vol, slice_idx):
    if mri_vol is None or mask_vol is None: return None
    return render_slice(mri_vol, mask_vol, int(slice_idx))

# ==========================================
# 4. GRADIO UI
# ==========================================

_CSS = "body, .gradio-container { background: #0d1117 !important; color: #c9d1d9 !important; font-family: monospace !important; }"

with gr.Blocks(css=_CSS, title="FetalNet · 3D Analysis") as demo:
    state_mri, state_mask = gr.State(None), gr.State(None)

    gr.HTML("<h1 style='color:#58a6ff; margin:20px;'>🧠 FetalNet — Multi-Task 3D Analysis</h1>")

    with gr.Row():
        with gr.Column(scale=1):
            nifti_upload = gr.File(label="Upload NIfTI (.nii.gz)", file_types=[".nii", ".gz", ".nii.gz"], type="filepath")
            real_age_input = gr.Number(label="Real GA (weeks)", value=None)
            run_button = gr.Button("▶ Run Inference", variant="primary")
            stats_output = gr.Textbox(label="Results", lines=4, interactive=False)
        
        with gr.Column(scale=2):
            mri_image = gr.Image(label="Visualization", type="numpy", height=480)
            slice_slider = gr.Slider(label="Axial Slice", minimum=0, maximum=63, value=32, step=1, interactive=False)

    run_button.click(run_inference, [nifti_upload, real_age_input], [state_mri, state_mask, stats_output, mri_image, slice_slider])
    slice_slider.change(update_slice, [state_mri, state_mask, slice_slider], [mri_image])

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7861, show_error=True)