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

MODEL_PATH = "fetal_hybrid_best.pth"

# Class definitions
CLASS_LABELS = {
    1: "Extra-axial CSF",
    2: "Cortical Gray Matter",
    3: "White Matter",
    4: "Ventricles",
    5: "Cerebellum",
    6: "Deep Gray Matter",
    7: "Brainstem",
}

# Load model
try:
    from src.model import HybridFetalNet
    model = HybridFetalNet(in_channels=1, num_classes=8)
    if os.path.exists(MODEL_PATH):
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
        model.load_state_dict(state_dict, strict=False)
        print(f"[INFO] Weights loaded from '{MODEL_PATH}' (strict=False)")
    else:
        print(f"[WARNING] '{MODEL_PATH}' not found. Running with random weights.")
    model.to(DEVICE)
    model.eval()
except ImportError:
    print("[ERROR] Could not import HybridFetalNet from src.model.")
    print("        Make sure src/model.py exists and defines HybridFetalNet.")
    # Provide a dummy model so the UI still loads for development/testing
    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self._c = torch.nn.Conv3d(1, 8, 1)
            self._r = torch.nn.Linear(1, 1)
        def forward(self, x):
            mask = self._c(x)
            ga   = torch.sigmoid(self._r(torch.tensor([[0.7]])))
            return mask, ga
    model = _DummyModel().to(DEVICE)
    model.eval()
    print("[WARNING] Using dummy model for UI preview.")


# ==========================================
# 2. HELPER FUNCTIONS
# ==========================================

def preprocess_volume(nifti_path: str, target_size=(64, 64, 64)) -> torch.Tensor:
    """
    Loads a NIfTI (.nii / .nii.gz) file, applies Z-Score normalisation,
    resizes to target_size with trilinear interpolation, and returns a
    [1, 1, D, H, W] float32 tensor.
    """
    img    = nib.load(nifti_path)
    volume = img.get_fdata().astype(np.float32)

    # Z-Score Normalisation — CRITICAL: matches training pipeline
    mean   = np.mean(volume)
    std    = np.std(volume)
    volume = (volume - mean) / (std + 1e-8)

    # Build tensor and resize
    tensor_vol = torch.tensor(volume, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    tensor_vol = F.interpolate(
        tensor_vol,
        size=target_size,
        mode="trilinear",
        align_corners=False,
    )
    return tensor_vol  # shape: [1, 1, 64, 64, 64]


def render_slice(
    mri_volume: np.ndarray,
    mask_volume: np.ndarray,
    slice_idx: int,
) -> np.ndarray:
    """
    Renders one axial (Z-axis) slice of the MRI with the segmentation mask
    overlaid.  Returns an RGB numpy array suitable for gr.Image.

    Parameters
    ----------
    mri_volume  : ndarray [D, H, W]
    mask_volume : ndarray [D, H, W]  — integer class indices 0-7
    slice_idx   : int                 — index along the D (Z) axis
    """
    # Clamp slice index
    slice_idx = int(np.clip(slice_idx, 0, mri_volume.shape[0] - 1))

    mri_slice  = mri_volume[slice_idx]   # [H, W]
    mask_slice = mask_volume[slice_idx]  # [H, W]

    fig, ax = plt.subplots(figsize=(6, 6), dpi=120)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    # --- Base MRI ---
    ax.imshow(mri_slice, cmap="gray", origin="lower", aspect="equal")

    # --- Overlay: build RGBA from tab10 ---
    cmap_tab10 = plt.get_cmap("tab10")
    overlay    = np.zeros((*mask_slice.shape, 4), dtype=np.float32)

    for class_id in CLASS_LABELS:              # classes 1-7 only (skip background 0)
        colour_rgba            = np.array(cmap_tab10(class_id - 1))   # tab10 index 0-6
        region                 = mask_slice == class_id
        overlay[region, :3]    = colour_rgba[:3]
        overlay[region, 3]     = 0.55          # alpha

    ax.imshow(overlay, origin="lower", aspect="equal")

    # --- Legend ---
    legend_patches = [
        mpatches.Patch(
            facecolor=cmap_tab10(cid - 1),
            edgecolor="white",
            linewidth=0.4,
            label=f"{cid}: {label}",
        )
        for cid, label in CLASS_LABELS.items()
    ]
    ax.legend(
        handles=legend_patches,
        loc="lower right",
        fontsize=7,
        framealpha=0.65,
        facecolor="#0d1117",
        edgecolor="#444",
        labelcolor="white",
        borderpad=0.6,
        handlelength=1.2,
    )

    # --- Annotations ---
    ax.set_title(
        f"Axial Slice  Z = {slice_idx}",
        color="#c9d1d9",
        fontsize=10,
        pad=6,
        fontfamily="monospace",
    )
    ax.axis("off")
    plt.tight_layout(pad=0.5)

    # Render to numpy RGB
    fig.canvas.draw()
    buf        = fig.canvas.buffer_rgba()
    img_array  = np.asarray(buf)[..., :3]   # drop alpha channel
    plt.close(fig)
    return img_array


# ==========================================
# 3. INFERENCE PIPELINE
# ==========================================

def run_inference(nifti_file, real_age):
    """
    Full pipeline: load → preprocess → infer → decode.
    Returns (mri_vol, mask_vol, stats_text, initial_image, slider_update).
    The mri_vol and mask_vol are stored in gr.State to allow the slider
    to re-render slices WITHOUT triggering model inference again.
    """
    if nifti_file is None:
        return (
            None, None,
            "⚠️  Please upload a NIfTI (.nii.gz) file first.",
            None,
            gr.update(interactive=False),
        )

    try:
        file_path = nifti_file if isinstance(nifti_file, str) else nifti_file.name
        input_tensor = preprocess_volume(file_path).to(DEVICE)

        with torch.no_grad():
            mask_out, ga_out = model(input_tensor)

        # --- Decode segmentation ---
        # mask_out: [1, 8, D, H, W]  →  squeeze batch  →  argmax over classes
        predicted_mask = torch.argmax(mask_out.squeeze(0), dim=0).cpu().numpy()
        # shape: [D, H, W]

        # --- Decode GA regression ---
        guessed_age = float(ga_out.item()) * 40.0

        # --- DEBUG: verify classes found ---
        found_classes = np.unique(predicted_mask)
        print("\n--- AI DIAGNOSTICS ---")
        print(f"Classes found by AI : {found_classes}")
        print(f"Raw GA model output : {ga_out.item():.6f}")
        print(f"Predicted GA (weeks): {guessed_age:.2f}")
        print("----------------------\n")

        # --- Stats text ---
        if real_age and float(real_age) > 0:
            error       = abs(float(real_age) - guessed_age)
            stats_text  = (
                f"🧠  AI Predicted GA  : {guessed_age:.2f} weeks\n"
                f"📋  Real GA (input)  : {float(real_age):.2f} weeks\n"
                f"📏  Margin of Error  : {error:.2f} weeks"
            )
        else:
            stats_text = (
                f"🧠  AI Predicted GA  : {guessed_age:.2f} weeks\n"
                f"(Provide Real GA above to compute margin of error)"
            )

        # --- Extract 3-D volumes for State ---
        mri_volume = input_tensor.squeeze().cpu().numpy()   # [D, H, W]
        # mri_volume shape is (64, 64, 64); D = Z axis

        # Render middle slice
        mid_z         = mri_volume.shape[0] // 2
        initial_image = render_slice(mri_volume, predicted_mask, mid_z)

        slider_update = gr.update(
            value=mid_z,
            minimum=0,
            maximum=mri_volume.shape[0] - 1,
            step=1,
            interactive=True,
        )

        return mri_volume, predicted_mask, stats_text, initial_image, slider_update

    except Exception as exc:
        import traceback
        traceback.print_exc()
        return (
            None, None,
            f"❌  Error during inference:\n{str(exc)}",
            None,
            gr.update(interactive=False),
        )


def update_slice(mri_vol, mask_vol, slice_idx):
    """
    Called only when the slider moves.  Uses gr.State data — no model re-run.
    """
    if mri_vol is None or mask_vol is None:
        return None
    return render_slice(mri_vol, mask_vol, int(slice_idx))


# ==========================================
# 4. GRADIO UI
# ==========================================

_CSS = """
/* -------- global -------- */
body, .gradio-container {
    background: #0d1117 !important;
    color: #c9d1d9 !important;
    font-family: 'JetBrains Mono', 'Fira Code', monospace !important;
}

/* -------- header -------- */
#app-header {
    background: linear-gradient(135deg, #161b22 0%, #0d1117 60%);
    border-bottom: 1px solid #21262d;
    padding: 24px 32px 16px;
    margin-bottom: 8px;
}
#app-header h1 {
    font-size: 1.55rem;
    font-weight: 700;
    color: #58a6ff;
    letter-spacing: -0.5px;
    margin: 0 0 4px;
}
#app-header p {
    font-size: 0.78rem;
    color: #8b949e;
    margin: 0;
}

/* -------- panels -------- */
.panel-box {
    background: #161b22;
    border: 1px solid #21262d;
    border-radius: 10px;
    padding: 18px 20px;
}

/* -------- buttons -------- */
#run-btn {
    background: linear-gradient(90deg, #1f6feb 0%, #388bfd 100%) !important;
    color: #ffffff !important;
    font-weight: 700 !important;
    font-size: 0.9rem !important;
    border: none !important;
    border-radius: 8px !important;
    height: 44px !important;
    letter-spacing: 0.5px;
    transition: opacity .15s ease;
}
#run-btn:hover { opacity: 0.88; }

/* -------- textbox -------- */
#stats-box textarea {
    background: #0d1117 !important;
    color: #7ee787 !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.85rem !important;
    border: 1px solid #21262d !important;
    border-radius: 8px !important;
}

/* -------- image -------- */
#mri-viewer img {
    border-radius: 8px;
    border: 1px solid #21262d;
}

/* -------- slider -------- */
#slice-slider input[type=range] {
    accent-color: #388bfd;
}

/* -------- upload -------- */
#nifti-upload {
    border: 1.5px dashed #21262d !important;
    border-radius: 10px !important;
    background: #0d1117 !important;
}

/* -------- labels -------- */
label span { color: #8b949e !important; font-size: 0.78rem !important; }
"""

with gr.Blocks(css=_CSS, title="FetalNet · 3D Brain MRI Analysis") as demo:

    # ---- State: store 3-D arrays between Run and Slider ----
    state_mri  = gr.State(value=None)   # numpy [D, H, W]
    state_mask = gr.State(value=None)   # numpy [D, H, W]

    # ---- Header ----
    gr.HTML("""
    <div id="app-header">
      <h1>🧠 FetalNet — Multi-Task 3D Fetal Brain MRI</h1>
      <p>HybridFetalNet · 8-class Tissue Segmentation · Gestational Age Regression · T2w NIfTI</p>
    </div>
    """)

    with gr.Row(equal_height=False):

        # ==================== LEFT COLUMN ====================
        with gr.Column(scale=1, min_width=300):
            gr.HTML('<div class="panel-box">')

            nifti_upload = gr.File(
                label="Upload NIfTI File (.nii.gz)",
                file_types=[".nii", ".nii.gz", ".gz"],
                elem_id="nifti-upload",
            )

            real_age_input = gr.Number(
                label="Real Gestational Age (weeks)  — optional",
                value=None,
                minimum=0,
                maximum=45,
                precision=2,
            )

            run_button = gr.Button(
                "▶  Run Inference",
                elem_id="run-btn",
                variant="primary",
            )

            stats_output = gr.Textbox(
                label="Prediction Results",
                lines=4,
                interactive=False,
                placeholder="Results will appear here after inference…",
                elem_id="stats-box",
            )

            gr.HTML('</div>')

        # ==================== RIGHT COLUMN ===================
        with gr.Column(scale=2, min_width=480):
            gr.HTML('<div class="panel-box">')

            mri_image = gr.Image(
                label="MRI + Segmentation Overlay",
                type="numpy",
                elem_id="mri-viewer",
                height=480,
            )

            slice_slider = gr.Slider(
                label="Axial Slice  (Z-axis)",
                minimum=0,
                maximum=63,
                value=32,
                step=1,
                interactive=False,
                elem_id="slice-slider",
            )

            gr.HTML('</div>')

    # ==================== LEGEND ROW =========================
    gr.HTML("""
    <div style="
        margin-top:12px; padding:12px 20px;
        background:#161b22; border:1px solid #21262d; border-radius:10px;
        display:flex; flex-wrap:wrap; gap:10px; align-items:center;
    ">
      <span style="color:#8b949e;font-size:.75rem;font-family:monospace;margin-right:4px;">TISSUE KEY:</span>
      <span style="background:#1f77b4;color:#fff;font-size:.72rem;padding:2px 8px;border-radius:4px;">1 Extra-axial CSF</span>
      <span style="background:#ff7f0e;color:#fff;font-size:.72rem;padding:2px 8px;border-radius:4px;">2 Cortical Gray Matter</span>
      <span style="background:#2ca02c;color:#fff;font-size:.72rem;padding:2px 8px;border-radius:4px;">3 White Matter</span>
      <span style="background:#d62728;color:#fff;font-size:.72rem;padding:2px 8px;border-radius:4px;">4 Ventricles</span>
      <span style="background:#9467bd;color:#fff;font-size:.72rem;padding:2px 8px;border-radius:4px;">5 Cerebellum</span>
      <span style="background:#8c564b;color:#fff;font-size:.72rem;padding:2px 8px;border-radius:4px;">6 Deep Gray Matter</span>
      <span style="background:#e377c2;color:#fff;font-size:.72rem;padding:2px 8px;border-radius:4px;">7 Brainstem</span>
    </div>
    """)

    # ==================== WIRING =============================

    # Run button → full inference
    run_button.click(
        fn=run_inference,
        inputs=[nifti_upload, real_age_input],
        outputs=[state_mri, state_mask, stats_output, mri_image, slice_slider],
    )

    # Slider → render only (no model call)
    slice_slider.change(
        fn=update_slice,
        inputs=[state_mri, state_mask, slice_slider],
        outputs=[mri_image],
    )


# ==========================================
# 5. LAUNCH
# ==========================================

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        show_error=True,
        share=False,
    )