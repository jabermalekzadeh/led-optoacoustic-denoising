from pathlib import Path
import argparse

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
from PIL import Image
from scipy.ndimage import gaussian_filter

from model import ResidualSEUNet

CHECKPOINT_PATH = Path(__file__).resolve().parent / "weights" / "v2a.pth"
SAVE_DIR = Path("results")


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


# ============================================================
# Image utilities
# ============================================================

def load_gray_image(path):
    """Load a 2D NumPy array or convert an image file to grayscale."""
    path = Path(path)
    if path.suffix.lower() == ".npy":
        image = np.load(path, allow_pickle=False)
        if image.ndim != 2 or image.size == 0:
            raise ValueError(f"Expected a non-empty 2D NumPy image: {path}")
        return image.astype(np.float32)

    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.float32) / 255.0


def save_gray_image(path, arr):
    """
    Saves a [0, 1] numpy image as PNG.
    """
    arr = np.clip(arr, 0.0, 1.0)
    arr_uint8 = (arr * 255.0).round().astype(np.uint8)
    Image.fromarray(arr_uint8).save(path)


def estimate_background_stats(a_np, sigma=25):
    """
    Estimate bg_mean and bg_std from a single arbitrary image.

    The bundled demos supply background maps from simulated background frames.
    """
    bg_mean = gaussian_filter(a_np, sigma=sigma)

    mean_sq = gaussian_filter(a_np ** 2, sigma=sigma)
    variance = np.maximum(mean_sq - bg_mean ** 2, 0.0)
    bg_std = np.sqrt(variance)

    return bg_mean.astype(np.float32), bg_std.astype(np.float32)


def load_inference_channels(path, bg_sigma):
    if Path(path).suffix.lower() != ".npz":
        noisy = load_gray_image(path)
        return noisy, *estimate_background_stats(noisy, sigma=bg_sigma)

    keys = ("noisy", "bg_mean", "bg_std")
    with np.load(path, allow_pickle=False) as sample:
        if not all(key in sample.files for key in keys):
            raise ValueError(f"Expected noisy, bg_mean, and bg_std arrays in {path}")
        noisy, bg_mean, bg_std = (sample[key].astype(np.float32) for key in keys)

    if noisy.ndim != 2 or not noisy.size or noisy.shape != bg_mean.shape or noisy.shape != bg_std.shape:
        raise ValueError(f"Expected three non-empty 2D arrays of the same shape in {path}")
    return noisy, bg_mean, bg_std


def to_4d_tensor(img_np, device):
    """
    Converts H x W numpy image to 1 x 1 x H x W tensor.
    """
    return torch.from_numpy(img_np).float().unsqueeze(0).unsqueeze(0).to(device)


def pad_to_multiple(x, multiple=16):
    """
    Pads tensor so height and width are divisible by `multiple`.
    This helps avoid UNet size mismatch errors for random image sizes.
    """
    _, _, h, w = x.shape

    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple

    pad_top = 0
    pad_bottom = pad_h
    pad_left = 0
    pad_right = pad_w

    x_padded = F.pad(
        x,
        pad=(pad_left, pad_right, pad_top, pad_bottom),
        mode="replicate",
    )

    return x_padded, h, w


def crop_to_original(x, h, w):
    return x[..., :h, :w]


def tensor_to_np(t):
    """
    Converts 1 x 1 x H x W or 1 x H x W tensor to H x W numpy.
    """
    t = t.detach().cpu()

    if t.ndim == 4:
        t = t[0, 0]
    elif t.ndim == 3:
        t = t[0]

    return t.numpy().astype(np.float32)


# ============================================================
# Model loading
# ============================================================

def load_model(device):
    model = ResidualSEUNet().to(device)
    weights = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=True)
    model.load_state_dict(weights)
    model.eval()
    print("Loaded checkpoint:", CHECKPOINT_PATH)

    return model


# ============================================================
# Single image inference
# ============================================================

@torch.no_grad()
def run_single_image(image_path, bg_sigma=25, show=True, comparison_path=None):
    device = get_device()
    print("Using device:", device)

    a_np, bg_mean_np, bg_std_np = load_inference_channels(image_path, bg_sigma)
    model = load_model(device)

    # Convert to tensors
    a = to_4d_tensor(a_np, device)
    bg_mean = to_4d_tensor(bg_mean_np, device)
    bg_std = to_4d_tensor(bg_std_np, device)

    # The model was trained with 3 input channels.
    # Assumption: x = [A, bg_mean, bg_std]
    x = torch.cat([a, bg_mean, bg_std], dim=1)

    # Pad for arbitrary image sizes
    x_padded, h, w = pad_to_multiple(x, multiple=16)

    # Model output
    residual_padded = model(x_padded)

    # Denoised image
    denoised_padded = x_padded[:, :1] - residual_padded

    # Crop back to original size
    residual = crop_to_original(residual_padded, h, w)
    denoised = crop_to_original(denoised_padded, h, w)

    # Convert to numpy
    residual_np = tensor_to_np(residual)
    denoised_np = np.clip(tensor_to_np(denoised), 0.0, 1.0)


    # Save results
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    image_stem = Path(image_path).stem

    denoised_path = SAVE_DIR / f"{image_stem}_denoised.png"
    residual_npy_path = SAVE_DIR / f"{image_stem}_model_output_residual.npy"
    residual_preview_path = SAVE_DIR / f"{image_stem}_model_output_residual_preview.png"

    save_gray_image(denoised_path, denoised_np)

    # Save raw model output as .npy because residual can contain negative values
    np.save(residual_npy_path, residual_np)

    # Save residual preview as visible PNG
    r_abs = np.percentile(np.abs(residual_np), 99)
    r_abs = max(r_abs, 1e-6)
    residual_preview = (np.clip(residual_np, -r_abs, r_abs) + r_abs) / (2 * r_abs)
    save_gray_image(residual_preview_path, residual_preview)

    print("Saved denoised image to:", denoised_path)
    print("Saved raw model output residual to:", residual_npy_path)
    print("Saved residual preview to:", residual_preview_path)

    if comparison_path is not None:
        fig, axes = plt.subplots(1, 2, figsize=(7, 3.8), layout="constrained")
        axes[0].imshow(a_np, cmap="gray", vmin=0, vmax=1)
        axes[0].set_title("Noisy input")
        denoised_image = axes[1].imshow(denoised_np, cmap="gray", vmin=0, vmax=1)
        axes[1].set_title("Denoised output")
        for ax in axes:
            ax.set_axis_off()
        fig.colorbar(denoised_image, ax=axes, label="Normalized intensity", shrink=0.85)
        fig.savefig(comparison_path, dpi=180)
        plt.close(fig)
        print("Saved side-by-side comparison to:", comparison_path)

    # Show separate frames
    if show:
        plt.figure("Input image")
        plt.imshow(a_np, cmap="gray", vmin=0, vmax=1)
        plt.title("Input image")
        plt.axis("off")

        plt.figure("Denoised image")
        plt.imshow(denoised_np, cmap="gray", vmin=0, vmax=1)
        plt.title("Denoised image")
        plt.axis("off")

        plt.figure("Model output residual")
        plt.imshow(residual_np, cmap="gray", vmin=-r_abs, vmax=r_abs)
        plt.title("Model output: predicted residual")
        plt.axis("off")

        plt.show()

    return denoised_np, residual_np


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--image",
        type=str,
        required=True,
        help="Path to an image, a 2D .npy array, or an .npz with noisy, bg_mean, and bg_std arrays",
    )
    parser.add_argument(
        "--bg-sigma",
        type=float,
        default=25,
        help="Gaussian sigma used to estimate background maps when the input omits them",
    )
    parser.add_argument(
        "--no-show",
        action="store_true",
        help="Do not display matplotlib frames",
    )
    parser.add_argument(
        "--comparison",
        type=Path,
        help="Save a side-by-side comparison with a common intensity scale",
    )

    args = parser.parse_args()

    run_single_image(
        image_path=args.image,
        bg_sigma=args.bg_sigma,
        show=not args.no_show,
        comparison_path=args.comparison,
    )
