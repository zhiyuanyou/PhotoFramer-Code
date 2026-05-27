import os
from typing import Tuple

import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms

from modeling.autoencoder import load_ae


# ===== User-configurable parameters =====
IMAGE = "/mnt/localssd/Data-IAA/NextCam/results_reverse/checkpoint-0020000-ema/NextCam_viewchange_reverse_blurds8ir500/CML_20221112_163455_0_merged_orig.jpg"  # change to your test image path
VAE_CKPT = "/mnt/localssd/ModelZoo/AR/BAGEL-7B-MoT/ae.safetensors"  # change if needed
STEPS = 20
OUT_DIR = "/mnt/localssd/results/CML_20221112_163455_0_merged_orig_blurds8ir500/vae_iterative_test"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
KEEP_LOW_FREQ_RATIO = 0.1  # keep central frequency area ratio (0~1), higher keeps more details
FILTER_MODE = None  # options: "downsample", "fft", "none"
DOWNSAMPLE_FACTOR = 8       # used when FILTER_MODE == "downsample"
#########################################


def load_and_preprocess_image(image_path: str) -> Tuple[torch.Tensor, Tuple[int, int]]:
    image = Image.open(image_path).convert("RGB")
    to_tensor = transforms.ToTensor()
    normalize = transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
    tensor = normalize(to_tensor(image))  # [3, H, W], range roughly [-1, 1]
    return tensor, image.size  # (W, H)


def pad_to_multiple(x: torch.Tensor, multiple: int) -> torch.Tensor:
    _, h, w = x.shape
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x
    # Pad right and bottom only
    return F.pad(x, (0, pad_w, 0, pad_h), mode="constant", value=0.0)


def tensor_to_pil(x: torch.Tensor) -> Image.Image:
    x = x.detach().cpu().clamp(-1.0, 1.0)
    x = ((x * 0.5 + 0.5).clamp(0.0, 1.0)).to(torch.float32)  # [-1,1] -> [0,1]
    to_pil = transforms.ToPILImage()
    return to_pil(x)


def low_pass_filter_image(img: torch.Tensor, keep_ratio: float = 0.25) -> torch.Tensor:
    """Low-pass filter an image tensor by zeroing out high-frequency components.

    Args:
        img: Tensor of shape [C, H, W] or [B, C, H, W], value range roughly [-1, 1].
        keep_ratio: Fraction of the shorter side to keep at the center of the spectrum.

    Returns:
        Tensor with the same shape as input, low-pass filtered in spatial domain.
    """
    was_3d = (img.dim() == 3)
    if was_3d:
        img = img.unsqueeze(0)

    b, c, h, w = img.shape
    # FFT expects float; use float32 for stability
    x = img.to(torch.float32)

    # Forward FFT
    X = torch.fft.fft2(x, dim=(-2, -1), norm="ortho")
    X = torch.fft.fftshift(X, dim=(-2, -1))

    # Build low-pass mask
    side = max(1, int(min(h, w) * keep_ratio))
    half = side // 2
    cy, cx = h // 2, w // 2
    y0 = max(0, cy - half)
    y1 = min(h, y0 + side)
    x0 = max(0, cx - half)
    x1 = min(w, x0 + side)

    mask = torch.zeros((1, 1, h, w), dtype=X.dtype, device=X.device)
    mask[..., y0:y1, x0:x1] = 1.0

    # Apply mask in frequency domain
    X = X * mask
    X = torch.fft.ifftshift(X, dim=(-2, -1))
    x_lp = torch.fft.ifft2(X, dim=(-2, -1), norm="ortho").real

    # Clamp to valid range and cast back to original dtype
    x_lp = x_lp.to(img.dtype).clamp(-1.0, 1.0)
    if was_3d:
        x_lp = x_lp.squeeze(0)
    return x_lp


def low_pass_downsample(img: torch.Tensor, factor: int = 2) -> torch.Tensor:
    """Low-pass via downsampling by a factor, then upsampling back.

    Args:
        img: Tensor [C,H,W] or [B,C,H,W], value in [-1,1].
        factor: Integer downsample factor (e.g., 2).
    """
    was_3d = (img.dim() == 3)
    if was_3d:
        img = img.unsqueeze(0)

    b, c, h, w = img.shape
    x = img.to(torch.float32)
    # Downsample then upsample using bicubic for smoother low-pass effect
    down = F.interpolate(x, scale_factor=1.0 / float(factor), mode="bicubic", align_corners=False, antialias=True)
    up = F.interpolate(down, size=(h, w), mode="bicubic", align_corners=False, antialias=True)
    up = up.to(img.dtype).clamp(-1.0, 1.0)
    if was_3d:
        up = up.squeeze(0)
    return up


def apply_low_pass(img: torch.Tensor) -> torch.Tensor:
    if FILTER_MODE == "fft":
        return low_pass_filter_image(img, keep_ratio=KEEP_LOW_FREQ_RATIO)
    elif FILTER_MODE == "downsample":
        return low_pass_downsample(img, factor=DOWNSAMPLE_FACTOR)
    else:
        return img


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)

    device = torch.device(DEVICE)
    vae, vae_params = load_ae(VAE_CKPT)
    vae = vae.to(device).eval()

    image_tensor, _ = load_and_preprocess_image(IMAGE)
    # Ensure H and W are multiples of VAE's total downsample factor (e.g., 8)
    downsample = getattr(vae_params, "downsample", 8)
    image_tensor = pad_to_multiple(image_tensor, downsample)

    # Save the original preprocessed image for reference
    tensor_to_pil(image_tensor).save(os.path.join(OUT_DIR, "iter_000_original.png"))

    # Iterative process: for k from 0..STEPS-1, save only two images per round:
    # - iter_{k:03d}_{tag}.png: current image after low-pass filtering (fft or downsample)
    # - iter_{k:03d}.png: VAE output generated from the filtered image
    with torch.no_grad():
        x_curr = image_tensor  # [3, H, W]
        filter_tag = "fft" if FILTER_MODE == "fft" else ("ds" if FILTER_MODE == "downsample" else "nofilter")
        for k in range(STEPS):
            # Apply low-pass filter and save
            x_filt = apply_low_pass(x_curr)
            tensor_to_pil(x_filt).save(os.path.join(OUT_DIR, f"iter_{k:03d}_{filter_tag}.png"))

            # VAE pass and save generated image
            x = x_filt.unsqueeze(0).to(device)
            if device.type == "cuda":
                with torch.amp.autocast("cuda", enabled=True, dtype=torch.bfloat16):
                    z = vae.encode(x)
                    y = vae.decode(z)
            else:
                z = vae.encode(x)
                y = vae.decode(z)
            tensor_to_pil(y.squeeze(0)).save(os.path.join(OUT_DIR, f"iter_{k:03d}.png"))
            x_curr = y.squeeze(0)


if __name__ == "__main__":
    main()
