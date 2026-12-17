"""
Comparison with state-of-the-art single-image super-resolution (SOTA) networks.

Runs pre-trained networks (e.g. SwinIR, HAT, Real-ESRGAN) on:
  - the rectified REFERENCE frame (single_frame.png)  -> "single-frame SOTA"
  - the FUSED MEAN of all frames (fused_mean.png)     -> "fusion + SOTA"
and compares them with what run_video.py already produced:
  - bicubic upscaling of the reference frame (sr_single_bicubic.png)
  - our multi-frame super-resolution (sr_multi_ibp.png)

Every result is registered to the original and measured with PSNR, SSIM
and (if the `lpips` package is installed) LPIPS (lower = more similar).

Needs a SEPARATE virtual environment with PyTorch (see the tutorial).
Run from the project root, AFTER run_video.py with --sr-scale 2:
    python scripts/run_sota_sr.py results/astronaut_small_video \
        --models models/SwinIR_x2.pth models/HAT_x2.pth models/RealESRGAN_x2plus.pth \
        --original data/synthetic/astronaut_small/original.png --zoom 75,20,80,80
"""

import argparse
import csv
import os

import cv2
import numpy as np

from mfr.metrics import evaluate

SCALE = 2          # must match --sr-scale used in run_video.py


# ---------------------------------------------------------------------------
# Running a network (PyTorch is imported only here)
# ---------------------------------------------------------------------------
def load_model(path):
    """Load a .pth file with spandrel, which recognises the architecture
    (SwinIR, HAT, Real-ESRGAN, ...) automatically."""
    import torch
    from spandrel import ImageModelDescriptor, ModelLoader
    try:                                   # architectures with non-commercial licenses
        from spandrel import MAIN_REGISTRY
        from spandrel_extra_arches import EXTRA_REGISTRY
        MAIN_REGISTRY.add(*EXTRA_REGISTRY)
    except ValueError:                     # already added (second model)
        pass
    except Exception as error:             # not installed, or broken with this PyTorch
        print(f"  (spandrel_extra_arches skipped: {type(error).__name__}: {error})")

    model = ModelLoader().load_from_file(path)
    assert isinstance(model, ImageModelDescriptor), f"{path} is not an image-to-image model"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()
    return model, device


def run_model(model, device, image_bgr, pad_multiple=16):
    """BGR uint8 image -> BGR uint8 image, enlarged by the model's scale."""
    import torch
    import torch.nn.functional as F

    h, w = image_bgr.shape[:2]
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0).to(device)   # 1 x 3 x H x W

    # transformer models (SwinIR, HAT) need sizes that are multiples of their
    # window size: pad by mirroring the border, then cut the padding off again
    pad_h = (-h) % pad_multiple
    pad_w = (-w) % pad_multiple
    x = F.pad(x, (0, pad_w, 0, pad_h), mode="reflect")

    with torch.no_grad():
        y = model(x)

    s = model.scale
    y = y[:, :, :h * s, :w * s].clamp(0, 1)
    out = (y[0].permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    # a x4 model: bring it down to x2 so all results have the same size
    if s != SCALE:
        out = cv2.resize(out, (w * SCALE, h * SCALE), interpolation=cv2.INTER_AREA)
    return out


# ---------------------------------------------------------------------------
# Measuring
# ---------------------------------------------------------------------------
def make_lpips():
    """LPIPS: a learned perceptual distance (0 = identical, lower = better).
    Returns None if the package is not installed or cannot be loaded."""
    try:
        import lpips
        import torch
    except ImportError:
        return None

    # lpips ships its weights in an old PyTorch format, which torch.load
    # (PyTorch >= 2.6) refuses by default. The file comes with the pip
    # package itself, so we allow it just for this one call.
    original_load = torch.load
    torch.load = lambda *args, **kwargs: original_load(*args, **{**kwargs, "weights_only": False})
    try:
        net = lpips.LPIPS(net="alex", verbose=False)
    except Exception as error:
        print(f"(LPIPS skipped: {type(error).__name__}: {error})")
        return None
    finally:
        torch.load = original_load          # put the normal torch.load back

    def distance(a_bgr, b_bgr):
        def to_tensor(img):
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 127.5 - 1.0
            return torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
        with torch.no_grad():
            return float(net(to_tensor(a_bgr), to_tensor(b_bgr)))
    return distance


def labeled(image, text):
    image = image.copy()
    cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
    return image


def zoom(image, box):
    h, w = image.shape[:2]
    if box is None:
        box = (w // 3, h // 3, w // 3, h // 3)
    x, y, bw, bh = box
    crop = image[y:y + bh, x:x + bw]
    return cv2.resize(crop, (w, int(crop.shape[0] * w / crop.shape[1])), interpolation=cv2.INTER_NEAREST)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results_dir", help="folder written by run_video.py --sr-scale 2")
    parser.add_argument("--models", nargs="+", required=True, help=".pth files of the networks")
    parser.add_argument("--original", default=None, help="the true image (synthetic data only)")
    parser.add_argument("--zoom", default=None, help="X,Y,W,H in LOW-resolution pixels, as in run_video.py")
    args = parser.parse_args()
    d = args.results_dir

    single = cv2.imread(os.path.join(d, "single_frame.png"))
    mean = cv2.imread(os.path.join(d, "fused_mean.png"))

    # results that run_video.py already made
    results = [
        ("Bicubic (1 cadru)", cv2.imread(os.path.join(d, "sr_single_bicubic.png"))),
        ("SR multi-cadru (noi)", cv2.imread(os.path.join(d, "sr_multi_ibp.png"))),
    ]

    # run every network on the reference frame and on the fused mean
    for path in args.models:
        name = os.path.splitext(os.path.basename(path))[0]
        print(f"Running {name} ...")
        model, device = load_model(path)
        for source, image, label in [("single", single, "1 cadru"), ("mean", mean, "medie")]:
            out = run_model(model, device, image)
            cv2.imwrite(os.path.join(d, f"sota_{name}_{source}.png"), out)
            results.append((f"{name} ({label})", out))

    # comparison picture: labeled results on top, zoomed region below
    box = [int(v) * SCALE for v in args.zoom.split(",")] if args.zoom else None
    top = np.hstack([labeled(img, text) for text, img in results])
    bottom = np.hstack([zoom(img, box) for _, img in results])
    cv2.imwrite(os.path.join(d, "comparison_sota.png"), np.vstack([top, bottom]))

    # metrics
    if args.original:
        original = cv2.imread(args.original)
        lpips_distance = make_lpips()
        if lpips_distance is None:
            print("(lpips not installed: LPIPS column skipped)")
        rows = []
        for text, image in results:
            psnr, ssim, registered = evaluate(original, image)
            row = {"method": text, "psnr": psnr, "ssim": ssim}
            if lpips_distance:
                row["lpips"] = round(lpips_distance(original, registered), 3)
            rows.append(row)
            extra = f"   LPIPS {row['lpips']:.3f}" if "lpips" in row else ""
            print(f"  {text:32s} PSNR {psnr:6.2f}   SSIM {ssim:.3f}{extra}")
        with open(os.path.join(d, "sota_comparison.csv"), "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

    print(f"Results saved to {d}")


if __name__ == "__main__":
    main()