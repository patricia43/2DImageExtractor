"""
Comparing a result with the known original (only possible on synthetic data).
"""

import cv2
from skimage.metrics import peak_signal_noise_ratio, structural_similarity

from mfr.align import ecc_align
from mfr.fusion import to_uint8


def evaluate(original, result, border=20):
    """Register `result` to the original with ECC (so we measure image quality,
    not position), then compute PSNR and SSIM on everything except a border.
    If the sizes differ, `result` is resized to the original's size first.

    returns : (psnr, ssim, registered result as uint8)
    """
    result = to_uint8(result)
    h, w = original.shape[:2]
    if result.shape[:2] != (h, w):
        result = cv2.resize(result, (w, h), interpolation=cv2.INTER_CUBIC)

    registered, _ = ecc_align(original, result)
    registered = to_uint8(registered)

    b = border
    orig_c = original[b:-b, b:-b]
    res_c = registered[b:-b, b:-b]
    psnr = peak_signal_noise_ratio(orig_c, res_c, data_range=255)
    ssim = structural_similarity(orig_c, res_c, channel_axis=2, data_range=255)
    return round(float(psnr), 2), round(float(ssim), 3), registered
