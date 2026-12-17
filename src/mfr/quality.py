"""
Frame quality checks, used to drop frames that would spoil the fusion.
"""

import cv2
import numpy as np

from mfr.rectify import canvas_corners


def sharpness(image, margin=0.1):
    """Variance of the Laplacian (an edge detector) on the central part.
    Sharp image -> strong edges -> high value. Blurry image -> low value.
    Only meaningful when comparing images of the SAME content (e.g. a frame
    against the reference), not as an absolute number."""
    gray = np.nan_to_num(np.asarray(image, dtype=np.float32), nan=0.0)
    if gray.ndim == 3:
        gray = cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    gray = gray[int(h * margin):int(h * (1 - margin)), int(w * margin):int(w * (1 - margin))]
    gray = cv2.GaussianBlur(gray, (3, 3), 0)     # ignore single-pixel noise a bit
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def homography_is_plausible(M, reference_area, width, height, max_area_change=3.0):
    """Check that M (frame -> canvas) describes a sensible poster in the frame:
    the poster outline must be a convex quadrilateral, and its area must not be
    wildly different from the reference (a sign of a wrong match)."""
    try:
        M_inv = np.linalg.inv(M)
    except np.linalg.LinAlgError:
        return False
    corners = canvas_corners(width, height).reshape(-1, 1, 2)
    outline = cv2.perspectiveTransform(corners, M_inv)       # canvas -> frame
    if not cv2.isContourConvex(outline):
        return False
    area = cv2.contourArea(outline)
    return reference_area / max_area_change < area < reference_area * max_area_change


def occluded_fraction(reference, aligned, threshold=40.0, margin=0.05):
    """Fraction of the poster that looks very different from the reference,
    e.g. because something is in front of it.

    Both images are blurred first so that normal noise does not count.
    Pixels without data (NaN) are ignored."""
    ref = np.asarray(reference, dtype=np.float32)
    img = np.asarray(aligned, dtype=np.float32)
    has_data = ~(np.isnan(ref).any(axis=2) | np.isnan(img).any(axis=2))

    ref = cv2.GaussianBlur(np.nan_to_num(ref, nan=0.0), (7, 7), 0)
    img = cv2.GaussianBlur(np.nan_to_num(img, nan=0.0), (7, 7), 0)
    diff = np.abs(ref - img).mean(axis=2)                     # average over B, G, R

    h, w = diff.shape
    inner = (slice(int(h * margin), int(h * (1 - margin))),
             slice(int(w * margin), int(w * (1 - margin))))
    different = (diff[inner] > threshold) & has_data[inner]
    return float(different.sum() / max(has_data[inner].sum(), 1))
