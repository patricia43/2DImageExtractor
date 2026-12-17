"""
Automatic alignment with feature points (SIFT) + RANSAC.

Idea: the rectified reference image is our "template" of the poster.
In every other frame we look for the same feature points, match them with
the template, and estimate the homography frame -> template (canvas).
Matching every frame directly to the template (instead of frame to frame)
means errors do not pile up along the video.
"""

import cv2
import numpy as np


def to_gray_uint8(image):
    """SIFT needs an 8-bit grayscale image (NaN -> black)."""
    image = np.nan_to_num(np.asarray(image, dtype=np.float32), nan=0.0)
    image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image


def make_detector():
    return cv2.SIFT_create(nfeatures=4000)


def detect(detector, image):
    """Find feature points and their descriptors (a 128-number "fingerprint"
    of the small patch around each point)."""
    keypoints, descriptors = detector.detectAndCompute(to_gray_uint8(image), None)
    return keypoints, descriptors


def match_homography(template_kp, template_des, frame_kp, frame_des,
                     ratio=0.75, ransac_px=4.0):
    """Match frame points with template points and estimate the homography
    frame -> template.

    ratio     : Lowe's ratio test. A match is kept only if the best candidate
                is clearly better than the second best (distance < ratio * second).
                This removes ambiguous matches (repeated patterns, noise).
    ransac_px : a match counts as an "inlier" if the homography maps it to
                within this many pixels of its partner.
    returns   : (H, n_inliers, n_matches); H is None if it can't be estimated
    """
    if template_des is None or frame_des is None or len(frame_des) < 2:
        return None, 0, 0

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    pairs = matcher.knnMatch(frame_des, template_des, k=2)

    good = []
    for pair in pairs:
        if len(pair) == 2 and pair[0].distance < ratio * pair[1].distance:
            good.append(pair[0])
    if len(good) < 4:                  # a homography needs at least 4 points
        return None, 0, len(good)

    frame_pts = np.float32([frame_kp[m.queryIdx].pt for m in good])
    template_pts = np.float32([template_kp[m.trainIdx].pt for m in good])

    # RANSAC: repeatedly fit a homography to 4 random matches and keep the one
    # that most other matches agree with -> wrong matches are ignored
    H, inlier_mask = cv2.findHomography(frame_pts, template_pts, cv2.RANSAC, ransac_px)
    if H is None:
        return None, 0, len(good)
    return H, int(inlier_mask.sum()), len(good)
