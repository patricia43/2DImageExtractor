"""
Multi-frame super-resolution by Iterative Back-Projection (IBP)
(Irani & Peleg, 1991), using the homographies we already estimate.

Idea:
  We want a high-resolution (HR) image X of the poster. For every video
  frame we know exactly where the poster is (homography frame -> canvas).
  So we can "film" our current guess X: blur it a little (camera softness)
  and sample it at the frame's pixel positions. If X were perfect, this
  simulated frame would equal the real frame. Where they differ, we push the
  difference back into X (back-projection) and repeat.

  Because every frame samples the poster at slightly different sub-pixel
  positions, together they contain more detail than any single frame.
"""

import cv2
import numpy as np


def scale_matrix(scale):
    """3x3 matrix that multiplies coordinates by `scale` (LR canvas -> HR canvas)."""
    return np.array([[scale, 0, 0], [0, scale, 0], [0, 0, 1]], dtype=np.float64)


def blur(image, sigma):
    if sigma <= 0:
        return image
    return cv2.GaussianBlur(image, (0, 0), sigma)


def prepare_frame(frame, H_frame_to_hr, hr_w, hr_h, pad=3):
    """Cut out the part of the frame that contains the poster (much faster than
    working on the whole frame) and adjust the homography to the cut-out.

    returns : (crop as float32, homography crop -> HR, mask of crop pixels
               that really show the poster)
    """
    # where are the HR canvas corners in the frame?
    corners = np.float32([[0, 0], [hr_w - 1, 0], [hr_w - 1, hr_h - 1], [0, hr_h - 1]])
    in_frame = cv2.perspectiveTransform(corners.reshape(-1, 1, 2),
                                        np.linalg.inv(H_frame_to_hr)).reshape(-1, 2)
    fh, fw = frame.shape[:2]
    x0 = int(max(np.floor(in_frame[:, 0].min()) - pad, 0))
    y0 = int(max(np.floor(in_frame[:, 1].min()) - pad, 0))
    x1 = int(min(np.ceil(in_frame[:, 0].max()) + pad, fw))
    y1 = int(min(np.ceil(in_frame[:, 1].max()) + pad, fh))

    crop = frame[y0:y1, x0:x1].astype(np.float32)
    # crop coordinates -> frame coordinates is a shift by (x0, y0)
    T = np.array([[1, 0, x0], [0, 1, y0], [0, 0, 1]], dtype=np.float64)
    H_crop_to_hr = H_frame_to_hr @ T

    # crop pixels whose position falls inside the poster (shrunk by 1 pixel,
    # so the poster edge, mixed with the background, is not used)
    ones = np.ones((hr_h, hr_w), dtype=np.uint8)
    inside = cv2.warpPerspective(ones, H_crop_to_hr, (x1 - x0, y1 - y0),
                                 flags=cv2.INTER_NEAREST + cv2.WARP_INVERSE_MAP)
    inside = cv2.erode(inside, np.ones((3, 3), np.uint8))
    return crop, H_crop_to_hr, inside.astype(np.float32)[:, :, None]


def iterative_back_projection(frames, homographies, width, height, scale=2,
                              init=None, iterations=20, psf_sigma=None, step=1.0):
    """Multi-frame super-resolution.

    frames       : list of video frames (uint8, full size)
    homographies : list of 3x3 matrices, frame -> LOW-resolution canvas
                   (the same matrices used for fusion: inv(W) @ M)
    width, height: low-resolution canvas size
    scale        : how much bigger the output is (2 = twice the width and height)
    init         : starting HR image (e.g. the fused mean, upscaled); None = black
    psf_sigma    : camera blur in HR pixels (None = 0.5 * scale)
    returns      : HR image, float32, (height*scale) x (width*scale) x 3
    """
    hr_w, hr_h = width * scale, height * scale
    if psf_sigma is None:
        psf_sigma = 0.5 * scale
    S = scale_matrix(scale)

    # cut out every frame once
    prepared = [prepare_frame(f, S @ H, hr_w, hr_h) for f, H in zip(frames, homographies)]

    if init is None:
        X = np.zeros((hr_h, hr_w, 3), dtype=np.float32)
    else:
        X = np.nan_to_num(init.astype(np.float32), nan=0.0)

    for _ in range(iterations):
        correction = np.zeros_like(X)
        weight = np.zeros((hr_h, hr_w, 1), dtype=np.float32)

        for crop, H_crop_to_hr, inside in prepared:
            ch, cw = crop.shape[:2]
            # 1) "film" the current guess: blur, then sample at the frame's pixels
            simulated = cv2.warpPerspective(blur(X, psf_sigma), H_crop_to_hr, (cw, ch),
                                            flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            # 2) how wrong is the guess, as seen by this frame?
            error = (crop - simulated) * inside
            # 3) push the error back onto the HR grid (the "back-projection")
            back = cv2.warpPerspective(error, H_crop_to_hr, (hr_w, hr_h), flags=cv2.INTER_LINEAR)
            seen = cv2.warpPerspective(inside, H_crop_to_hr, (hr_w, hr_h), flags=cv2.INTER_LINEAR)
            correction += blur(back, psf_sigma)
            weight += blur(seen, psf_sigma)[:, :, None]

        # average the corrections of all frames and update the guess
        X = X + step * correction / np.maximum(weight, 1e-3)
        X = np.clip(X, 0, 255)

    return X
