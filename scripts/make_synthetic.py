"""
Minimal synthetic video generator.

Takes a known image (the "poster"), moves it in front of a virtual camera
along a smooth path, adds noise, and saves:
  - the video as an MP4
  - every frame as a PNG (lossless)
  - the ground truth: the original image + the poster corners and the
    homography for every frame

Run from the project root:
    python scripts/make_synthetic.py
"""

import json
import os

import cv2
import numpy as np
from skimage import data


# ---------------------------------------------------------------------------
# Settings (change these to make different videos)
# ---------------------------------------------------------------------------
OUT_DIR = "data/synthetic/astronaut"

N_FRAMES = 90             # 90 frames at 30 fps = 3 seconds of video
FPS = 30
VIDEO_W, VIDEO_H = 1280, 720

NOISE_SIGMA = 8.0         # strength of the Gaussian noise (0 = no noise)
SHAKE_PX = 1.5            # how much the "hand" shakes, in pixels

SEED = 0                  # same seed -> exactly the same video every time

# Size of the poster in the video and camera softness (for super-resolution tests)
POSTER_SCALE = 1.0        # 1.0 = as in KEYFRAMES; 0.45 = poster less than half as big
CAMERA_BLUR = 0.0         # blur (sigma, in poster pixels) applied before filming,
                          # like the softness of a real lens and sensor; 0 = none

# Extra degradations, to test the automatic frame rejection.
# Leave both empty to get a "clean" video like before.
BLUR_FRAMES = []          # frames with strong motion blur, e.g. [10, 11, 12, 40, 41, 75]
BLUR_LENGTH = 15          # length of the motion blur, in pixels
OCCLUDER_FRAMES = []      # frames where an object passes in front, e.g. list(range(52, 68))


# Where the 4 poster corners are in the video at a few "key" moments.
# Order of corners: top-left, top-right, bottom-right, bottom-left.
# Between key moments the corners move smoothly (see interpolate_corners).
KEYFRAMES = [
    # seen from the left: the left side is closer, so it looks taller
    [[330, 110], [760, 170], [760, 560], [330, 620]],
    # almost frontal
    [[420, 130], [860, 140], [855, 590], [425, 600]],
    # seen from the right: the right side looks taller now
    [[520, 170], [940, 110], [940, 630], [520, 570]],
    # closer to the camera (bigger) and slightly rotated
    [[440, 70], [960, 100], [940, 660], [420, 630]],
]


def load_poster():
    """The 'poster' we will film. skimage gives RGB, OpenCV works in BGR."""
    img = data.astronaut()                        # 512 x 512 x 3, RGB
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR)


def make_background(rng):
    """A blurry random texture, so the background is not just a flat color
    (a wall is never perfectly uniform)."""
    noise = rng.integers(0, 256, size=(VIDEO_H // 8, VIDEO_W // 8, 3), dtype=np.uint8)
    # upscale the small noise image -> large soft blobs, then blur a bit more
    bg = cv2.resize(noise, (VIDEO_W, VIDEO_H), interpolation=cv2.INTER_CUBIC)
    bg = cv2.GaussianBlur(bg, (31, 31), 0)
    # make it darker and less colorful so the poster stands out
    bg = (0.4 * bg + 60).astype(np.uint8)
    return bg


def interpolate_corners(keyframes, n_frames):
    """Return an array of shape (n_frames, 4, 2): the corners in every frame.

    For each frame we find between which two keyframes we are, and blend
    them. The blend uses a cosine curve instead of a straight line, so the
    motion speeds up and slows down smoothly, like a real camera move."""
    keyframes = np.array(keyframes, dtype=np.float32)
    n_keys = len(keyframes)
    corners = np.zeros((n_frames, 4, 2), dtype=np.float32)

    for t in range(n_frames):
        # position along the keyframes, from 0 to n_keys - 1
        s = t / (n_frames - 1) * (n_keys - 1)
        i = min(int(s), n_keys - 2)       # index of the keyframe before us
        u = s - i                          # 0 = at keyframe i, 1 = at keyframe i+1
        u_smooth = (1 - np.cos(np.pi * u)) / 2
        corners[t] = (1 - u_smooth) * keyframes[i] + u_smooth * keyframes[i + 1]

    return corners


def make_hand_shake(rng, n_frames):
    """Small random offsets that change slowly from frame to frame
    (a shaking hand doesn't jump randomly every frame).
    Returns an array of shape (n_frames, 2) with (dx, dy) per frame."""
    raw = rng.normal(0, 1, size=(n_frames, 2))
    # moving average over 7 frames -> smooth wobble instead of random jumps
    kernel = np.ones(7) / 7
    smooth = np.zeros_like(raw)
    for k in range(2):
        smooth[:, k] = np.convolve(raw[:, k], kernel, mode="same")
    # rescale so the typical shake is about SHAKE_PX pixels
    smooth = smooth / (smooth.std() + 1e-8) * SHAKE_PX
    return smooth


def render_frame(poster, background, H):
    """Warp the poster with homography H and paste it onto the background."""
    warped = cv2.warpPerspective(poster, H, (VIDEO_W, VIDEO_H))

    # Warp an all-white image the same way: white = pixels covered by the poster.
    ones = np.full(poster.shape[:2], 255, dtype=np.uint8)
    mask = cv2.warpPerspective(ones, H, (VIDEO_W, VIDEO_H))

    # Blend with the mask as a weight (0..1). At the poster edge the mask is
    # between 0 and 1, which gives a soft edge instead of jagged pixels.
    alpha = (mask.astype(np.float32) / 255.0)[:, :, None]
    frame = alpha * warped + (1 - alpha) * background
    return frame                                   # float32, values 0..255


def add_motion_blur(frame):
    """Horizontal motion blur: every pixel becomes the average of BLUR_LENGTH
    pixels on its row, like a camera that moved sideways during the exposure."""
    kernel = np.zeros((BLUR_LENGTH, BLUR_LENGTH), dtype=np.float32)
    kernel[BLUR_LENGTH // 2, :] = 1.0 / BLUR_LENGTH
    return cv2.filter2D(frame, -1, kernel)


def add_occluder(frame, t):
    """A dark vertical bar (think: a person walking past) that moves from left
    to right during OCCLUDER_FRAMES.
    Returns the new frame and the bar's box (x0, y0, x1, y1)."""
    first, last = OCCLUDER_FRAMES[0], OCCLUDER_FRAMES[-1]
    progress = (t - first) / max(last - first, 1)          # 0 -> 1
    x0 = int(250 + progress * (VIDEO_W - 650))             # left edge of the bar
    box = (x0, 60, x0 + 220, VIDEO_H - 20)
    frame = frame.copy()
    frame[box[1]:box[3], box[0]:box[2]] = (45, 40, 50)
    return frame, box


def covered_fraction(poster, H, box):
    """Which fraction of the poster (as seen in the frame) is hidden by the box."""
    ones = np.ones(poster.shape[:2], dtype=np.uint8)
    poster_mask = cv2.warpPerspective(ones, H, (VIDEO_W, VIDEO_H))
    x0, y0, x1, y1 = box
    return float(poster_mask[y0:y1, x0:x1].sum() / poster_mask.sum())


def add_noise(frame, rng):
    """Add Gaussian noise and convert back to a normal 8-bit image."""
    noisy = frame + rng.normal(0, NOISE_SIGMA, size=frame.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def main():
    rng = np.random.default_rng(SEED)
    os.makedirs(os.path.join(OUT_DIR, "frames"), exist_ok=True)

    poster = load_poster()
    # what the camera "sees": the poster softened by the lens (original.png stays sharp)
    filmed_poster = poster
    if CAMERA_BLUR > 0:
        filmed_poster = cv2.GaussianBlur(poster, (0, 0), CAMERA_BLUR)
    background = make_background(rng)
    h, w = poster.shape[:2]

    # Corners of the original poster image (same order as KEYFRAMES)
    src_corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])

    # Where the corners are in each video frame = smooth path + hand shake
    corners = interpolate_corners(KEYFRAMES, N_FRAMES)
    # make the poster smaller/bigger around the middle of the video frame
    center = np.float32([VIDEO_W / 2, VIDEO_H / 2])
    corners = center + POSTER_SCALE * (corners - center)
    shake = make_hand_shake(rng, N_FRAMES)
    corners = corners + shake[:, None, :]          # same shake for all 4 corners

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    video_path = os.path.join(OUT_DIR, "video.mp4")
    writer = cv2.VideoWriter(video_path, fourcc, FPS, (VIDEO_W, VIDEO_H))

    gt_frames = []
    for t in range(N_FRAMES):
        # Homography: poster image coordinates -> video frame coordinates
        H = cv2.getPerspectiveTransform(src_corners, corners[t].astype(np.float32))

        frame = render_frame(filmed_poster, background, H)
        occluded = 0.0
        if t in OCCLUDER_FRAMES:
            frame, box = add_occluder(frame, t)
            occluded = covered_fraction(poster, H, box)
        if t in BLUR_FRAMES:
            frame = add_motion_blur(frame)
        frame = add_noise(frame, rng)

        cv2.imwrite(os.path.join(OUT_DIR, "frames", f"frame_{t:03d}.png"), frame)
        writer.write(frame)

        gt_frames.append({
            "index": t,
            "corners": corners[t].tolist(),        # 4 x [x, y] in the video frame
            "H": H.tolist(),                       # 3 x 3, poster -> frame
            "blurred": t in BLUR_FRAMES,
            "occluded_fraction": round(occluded, 3),   # 0 = poster fully visible
        })

    writer.release()

    # Ground truth: the clean original + everything needed to check results
    cv2.imwrite(os.path.join(OUT_DIR, "original.png"), poster)
    ground_truth = {
        "poster_size": [w, h],
        "video_size": [VIDEO_W, VIDEO_H],
        "fps": FPS,
        "noise_sigma": NOISE_SIGMA,
        "shake_px": SHAKE_PX,
        "poster_scale": POSTER_SCALE,
        "camera_blur": CAMERA_BLUR,
        "seed": SEED,
        "frames": gt_frames,
    }
    with open(os.path.join(OUT_DIR, "ground_truth.json"), "w") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"Saved {N_FRAMES} frames, video and ground truth to {OUT_DIR}")


if __name__ == "__main__":
    main()
