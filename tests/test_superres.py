import cv2
import numpy as np
from skimage import data

from mfr.superres import iterative_back_projection, scale_matrix


def test_multi_frame_sr_beats_bicubic():
    # High-resolution "truth": a 256 x 256 crop of the astronaut
    hr = cv2.cvtColor(data.astronaut(), cv2.COLOR_RGB2BGR)[100:356, 100:356].astype(np.float32)
    S = scale_matrix(2)

    # 9 low-resolution "frames" (128 x 128), each shifted by a different
    # fraction of a pixel: this sub-pixel variety is what SR exploits
    frames, homographies = [], []
    for dx in (0, 1 / 3, 2 / 3):
        for dy in (0, 1 / 3, 2 / 3):
            G = np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]])     # frame -> LR canvas
            blurred = cv2.GaussianBlur(hr, (0, 0), 1.0)
            frame = cv2.warpPerspective(blurred, S @ G, (128, 128),
                                        flags=cv2.INTER_LINEAR + cv2.WARP_INVERSE_MAP)
            frames.append(np.clip(frame, 0, 255).astype(np.uint8))
            homographies.append(G)

    bicubic = cv2.resize(frames[0], (256, 256), interpolation=cv2.INTER_CUBIC).astype(np.float32)
    sr = iterative_back_projection(frames, homographies, 128, 128, scale=2,
                                   init=bicubic, iterations=20)

    inner = (slice(10, -10), slice(10, -10))          # ignore the borders
    error_bicubic = np.abs(bicubic[inner] - hr[inner]).mean()
    error_sr = np.abs(sr[inner] - hr[inner]).mean()
    assert error_sr < 0.8 * error_bicubic
