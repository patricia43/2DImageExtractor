"""
Reading frames from a video file.
"""

import cv2


def read_frames(path, step=1, max_frames=None):
    """Read every `step`-th frame of the video.

    returns : list of (frame_index, frame) pairs, frame = H x W x 3 uint8 (BGR)
    """
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video: {path}")

    frames = []
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:                      # end of the video
            break
        if index % step == 0:
            frames.append((index, frame))
            if max_frames is not None and len(frames) >= max_frames:
                break
        index += 1

    cap.release()
    return frames
