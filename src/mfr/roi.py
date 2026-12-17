"""
Manual selection with the mouse (OpenCV windows):
  - choose the reference frame with a slider
  - click the 4 corners of the poster in that frame
"""

import cv2
import numpy as np

MAX_W, MAX_H = 1280, 720        # big frames are shown smaller to fit the screen
CORNER_NAMES = ["top-left", "top-right", "bottom-right", "bottom-left"]


def display_scale(frame):
    """Factor used to shrink the frame so it fits in MAX_W x MAX_H."""
    h, w = frame.shape[:2]
    return min(1.0, MAX_W / w, MAX_H / h)


def select_reference_frame(frames, sharpness=None):
    """Show the frames with a slider. Enter = choose, Esc = cancel.

    frames    : list of (frame_index, frame)
    sharpness : optional list with one number per frame, shown on screen
                (higher = sharper) to help pick a good frame
    returns   : position in the list of the chosen frame, or None
    """
    window = "Choose reference frame (slider, Enter = OK, Esc = cancel)"
    cv2.namedWindow(window)
    cv2.createTrackbar("frame", window, 0, len(frames) - 1, lambda v: None)

    while True:
        pos = cv2.getTrackbarPos("frame", window)
        index, frame = frames[pos]
        scale = display_scale(frame)
        shown = cv2.resize(frame, None, fx=scale, fy=scale)

        text = f"frame {index}"
        if sharpness is not None:
            text += f"   sharpness {sharpness[pos]:.0f}"
        cv2.putText(shown, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
        cv2.putText(shown, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(window, shown)

        key = cv2.waitKey(30) & 0xFF
        if key in (13, 10):             # Enter
            cv2.destroyWindow(window)
            return pos
        if key == 27:                   # Esc
            cv2.destroyWindow(window)
            return None


def draw_corners(shown, points, mouse):
    """Draw the clicked points, the outline between them, and a magnifier
    (zoomed view around the mouse) to click precisely."""
    out = shown.copy()

    # outline and points
    for i, (x, y) in enumerate(points):
        cv2.circle(out, (int(x), int(y)), 4, (0, 0, 255), -1)
        if i > 0:
            x0, y0 = points[i - 1]
            cv2.line(out, (int(x0), int(y0)), (int(x), int(y)), (0, 255, 0), 1)
    if len(points) == 4:
        cv2.line(out, (int(points[3][0]), int(points[3][1])),
                 (int(points[0][0]), int(points[0][1])), (0, 255, 0), 1)

    # instructions
    if len(points) < 4:
        text = f"click the {CORNER_NAMES[len(points)]} corner   (u = undo, r = reset)"
    else:
        text = "Enter = OK   u = undo   r = reset   Esc = cancel"
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
    cv2.putText(out, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    # magnifier: 40x40 pixels around the mouse, shown 4x bigger in a corner
    if mouse is not None:
        mx, my = mouse
        r = 20
        padded = cv2.copyMakeBorder(shown, r, r, r, r, cv2.BORDER_CONSTANT)
        crop = padded[my:my + 2 * r, mx:mx + 2 * r]
        zoom = cv2.resize(crop, (8 * r, 8 * r), interpolation=cv2.INTER_NEAREST)
        cv2.line(zoom, (4 * r, 0), (4 * r, 8 * r), (0, 255, 255), 1)
        cv2.line(zoom, (0, 4 * r), (8 * r, 4 * r), (0, 255, 255), 1)
        # put it in the bottom-right corner, or bottom-left if the mouse is there
        h, w = out.shape[:2]
        x0 = w - 8 * r - 10 if mx < w / 2 else 10
        out[h - 8 * r - 10:h - 10, x0:x0 + 8 * r] = zoom

    return out


def select_corners(frame):
    """Let the user click the 4 poster corners, in the order
    top-left, top-right, bottom-right, bottom-left.

    returns : 4 x 2 array of corners in FULL frame coordinates, or None
    """
    window = "Click the 4 poster corners"
    scale = display_scale(frame)
    shown = cv2.resize(frame, None, fx=scale, fy=scale)

    # the mouse callback writes into this dictionary
    state = {"points": [], "mouse": None}

    def on_mouse(event, x, y, flags, param):
        state["mouse"] = (x, y)
        if event == cv2.EVENT_LBUTTONDOWN and len(state["points"]) < 4:
            state["points"].append((x, y))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    while True:
        cv2.imshow(window, draw_corners(shown, state["points"], state["mouse"]))
        key = cv2.waitKey(20) & 0xFF
        if key == ord("u") and state["points"]:
            state["points"].pop()
        elif key == ord("r"):
            state["points"] = []
        elif key in (13, 10) and len(state["points"]) == 4:
            cv2.destroyWindow(window)
            # the clicks were on the shrunk image: scale back to the real frame
            return np.float32(state["points"]) / scale
        elif key == 27:
            cv2.destroyWindow(window)
            return None


def size_from_corners(corners):
    """Guess the output size from the clicked corners: average length of the
    top and bottom edges (width) and of the left and right edges (height).
    Not exact under strong perspective, but a good default."""
    c = np.float32(corners)
    top = np.linalg.norm(c[1] - c[0])
    bottom = np.linalg.norm(c[2] - c[3])
    left = np.linalg.norm(c[3] - c[0])
    right = np.linalg.norm(c[2] - c[1])
    return int(round((top + bottom) / 2)), int(round((left + right) / 2))
