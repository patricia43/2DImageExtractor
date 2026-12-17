"""
The main application: restore a planar image (poster, painting) from a video.

  1. read frames from the video (every STEP-th frame)
  2. the user chooses a reference frame and clicks the 4 poster corners
     (saved to clicks.json, so the next run can skip this step)
  3. every other frame is aligned AUTOMATICALLY to the reference:
       SIFT matches + RANSAC -> rough homography, then ECC -> fine correction
  4. frames that would spoil the result are dropped:
       too few matches, implausible homography, ECC failure,
       partly hidden (occluded), too blurry, or low ECC correlation
  5. the kept frames are fused (mean and median) and saved, together with
     the single-frame result (the reference) and a table of all decisions
  6. optional (--sr-scale 2): super-resolution. The multi-frame result
     (iterative back-projection over all kept frames) is compared with
     single-frame versions (bicubic upscaling, back-projection of 1 frame)

Run from the project root, for example:
    python scripts/run_video.py data/synthetic/astronaut_hard/video.mp4
    python scripts/run_video.py my_video.mp4 --step 2 --size 600x800
    python scripts/run_video.py data/synthetic/astronaut_hard/video.mp4 --size 512x512 \
        --original data/synthetic/astronaut_hard/original.png --zoom 150,40,160,160
    python scripts/run_video.py data/synthetic/astronaut_small/video.mp4 --step 3 --size 256x256 \
        --sr-scale 2 --original data/synthetic/astronaut_small/original.png --zoom 75,20,80,80
"""

import argparse
import csv
import json
import os

import cv2
import numpy as np

from mfr.align import ecc_find_warp
from mfr.features import detect, make_detector, match_homography
from mfr.fusion import fuse_mean, fuse_median, to_uint8
from mfr.quality import homography_is_plausible, occluded_fraction, sharpness
from mfr.rectify import rectify_homography, warp_to_canvas
from mfr.roi import select_corners, select_reference_frame, size_from_corners
from mfr.superres import iterative_back_projection
from mfr.video_io import read_frames


# ---------------------------------------------------------------------------
# Thresholds for dropping frames (tune them on your own videos)
# ---------------------------------------------------------------------------
MIN_INLIERS = 30            # fewer RANSAC inliers -> the match is unreliable
MIN_SHARPNESS_RATIO = 0.5   # sharpness below 50% of the reference -> too blurry
MAX_OCCLUDED = 0.10         # more than 10% of the poster looks different -> occluded
MIN_ECC_CC = 0.90           # lower correlation with the reference -> alignment not trustworthy


def parse_args():
    parser = argparse.ArgumentParser(description="Multi-frame restoration of a planar image from video")
    parser.add_argument("video", help="path to the MP4 file")
    parser.add_argument("--step", type=int, default=1, help="use every N-th frame")
    parser.add_argument("--size", default=None,
                        help="output size WIDTHxHEIGHT, e.g. 512x512 (default: guessed from the clicks)")
    parser.add_argument("--out", default=None, help="output folder (default: results/<video name>)")
    parser.add_argument("--reselect", action="store_true",
                        help="ignore the saved clicks.json and click again")
    parser.add_argument("--zoom", default=None,
                        help="region to zoom in the comparison image, X,Y,W,H in output pixels "
                             "(default: the central third)")
    parser.add_argument("--sr-scale", type=int, default=0,
                        help="also run super-resolution with this factor, e.g. 2 (default: off)")
    parser.add_argument("--original", default=None,
                        help="the true image (synthetic data only) -> also print PSNR/SSIM")
    return parser.parse_args()


def labeled(image, text):
    """Copy of the image with a label written on it."""
    image = image.copy()
    cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                (255, 255, 255), 2, cv2.LINE_AA)
    return image


def zoom(image, box=None):
    """Enlarge a region of the image to the full image width, so fine details
    (noise, blur) are easy to compare.
    box : (x, y, width, height) in the output image; None = the central third"""
    h, w = image.shape[:2]
    if box is None:
        box = (w // 3, h // 3, w // 3, h // 3)
    x, y, bw, bh = box
    crop = image[y:y + bh, x:x + bw]
    new_h = int(crop.shape[0] * w / crop.shape[1])
    return cv2.resize(crop, (w, new_h), interpolation=cv2.INTER_NEAREST)


def get_reference_and_corners(frames, clicks_path, reselect):
    """Load the reference frame and corners from clicks.json, or ask the user."""
    if os.path.exists(clicks_path) and not reselect:
        with open(clicks_path) as f:
            saved = json.load(f)
        positions = [index for index, _ in frames]
        if saved["frame_index"] in positions:
            print(f"Using saved clicks from {clicks_path} (use --reselect to click again)")
            return positions.index(saved["frame_index"]), np.float32(saved["corners"])
        print("Saved clicks are for a frame that is not loaded now, please click again.")

    scores = [sharpness(frame) for _, frame in frames]
    ref_pos = select_reference_frame(frames, scores)
    if ref_pos is None:
        return None, None
    corners = select_corners(frames[ref_pos][1])
    if corners is None:
        return None, None

    with open(clicks_path, "w") as f:
        json.dump({"frame_index": frames[ref_pos][0], "corners": corners.tolist()}, f, indent=2)
    print(f"Clicks saved to {clicks_path}")
    return ref_pos, corners


def main():
    args = parse_args()
    video_name = os.path.splitext(os.path.basename(args.video))[0]
    parent_name = os.path.basename(os.path.dirname(os.path.abspath(args.video)))
    out_dir = args.out or os.path.join("results", f"{parent_name}_{video_name}")
    os.makedirs(out_dir, exist_ok=True)

    # 1) read frames
    frames = read_frames(args.video, step=args.step)
    print(f"Read {len(frames)} frames from {args.video}")

    # 2) reference frame + corners
    ref_pos, corners = get_reference_and_corners(
        frames, os.path.join(out_dir, "clicks.json"), args.reselect)
    if ref_pos is None:
        print("Cancelled.")
        return
    ref_index, ref_frame = frames[ref_pos]

    if args.size:
        width, height = [int(v) for v in args.size.lower().split("x")]
    else:
        width, height = size_from_corners(corners)
    print(f"Reference frame {ref_index}, output size {width}x{height}")

    M_ref = rectify_homography(corners, width, height)
    reference = warp_to_canvas(ref_frame, M_ref, width, height)
    ref_sharpness = sharpness(reference)
    ref_area = cv2.contourArea(corners.reshape(-1, 1, 2))

    # features of the reference poster, computed once
    detector = make_detector()
    ref_kp, ref_des = detect(detector, reference)
    print(f"{len(ref_kp)} feature points on the reference poster")

    # 3) + 4) align every other frame automatically, and check its quality
    kept = [reference]              # aligned images, for fusion
    kept_frames = [ref_frame]       # original video frames, for super-resolution
    kept_homographies = [M_ref]     # frame -> canvas, for super-resolution
    rows = []
    for pos, (index, frame) in enumerate(frames):
        if pos == ref_pos:
            rows.append({"frame": index, "kept": True, "reason": "reference",
                         "inliers": "", "matches": "", "ecc_cc": "",
                         "sharpness_ratio": 1.0, "occluded": 0.0})
            continue

        row = {"frame": index, "kept": False, "reason": "", "inliers": 0, "matches": 0,
               "ecc_cc": "", "sharpness_ratio": "", "occluded": ""}
        rows.append(row)

        # rough alignment: SIFT + RANSAC, frame -> reference canvas
        kp, des = detect(detector, frame)
        M, inliers, matches = match_homography(ref_kp, ref_des, kp, des)
        row["inliers"], row["matches"] = inliers, matches
        if M is None or inliers < MIN_INLIERS:
            row["reason"] = "too few matches"
            continue
        if not homography_is_plausible(M, ref_area, width, height):
            row["reason"] = "implausible homography"
            continue

        # fine alignment: ECC against the reference, then warp ONCE
        rough = warp_to_canvas(frame, M, width, height)
        W, cc = ecc_find_warp(reference, rough)
        if W is None:
            row["reason"] = "ECC failed"
            continue
        row["ecc_cc"] = round(cc, 4)
        combined = np.linalg.inv(W) @ M
        aligned = warp_to_canvas(frame, combined, width, height)

        # quality checks
        ratio = sharpness(aligned) / ref_sharpness
        occluded = occluded_fraction(reference, aligned)
        row["sharpness_ratio"] = round(ratio, 2)
        row["occluded"] = round(occluded, 3)
        if occluded > MAX_OCCLUDED:
            row["reason"] = "occluded"
            continue
        if ratio < MIN_SHARPNESS_RATIO:
            row["reason"] = "too blurry"
            continue
        if cc < MIN_ECC_CC:
            row["reason"] = "low ECC correlation"
            continue

        row["kept"] = True
        kept.append(aligned)
        kept_frames.append(frame)
        kept_homographies.append(combined)

    n_dropped = sum(1 for r in rows if not r["kept"])
    print(f"Kept {len(kept)} frames, dropped {n_dropped}")
    for r in rows:
        if not r["kept"]:
            print(f"  dropped frame {r['frame']:4d}: {r['reason']}")

    # 5) fusion and outputs
    single = to_uint8(reference)
    mean_img = to_uint8(fuse_mean(kept))
    median_img = to_uint8(fuse_median(kept))
    cv2.imwrite(os.path.join(out_dir, "single_frame.png"), single)
    cv2.imwrite(os.path.join(out_dir, "fused_mean.png"), mean_img)
    cv2.imwrite(os.path.join(out_dir, "fused_median.png"), median_img)

    # comparison picture: labeled images on top, zoomed centers below
    pictures = [
        (single, f"single (frame {ref_index})"),
        (mean_img, f"mean ({len(kept)} frames)"),
        (median_img, f"median ({len(kept)} frames)"),
    ]
    top = np.hstack([labeled(img, text) for img, text in pictures])
    box = [int(v) for v in args.zoom.split(",")] if args.zoom else None
    bottom = np.hstack([zoom(img, box) for img, _ in pictures])
    cv2.imwrite(os.path.join(out_dir, "comparison.png"), np.vstack([top, bottom]))

    with open(os.path.join(out_dir, "frames.csv"), "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    # 6) super-resolution (optional)
    sr_results = []
    if args.sr_scale > 1:
        k = args.sr_scale
        print(f"Super-resolution x{k} ...")

        def upscale(image):
            return cv2.resize(image, (width * k, height * k), interpolation=cv2.INTER_CUBIC)

        single_bicubic = upscale(single)
        mean_bicubic = upscale(mean_img)
        # single-frame "super-resolution": back-projection with only the reference
        single_ibp = to_uint8(iterative_back_projection(
            [ref_frame], [M_ref], width, height, k, init=single_bicubic))
        # multi-frame super-resolution: back-projection with all kept frames
        multi_ibp = to_uint8(iterative_back_projection(
            kept_frames, kept_homographies, width, height, k, init=mean_bicubic))

        sr_results = [
            (single_bicubic, "single, bicubic", "sr_single_bicubic.png"),
            (single_ibp, "single, back-proj.", "sr_single_ibp.png"),
            (mean_bicubic, "mean, bicubic", "sr_mean_bicubic.png"),
            (multi_ibp, f"multi-frame SR ({len(kept)})", "sr_multi_ibp.png"),
        ]
        for image, _, filename in sr_results:
            cv2.imwrite(os.path.join(out_dir, filename), image)

        # comparison picture; the zoom box is given in low-resolution pixels
        sr_box = [v * k for v in box] if box else None
        top = np.hstack([labeled(img, text) for img, text, _ in sr_results])
        bottom = np.hstack([zoom(img, sr_box) for img, _, _ in sr_results])
        cv2.imwrite(os.path.join(out_dir, "comparison_sr.png"), np.vstack([top, bottom]))

    if args.original:
        from mfr.metrics import evaluate
        original = cv2.imread(args.original)
        to_measure = [(single, "single frame"), (mean_img, "mean"), (median_img, "median")]
        to_measure += [(image, "SR: " + text) for image, text, _ in sr_results]
        for image, name in to_measure:
            psnr, ssim, _ = evaluate(original, image)
            print(f"  {name:32s} PSNR {psnr:6.2f}   SSIM {ssim:.3f}")

    print(f"Results saved to {out_dir}")


if __name__ == "__main__":
    main()
