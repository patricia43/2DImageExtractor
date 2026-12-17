"""
Graficul semnalelor de calitate pe cadru (experimentul E1).

Citește frames.csv (scris de run_video.py) și, opțional, ground_truth.json
(doar pentru date sintetice), apoi desenează pentru fiecare cadru:
  - claritatea relativă la referință (linie verde)
  - fracția ocluzată ESTIMATĂ de aplicație (linie portocalie)
  - fracția ocluzată REALĂ, din ground truth (linie portocalie punctată)
  - pragurile de respingere (linii orizontale subțiri)
  - cadrele greșit păstrate sau greșit respinse (marcate cu un punct și o etichetă)

Rulare din rădăcina proiectului:
    python scripts/plot_frame_quality.py results/astronaut_hard_video/frames.csv \
        --gt data/synthetic/astronaut_hard/ground_truth.json
"""

import argparse
import csv
import json
import os

import matplotlib.pyplot as plt

# Aceleași praguri ca în run_video.py
MIN_SHARPNESS_RATIO = 0.5
MAX_OCCLUDED = 0.10

TEAL = "#00897B"
ORANGE = "#C2410C"
TEXT = "#233A44"
GRID = "#D9D9D9"


def to_float(value):
    """Celulele goale din CSV (cadre respinse înainte de măsurare) devin None."""
    return float(value) if value != "" else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("frames_csv", help="frames.csv scris de run_video.py")
    parser.add_argument("--gt", default=None, help="ground_truth.json (doar date sintetice)")
    parser.add_argument("--out", default=None, help="imaginea de ieșire (implicit: lângă frames.csv)")
    args = parser.parse_args()

    with open(args.frames_csv) as f:
        rows = list(csv.DictReader(f))
    frames = [int(r["frame"]) for r in rows]
    sharpness = [to_float(r["sharpness_ratio"]) for r in rows]
    occluded = [to_float(r["occluded"]) for r in rows]
    kept = [r["kept"] == "True" for r in rows]

    fig, ax = plt.subplots(figsize=(10, 4.8), dpi=150)

    # pragurile: linii subțiri, cu valoarea scrisă lângă ele
    ax.axhline(MIN_SHARPNESS_RATIO, color=TEAL, linewidth=1, linestyle="--", alpha=0.7)
    ax.axhline(MAX_OCCLUDED, color=ORANGE, linewidth=1, linestyle="--", alpha=0.7)
    ax.text(frames[-1] + 1, MIN_SHARPNESS_RATIO, "prag claritate 0,5", color=TEAL, va="center", fontsize=9)
    ax.text(frames[-1] + 1, MAX_OCCLUDED, "prag ocluzie 0,1", color=ORANGE, va="center", fontsize=9)

    # semnalele măsurate de aplicație
    ax.plot(frames, sharpness, color=TEAL, linewidth=2, label="Claritate relativă (estimată)")
    ax.plot(frames, occluded, color=ORANGE, linewidth=2, label="Fracție ocluzată (estimată)")

    # adevărul, dacă îl avem: fracția ocluzată reală și cadrele cu blur
    mistakes = []
    if args.gt:
        with open(args.gt) as f:
            gt = {fr["index"]: fr for fr in json.load(f)["frames"]}
        true_occ = [gt[t].get("occluded_fraction", 0.0) for t in frames]
        ax.plot(frames, true_occ, color=ORANGE, linewidth=1.5, linestyle=":",
                label="Fracție ocluzată (reală)")

        # un cadru e "prost" dacă are blur sau are peste MAX_OCCLUDED din poster ascuns
        for t, k, est in zip(frames, kept, occluded):
            bad = gt[t].get("blurred", False) or gt[t].get("occluded_fraction", 0.0) > MAX_OCCLUDED
            if bad and k:
                mistakes.append((t, est, f"cadrul {t}: păstrat greșit\n"
                                         f"real {gt[t]['occluded_fraction']:.0%}, estimat {est:.0%}"))
            elif not bad and not k:
                mistakes.append((t, est, f"cadrul {t}: respins greșit"))

    # marcăm greșelile: punct pe curba portocalie + etichetă cu linie de legătură
    for t, y, text in mistakes:
        y = y if y is not None else 0.0
        ax.plot([t], [y], "o", color=TEXT, markersize=7, zorder=5)
        ax.annotate(text, xy=(t, y), xytext=(t + 10, 0.7), fontsize=9, color=TEXT,
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor=GRID),
                    arrowprops=dict(arrowstyle="-", color=TEXT, linewidth=1))

    # aspect: axe discrete, grilă orizontală fină
    ax.set_xlabel("Cadru", color=TEXT)
    ax.set_xlim(frames[0], frames[-1])
    ax.set_ylim(0, 1.25)
    ax.set_xticks(range(0, frames[-1] + 1, 10))
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT, length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.15), ncol=3, frameon=False, fontsize=9)

    fig.tight_layout()
    out = args.out or os.path.join(os.path.dirname(args.frames_csv), "frame_quality.png")
    fig.savefig(out, bbox_inches="tight")
    print(f"Grafic salvat în {out}")
    if mistakes:
        print("Greșeli marcate:", ", ".join(f"cadrul {t}" for t, _, _ in mistakes))


if __name__ == "__main__":
    main()