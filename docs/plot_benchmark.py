"""Draw docs/reid-models-{light,dark}.svg from the tables in results/."""
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
CHOSEN = "CLIP-ReID ViT-B/16"
# background, text, secondary text, grid, chosen model, other models
THEMES = {"light": ("#ffffff", "#191919", "#666666", "#e7e7e7", "#257de0", "#9a9a9a"),
          "dark": ("#191919", "#efefef", "#9c9c9c", "#303030", "#338ced", "#7d7d7d")}


def best_rows(name, key, column):
    """The best row of each model, best first."""
    rows = {}
    with open(HERE.parent / "results" / name, newline="") as f:
        for row in sorted(csv.DictReader(f), key=lambda r: -float(r[column])):
            rows.setdefault(tuple(row[k] for k in key), row)
    return [(", ".join(k), k[0], float(r[column]))
            for k, r in rows.items()]


def draw(theme):
    bg, ink, muted, grid, accent, gray = THEMES[theme]
    panels = [("Photo matching", "right person, %; average of 4 tests",
               best_rows("reid_photo_matching.csv", ("model", "trained_on"), "average_person"),
               (40, 90)),
              ("In the tracker", "IDF1, %; average of 2 recordings",
               best_rows("reid_in_tracker.csv", ("model",), "average_IDF1"), (40, 70))]
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.2), facecolor=bg)
    fig.subplots_adjust(left=.3, right=.98, top=.8, bottom=.07, wspace=.75)
    for ax, (title, note, rows, limits) in zip(axes, panels):
        ax.set_facecolor(bg)
        ax.set_xlim(*limits)
        ax.set_ylim(len(panels[0][2]) - .4, -.6)
        ax.tick_params(length=0, labelsize=9, colors=muted)
        ax.spines[:].set_visible(False)
        ax.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=9.5)
        for y, (_, model, value) in enumerate(rows):
            chosen = model == CHOSEN
            ax.axhline(y, color=grid, lw=1, zorder=0)
            ax.plot(value, y, "o", ms=9, color=accent if chosen else gray, mec=bg, zorder=3)
            ax.text(value + (limits[1] - limits[0]) * .035, y, f"{value:.1f}", va="center",
                    fontsize=10, color=ink, fontweight="bold" if chosen else "normal",
                    bbox={"fc": bg, "ec": "none", "pad": 1})
            label = ax.get_yticklabels()[y]
            label.set_color(ink)
            label.set_fontweight("bold" if chosen else "normal")
        ax.text(0, 1.075, title, transform=ax.transAxes, fontsize=12.5, fontweight="bold", color=ink)
        ax.text(0, 1.025, note, transform=ax.transAxes, fontsize=9.5, color=muted)
    fig.text(.015, .94, "CLIP-ReID is second at matching photos and best inside the tracker",
             fontsize=15, fontweight="bold", color=ink)
    fig.savefig(HERE / f"reid-models-{theme}.svg", facecolor=bg, metadata={"Date": None})
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "svg.hashsalt": "benchmark"})
    for name in THEMES:
        draw(name)
