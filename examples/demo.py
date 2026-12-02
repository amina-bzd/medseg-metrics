"""Make the README figure: a synthetic 3D case where one stray blob shows why HD95 exists.

Run from the repo root:  python examples/demo.py
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy import ndimage

from medseg_metrics import evaluate_binary, surface_distances

GT_COLOR, PRED_COLOR = "#257de0", "#f47230"
INK, MUTED = "#191919", "#666666"


def ellipsoid(shape, centre, radii):
    grid = np.ogrid[tuple(slice(0, n) for n in shape)]
    return sum(((g - c) / r) ** 2 for g, c, r in zip(grid, centre, radii, strict=True)) <= 1.0


def make_case(shape=(64, 64, 64)):
    rng = np.random.default_rng(7)
    gt = ellipsoid(shape, (32, 32, 32), (14, 20, 16))
    pred = ellipsoid(shape, (32, 34, 31), (14, 21, 15))
    pred[30:35, 6:11, 8:13] = True  # a false-positive blob far from the organ
    image = ndimage.gaussian_filter(rng.normal(0, 1, shape), 1.0) * 0.35 + gt * 1.0
    return image, pred, gt


OUT = Path(__file__).resolve().parents[1] / "docs" / "demo.png"


def main(out: Path = OUT):
    image, pred, gt = make_case()
    spacing = (1.0, 1.0, 1.0)
    res = evaluate_binary(pred, gt, spacing, metrics=["dice", "hd", "hd95", "assd"])
    d_pg, d_gp = surface_distances(pred, gt, spacing)

    plt.rcParams.update({"font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK})
    fig, (ax_img, ax_hist) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.25]})

    z = 32
    ax_img.imshow(image[z], cmap="gray", interpolation="nearest")
    ax_img.contour(gt[z], levels=[0.5], colors=GT_COLOR, linewidths=2)
    ax_img.contour(pred[z], levels=[0.5], colors=PRED_COLOR, linewidths=2)
    ax_img.plot([], [], color=GT_COLOR, lw=2, label="Ground truth")
    ax_img.plot([], [], color=PRED_COLOR, lw=2, label="Prediction")
    ax_img.legend(loc="lower right", frameon=True, fontsize=9)
    ax_img.annotate(
        "false-positive blob",
        xy=(13.5, 10),
        xytext=(18, 6),
        color="white",
        fontsize=9,
        va="center",
        arrowprops={"arrowstyle": "->", "color": "white"},
    )
    ax_img.set_title(f"Synthetic case, slice {z}", color=INK, loc="left")
    ax_img.set_axis_off()

    bins = np.linspace(0, max(d_pg.max(), d_gp.max()) + 1, 40)
    ax_hist.hist(d_gp, bins=bins, histtype="step", lw=2, color=GT_COLOR, label="Ground truth → prediction")
    ax_hist.hist(d_pg, bins=bins, histtype="step", lw=2, color=PRED_COLOR, label="Prediction → ground truth")
    for value, name in ((res["hd95"], "HD95"), (res["hd"], "HD")):
        ax_hist.axvline(value, color=MUTED, lw=1, ls="--")
        ax_hist.text(value, ax_hist.get_ylim()[1] * 0.92, f" {name} {value:.1f} mm", color=INK, fontsize=9)
    ax_hist.set_yscale("log")
    ax_hist.set_xlabel("Distance to the other surface (mm)")
    ax_hist.set_ylabel("Surface voxels (log scale)")
    ax_hist.spines[["top", "right"]].set_visible(False)
    ax_hist.legend(frameon=False, fontsize=9, loc="center right")
    ax_hist.set_title(
        f"Dice {res['dice']:.3f}   ASSD {res['assd']:.2f} mm   "
        f"HD95 {res['hd95']:.1f} mm   HD {res['hd']:.1f} mm",
        color=INK,
        loc="left",
    )

    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, facecolor="white")
    print(f"Saved {out}")
    print({k: round(v, 3) for k, v in res.items()})


if __name__ == "__main__":
    main()
