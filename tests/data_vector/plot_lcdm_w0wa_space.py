"""Plot the saved LSST Y1 3x2pt LCDM and w0wa Fisher projections."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np


TESTS = Path(__file__).resolve().parents[1]
FISHER = TESTS / "fisher_reference" / "3x2pt"
BLUE = "#2166ac"
RED = "#b2182b"


def _columns(path):
    with np.load(path, allow_pickle=False) as saved:
        names = saved["names"].tolist()
        values = saved["values"].copy()
    if values.shape[0] != 25 or len(names) != values.shape[1]:
        raise ValueError(f"Expected 25 complete named rows in {path}")
    return {name: values[:, index] for index, name in enumerate(names)}


def _stored_contours(ax, path, color):
    panels = json.loads(path.read_text())["panels"]["omegam"]
    if len(panels) != 2:
        raise ValueError(f"Expected 95% and 68% contours in {path}")
    for level, lines in enumerate(panels):
        for line in lines:
            points = np.asarray(line, dtype=float)
            ax.plot(points[:, 0], points[:, 1], color=color,
                    linestyle="--" if level == 0 else "-", linewidth=1.8)


def _w0_wa_contours(ax):
    reference = json.loads((FISHER / "reference.json").read_text())
    names = reference["names"]
    center = np.asarray(reference["center"], dtype=float)
    covariance = np.loadtxt(FISHER / "bounded_covariance.txt")
    indices = [names.index("w"), names.index("w0pwa")]
    transform = np.array([[1.0, 0.0], [-1.0, 1.0]])
    projected = transform @ covariance[np.ix_(indices, indices)] @ transform.T
    eigenvalues, rotation = np.linalg.eigh(projected)
    if np.any(eigenvalues <= 0.0):
        raise ValueError("The saved w0wa Fisher covariance is not positive definite")
    mean = transform @ center[indices]
    angle = np.linspace(0.0, 2.0 * np.pi, 401)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    for radius, style in ((np.sqrt(5.991464547), "--"),
                          (np.sqrt(2.295748929), "-")):
        curve = mean[:, None] + radius * rotation @ np.diag(np.sqrt(eigenvalues)) @ circle
        ax.plot(curve[0], curve[1], color=RED, linestyle=style, linewidth=1.8)


def plot(output):
    lcdm = _columns(TESTS / "nmodels_focused_example2.npz")
    w0wa = _columns(FISHER / "focused_nuisance_25.npz")
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.73, wspace=0.18)

    _stored_contours(axes[0], FISHER / "lcdm_accuracy_contours.json", BLUE)
    _stored_contours(axes[0], FISHER / "contours.json", RED)
    axes[0].scatter(lcdm["omegam"], lcdm["As_1e9"], s=28, marker="o",
                    color=BLUE, edgecolor="white", linewidth=0.3, zorder=3)
    axes[0].scatter(w0wa["omegam"], w0wa["As_1e9"], s=30, marker="D",
                    color=RED, edgecolor="white", linewidth=0.3, zorder=3)
    axes[0].set(xlabel=r"$\Omega_m$", ylabel=r"$10^9 A_s$",
                title="Matter density and primordial amplitude")

    # The proposed independent w0pwa prior keeps the existing narrow w
    # range; the shaded parallelogram is the proposed joint support.
    prior = Polygon([(-1.3, 0.0), (-1.3, 0.6), (-0.7, 0.0), (-0.7, -0.6)],
                    closed=True, facecolor="0.5", edgecolor="0.45", alpha=0.16)
    axes[1].add_patch(prior)
    _w0_wa_contours(axes[1])
    axes[1].scatter([-1.0], [0.0], s=45, marker="o", color=BLUE,
                    edgecolor="white", linewidth=0.3, zorder=3)
    axes[1].scatter(w0wa["w"], w0wa["w0pwa"] - w0wa["w"], s=30,
                    marker="D", color=RED, edgecolor="white", linewidth=0.3,
                    zorder=3)
    axes[1].axhline(0.0, color="0.8", linewidth=0.8)
    axes[1].set(xlabel=r"$w_0$", ylabel=r"$w_a$",
                title="Dark energy equation of state")

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=BLUE,
               label="ΛCDM focused, 25"),
        Line2D([0], [0], marker="D", linestyle="", color=RED,
               label="w₀wₐ HMCode Fisher focused, 25"),
        Line2D([0], [0], color="0.3", linewidth=1.8, label="68% Fisher"),
        Line2D([0], [0], color="0.3", linewidth=1.8, linestyle="--",
               label="95% Fisher"),
        Polygon([[0, 0], [1, 0], [1, 1]], facecolor="0.5", alpha=0.16,
                label="Proposed MCMC3/4 dark-energy prior"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=3, frameon=False, fontsize=9)
    fig.suptitle("LSST Y1 3×2pt: ΛCDM and w₀wₐ parameter regions", y=0.99,
                 fontsize=14)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "figures" / "lcdm_w0wa_space.png")
    plot(parser.parse_args().output)
