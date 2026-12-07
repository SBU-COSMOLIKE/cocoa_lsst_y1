"""Plot LSST Y1 LCDM and matched, prior-valid w0wa Fisher projections."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Figure style of the whole notebook: the shared plotting functions never change
# rcParams, so these lines set every font, tick and grid default.
matplotlib.rcParams['mathtext.fontset'] = 'stix'
matplotlib.rcParams['font.family'] = 'STIXGeneral'
matplotlib.rcParams['mathtext.rm'] = 'Bitstream Vera Sans'
matplotlib.rcParams['mathtext.it'] = 'Bitstream Vera Sans:italic'
matplotlib.rcParams['mathtext.bf'] = 'Bitstream Vera Sans:bold'
matplotlib.rcParams['xtick.bottom'] = True
matplotlib.rcParams['xtick.top'] = False
matplotlib.rcParams['ytick.right'] = False
matplotlib.rcParams['axes.edgecolor'] = 'black'
matplotlib.rcParams['axes.linewidth'] = '1.0'
matplotlib.rcParams['axes.labelsize'] = 'medium'
matplotlib.rcParams['axes.grid'] = True
matplotlib.rcParams['grid.linewidth'] = '0.0'
matplotlib.rcParams['grid.alpha'] = '0.18'
matplotlib.rcParams['grid.color'] = 'lightgray'
matplotlib.rcParams['legend.labelspacing'] = 0.77
matplotlib.rcParams['savefig.bbox'] = 'tight'
matplotlib.rcParams['savefig.format'] = 'pdf'
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
from scipy.stats import chi2


TESTS = Path(__file__).resolve().parents[1]
LCDM_FISHER = TESTS / "fisher_reference" / "3x2pt"
W0WA_FISHER = TESTS / "fisher_reference" / "mcmc_w0wa" / "3x2pt"
BLUE = "#0072B2"
ORANGE = "#E69F00"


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


def _fisher_inputs():
    reference = json.loads((W0WA_FISHER / "reference.json").read_text())
    if reference["quality"] != "converged" or not reference["sampling_valid"]:
        raise ValueError("Require the certified, converged w0wa Fisher reference")
    names = reference["names"]
    center = np.asarray(reference["center"], dtype=float)
    covariance = np.loadtxt(W0WA_FISHER / "bounded_covariance.txt")
    if covariance.shape != (len(names), len(names)):
        raise ValueError("Saved Fisher covariance does not match its parameter names")
    for name, expected in (("w", -1.0), ("w0pwa", -1.0),
                           ("omegam", 0.3), ("As_1e9", 2.1)):
        if center[names.index(name)] != expected:
            raise ValueError(f"The w0wa Fisher center differs at {name}")
    return names, center, covariance


def _gaussian_contours(ax, names, center, covariance, coordinates, transform, color):
    indices = [names.index(name) for name in coordinates]
    projected = transform @ covariance[np.ix_(indices, indices)] @ transform.T
    eigenvalues, rotation = np.linalg.eigh(projected)
    if np.any(eigenvalues <= 0.0):
        raise ValueError("The saved Fisher covariance is not positive definite")
    mean = transform @ center[indices]
    angle = np.linspace(0.0, 2.0 * np.pi, 401)
    circle = np.vstack([np.cos(angle), np.sin(angle)])
    for probability, style in ((0.95, "--"), (0.68, "-")):
        radius = np.sqrt(chi2.ppf(probability, df=2))
        curve = mean[:, None] + radius * rotation @ np.diag(np.sqrt(eigenvalues)) @ circle
        ax.plot(curve[0], curve[1], color=color, linestyle=style, linewidth=1.8)


def _focused_points(names):
    path = W0WA_FISHER / "focused_25_joint.txt"
    header = path.read_text().splitlines()[0].lstrip("# ").split()
    values = np.loadtxt(path, ndmin=2)
    if header != names or values.shape != (25, len(names)):
        raise ValueError("Require all 25 named rows of the matched w0wa bank")
    return values


def plot(output):
    lcdm = _columns(TESTS / "nmodels_focused_example2.npz")
    names, center, covariance = _fisher_inputs()
    values = _focused_points(names)
    w0wa = {name: values[:, index] for index, name in enumerate(names)}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.73, wspace=0.18)

    _stored_contours(axes[0], LCDM_FISHER / "lcdm_accuracy_contours.json", BLUE)
    _gaussian_contours(axes[0], names, center, covariance,
                       ("omegam", "As_1e9"), np.eye(2), ORANGE)
    axes[0].scatter(lcdm["omegam"], lcdm["As_1e9"], s=28, marker="o",
                    color=BLUE, edgecolor="white", linewidth=0.3, zorder=3)
    axes[0].scatter(w0wa["omegam"], w0wa["As_1e9"], s=30, marker="D",
                    color=ORANGE, edgecolor="white", linewidth=0.3, zorder=3)
    axes[0].set(xlabel=r"$\Omega_m$", ylabel=r"$10^9 A_s$",
                title="Matter density and primordial amplitude")

    # Independent w0 and w0+wa bounds form a parallelogram in this plane.
    prior = Polygon([(-2.0, -1.0), (-2.0, 1.6),
                     (-0.01, -0.39), (-0.01, -2.99)],
                    closed=True, facecolor="0.5", edgecolor="0.45", alpha=0.16)
    axes[1].add_patch(prior)
    _gaussian_contours(axes[1], names, center, covariance,
                       ("w", "w0pwa"),
                       np.array([[1.0, 0.0], [-1.0, 1.0]]), ORANGE)
    axes[1].scatter([-1.0], [0.0], s=45, marker="o", color=BLUE,
                    edgecolor="white", linewidth=0.3, zorder=3)
    axes[1].scatter(w0wa["w"], w0wa["w0pwa"] - w0wa["w"], s=30,
                    marker="D", color=ORANGE, edgecolor="white", linewidth=0.3,
                    zorder=3)
    axes[1].axhline(0.0, color="0.8", linewidth=0.8)
    axes[1].set(xlabel=r"$w_0$", ylabel=r"$w_a$",
                title="Dark energy equation of state")
    axes[1].set_xlim(-1.75, -0.25)
    axes[1].set_ylim(-1.8, 1.5)

    handles = [
        Line2D([0], [0], marker="o", linestyle="", color=BLUE,
               label="ΛCDM focused, 25"),
        Line2D([0], [0], marker="D", linestyle="", color=ORANGE,
               label=r"$w_0w_a$ focused, 25"),
        Line2D([0], [0], color="0.3", linewidth=1.8, label="68% Fisher"),
        Line2D([0], [0], color="0.3", linewidth=1.8, linestyle="--",
               label="95% Fisher"),
        Polygon([[0, 0], [1, 0], [1, 1]], facecolor="0.5", alpha=0.16,
                label="CAMB + HMCode prior (visible portion)"),
    ]
    legend = fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
                        ncol=3, frameon=False, fontsize=9)
    fig.suptitle(r"LSST Y1 3×2pt: ΛCDM and $w_0w_a$ parameter regions", y=0.99,
                 fontsize=14)
    fig.canvas.draw()
    for axis in axes:
        if legend.get_window_extent().overlaps(axis.get_window_extent()):
            raise ValueError("The legend overlaps a parameter panel")
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_name(output.stem + "_focused_points.npz"),
                        names=np.asarray(names), values=values)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "figures" / "lcdm_w0wa_space.png")
    plot(parser.parse_args().output)
