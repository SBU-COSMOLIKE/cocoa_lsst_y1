"""Plot LSST Y1 LCDM and prior-compatible w0wa Fisher projections."""

from argparse import ArgumentParser
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon
import numpy as np
from scipy.stats import chi2
import yaml


TESTS = Path(__file__).resolve().parents[1]
FISHER = TESTS / "fisher_reference" / "3x2pt"
BLUE = "#2166ac"
RED = "#b2182b"
SEED = 137
W0PWA_PRIOR = (-1.3, -0.7)  # Proposed independent MCMC4 prior.
EE2_WA_SUPPORT = (-0.7, 0.5)
BIAS_FIDUCIAL = (1.72716, 1.65168, 1.61423, 1.92886, 2.11633)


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
    reference = json.loads((FISHER / "reference.json").read_text())
    names = reference["names"]
    center = np.asarray(reference["center"], dtype=float)
    covariance = np.loadtxt(FISHER / "bounded_covariance.txt")
    if covariance.shape != (len(names), len(names)):
        raise ValueError("Saved Fisher covariance does not match its parameter names")
    # Compare widths at a common fiducial. The saved w0wa forecast itself was
    # evaluated at w = w0pwa = -0.9; shifting it does not recompute that Fisher.
    center[names.index("w")] = -1.0
    center[names.index("w0pwa")] = -1.0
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


def _prior_valid_proposals(names, center, covariance):
    """Draw 25 full Fisher proposals accepted by the proposed MCMC4 priors."""
    example = yaml.safe_load((TESTS.parent / "mcmc" / "EXAMPLE_MCMC4.yaml").read_text())
    prior = example["params"]
    bounds = []
    for name in names:
        if name == "w0pwa":
            bounds.append(W0PWA_PRIOR)
            continue
        specification = prior[name].get("prior")
        if specification is None:
            raise ValueError(f"Fisher coordinate {name} is not sampled by MCMC4")
        bounds.append((specification.get("min", -np.inf),
                       specification.get("max", np.inf)))
    lower, upper = np.asarray(bounds, dtype=float).T
    cholesky = np.linalg.cholesky(covariance)
    radius_sq = chi2.ppf(0.95, df=len(names))
    indices = {name: index for index, name in enumerate(names)}
    random = np.random.default_rng(SEED)
    accepted = []
    for _ in range(100):
        standard = random.normal(size=(4096, len(names)))
        values = center + standard @ cholesky.T
        valid = (standard * standard).sum(axis=1) <= radius_sq
        valid &= np.all((values >= lower) & (values <= upper), axis=1)
        wa = values[:, indices["w0pwa"]] - values[:, indices["w"]]
        valid &= (EE2_WA_SUPPORT[0] <= wa) & (wa <= EE2_WA_SUPPORT[1])
        # These are the two external prior cuts in EXAMPLE_MCMC4.yaml.
        baryon_density = values[:, indices["omegab"]] * (
            values[:, indices["H0"]] / 100.0) ** 2
        valid &= baryon_density < 0.035
        amplitude = np.maximum.reduce([
            (values[:, indices["As_1e9"]] / 2.1)
            * (values[:, indices[f"LSST_B1_{bin_index}"]] / bias) ** 2
            for bin_index, bias in enumerate(BIAS_FIDUCIAL, start=1)
        ])
        valid &= amplitude <= 8.0
        accepted.extend(values[valid][:25 - len(accepted)])
        if len(accepted) == 25:
            break
    if len(accepted) != 25:
        raise RuntimeError("Could not draw 25 prior-compatible Fisher proposals")
    result = np.asarray(accepted)
    if not np.all((result >= lower) & (result <= upper)):
        raise AssertionError("A displayed point violates a parameter prior")
    return result


def plot(output):
    lcdm = _columns(TESTS / "nmodels_focused_example2.npz")
    names, center, covariance = _fisher_inputs()
    values = _prior_valid_proposals(names, center, covariance)
    w0wa = {name: values[:, index] for index, name in enumerate(names)}
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.12, top=0.73, wspace=0.18)

    _stored_contours(axes[0], FISHER / "lcdm_accuracy_contours.json", BLUE)
    _gaussian_contours(axes[0], names, center, covariance,
                       ("omegam", "As_1e9"), np.eye(2), RED)
    axes[0].scatter(lcdm["omegam"], lcdm["As_1e9"], s=28, marker="o",
                    color=BLUE, edgecolor="white", linewidth=0.3, zorder=3)
    axes[0].scatter(w0wa["omegam"], w0wa["As_1e9"], s=30, marker="D",
                    color=RED, edgecolor="white", linewidth=0.3, zorder=3)
    axes[0].set(xlabel=r"$\Omega_m$", ylabel=r"$10^9 A_s$",
                title="Matter density and primordial amplitude")

    # The proposed example 4 joint prior is clipped at EE2's wa <= 0.5.
    prior = Polygon([(-1.3, 0.0), (-1.3, 0.5), (-1.2, 0.5),
                     (-0.7, 0.0), (-0.7, -0.6)],
                    closed=True, facecolor="0.5", edgecolor="0.45", alpha=0.16)
    axes[1].add_patch(prior)
    _gaussian_contours(axes[1], names, center, covariance,
                       ("w", "w0pwa"),
                       np.array([[1.0, 0.0], [-1.0, 1.0]]), RED)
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
               label="w₀wₐ prior-valid Fisher proposals, 25"),
        Line2D([0], [0], color="0.3", linewidth=1.8, label="68% Fisher"),
        Line2D([0], [0], color="0.3", linewidth=1.8, linestyle="--",
               label="95% Fisher"),
        Polygon([[0, 0], [1, 0], [1, 1]], facecolor="0.5", alpha=0.16,
                label="Proposed example 4 prior within EE2 support"),
    ]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.94),
               ncol=3, frameon=False, fontsize=9)
    fig.suptitle("LSST Y1 3×2pt: ΛCDM and w₀wₐ parameter regions", y=0.99,
                 fontsize=14)
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(output.with_name(output.stem + "_prior_points.npz"),
                        names=np.asarray(names), values=values, seed=SEED)
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(output)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--output", type=Path,
                        default=Path(__file__).parent / "figures" / "lcdm_w0wa_space.png")
    plot(parser.parse_args().output)
