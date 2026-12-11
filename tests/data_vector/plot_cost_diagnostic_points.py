"""Draw the points of the complete-model cost diagnostic.

The diagnostic scores its candidate settings at one point (the star)
and times them over ten other points (the dots). Both come from the
published record figures/accuracy_diagnostic/diagnostic.json, which
stores their full coordinates ("target" and "timing_points"). The gray
regions are the 68% and 95% regions of the 3x2pt Fisher forecast
(tests/fisher_reference/3x2pt), as in Figure 1; the shaded bands are
what the prior excludes. The diagnostic runs in LCDM, so the panels
leave out w0 and w0 + wa.

Output: tests/data_vector/figures/accuracy_diagnostic/points.png.

To run (from the Cocoa/ folder, cocoa environment active):

    python projects/PROJECT/tests/data_vector/plot_cost_diagnostic_points.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import numpy as np
from getdist import plots
from getdist.gaussian_mixtures import GaussianND
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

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

# The prior box and its caps, read the way Figure 1 reads them.
from plot_test_points import allowed_region, EXCLUDED_COLOR

HERE = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(HERE)
RECORD = os.path.join(HERE, "figures", "accuracy_diagnostic", "diagnostic.json")
FISHER = os.path.join(TESTS, "fisher_reference", "3x2pt")

# The panel parameters and labels: the LCDM cosmology and the NLA pair,
# found by suffix (..._A1_1, ..._A1_2).
COSMOLOGY = (("omegam", r"\Omega_m"), ("As_1e9", r"10^9 A_s"), ("ns", r"n_s"),
             ("H0", r"H_0"), ("omegab", r"\Omega_b"))

# Okabe-Ito colors: the scored point a vermillion star, the timing
# points blue circles.
TARGET_COLOR = "#D55E00"
TIMING_COLOR = "#0072B2"


def main():
    """Draw the scored point and the ten timing points over the 3x2pt Fisher regions."""
    # Step 1: the points of the published record.
    with open(RECORD) as stream:
        record = json.load(stream)
    target = record["target"]
    timing = record["timing_points"]

    # Step 2: the panel parameters, cosmology first, then the NLA pair.
    params = [name for name, _ in COSMOLOGY if name in target]
    labels = [label for name, label in COSMOLOGY if name in target]
    for suffix, label in (("_A1_1", "A_1^1"), ("_A1_2", "A_1^2")):
        match = [name for name in target if name.endswith(suffix)]
        if 1 == len(match):
            params.append(match[0])
            labels.append(label)

    # Step 3: the 3x2pt Fisher region, marginalized to the panel parameters.
    with open(os.path.join(FISHER, "reference.json")) as stream:
        reference = json.load(stream)
    names = reference["names"]
    index = [names.index(p) for p in params]
    center = np.asarray(reference["center"], dtype=float)[index]
    covariance = np.loadtxt(os.path.join(FISHER, "bounded_covariance.txt"))
    covariance = covariance[np.ix_(index, index)]
    gauss = GaussianND(center, covariance, names=params, labels=labels)

    # Step 4: axis ranges that hold every point and the Fisher 95% region,
    # cut at the prior box.
    star = np.array([target[p] for p in params])
    dots = np.array([[row[p] for p in params] for row in timing])
    sigma = np.sqrt(np.diag(covariance))
    raw, box, _ = allowed_region(FISHER)
    limits = {}
    for k, p in enumerate(params):
        low = min(star[k], dots[:, k].min(), center[k] - 2.5 * sigma[k])
        high = max(star[k], dots[:, k].max(), center[k] + 2.5 * sigma[k])
        pad = 0.12 * (high - low)
        limits[p] = (low - pad, high + pad)
        if p in raw:
            limits[p] = (max(limits[p][0], raw[p][0]), min(limits[p][1], raw[p][1]))

    # Step 5: the Fisher regions in the lower triangle, the diagonal hidden.
    g = plots.get_subplot_plotter(width_inch=7)
    g.settings.axes_fontsize = 9
    g.settings.axes_labelsize = 12
    g.triangle_plot([gauss], params, filled=True, contour_colors=["gray"],
                    param_limits=limits)
    n = len(params)
    for i in range(n):
        g.subplots[i, i].set_visible(False)

    # Step 6: the excluded regions, then the points.
    for i in range(1, n):
        for j in range(i):
            ax = g.subplots[i, j]
            x, y = params[j], params[i]
            for name, (low, high), axis in ((x, limits[x], "x"), (y, limits[y], "y")):
                if name not in box:
                    continue
                for a, b in ((low, box[name][0]), (box[name][1], high)):
                    if b > a:
                        span = ax.axvspan if "x" == axis else ax.axhspan
                        span(a, b, color=EXCLUDED_COLOR, alpha=0.18, lw=0, zorder=0)
            ax.scatter(dots[:, j], dots[:, i], s=16, marker="o",
                       color=TIMING_COLOR, edgecolors="none", zorder=6)
            ax.scatter(star[j], star[i], s=140, marker="*",
                       color=TARGET_COLOR, edgecolors="none", zorder=7,
                       clip_on=False)
            ax.set_xlim(limits[x])
            ax.set_ylim(limits[y])

    # Step 7: one legend in the empty upper triangle.
    for legend in list(g.fig.legends):
        legend.remove()
    handles = [Patch(color="gray", alpha=0.6, label="3×2pt Fisher 68% and 95%"),
               Line2D([], [], ls="none", marker="*", markersize=13, color=TARGET_COLOR,
                      label=f"scored point ({record['point_label']})"),
               Line2D([], [], ls="none", marker="o", color=TIMING_COLOR,
                      label="10 timing points"),
               Patch(color=EXCLUDED_COLOR, alpha=0.18, label="excluded by the prior")]
    g.fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(0.98, 0.98),
                 frameon=False, fontsize=11)
    output = os.path.join(HERE, "figures", "accuracy_diagnostic", "points.png")
    g.fig.savefig(output, dpi=150, bbox_inches="tight")
    print(f"wrote {output}", flush=True)


if "__main__" == __name__:
    main()
