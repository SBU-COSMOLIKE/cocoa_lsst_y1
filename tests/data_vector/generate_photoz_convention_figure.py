"""Draw the photo-z convention figures.

The machinery is cosmolike_core/shared_test_units/figures.py
(photoz_convention_figures); this script keeps the survey binning, the
scale-cut mask and the panel grid. Run from the Cocoa/ folder with
start_cocoa.sh sourced:

    python ./projects/lsst_y1/tests/data_vector/generate_photoz_convention_figure.py

The two PNGs go to projects/lsst_y1/chains/generate_photoz_convention_figure/.
To redraw the published PNGs, add
--output-dir ./projects/lsst_y1/tests/data_vector/figures.
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process
# (4 threads, the count the frozen references were generated with)
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys

# The shared harness and frozen inputs live one folder above, in tests/.
# By default the figures go to the project's chains/ folder, which git
# does not track; the published PNGs in figures/ beside this script change
# only when --output-dir names that folder. Every path is resolved from
# this script, so it can be launched from any working directory.
DATA_VECTOR = os.path.dirname(os.path.abspath(__file__))
TESTS = os.path.dirname(DATA_VECTOR)
OUTPUT = os.path.join(
    os.path.dirname(TESTS),
    "chains",
    "generate_photoz_convention_figure",
)
sys.path.insert(0, TESTS)
import cocoa_test_utils as u

# shared_test_units.figures imports matplotlib, which the test shim must
# never pull in; the figure scripts import it directly instead (the
# shim import above already put the core folder on the module path)
from shared_test_units import figures as figs

if "__main__" == __name__:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        default=OUTPUT,
        help="folder for the two PNGs (default: chains/"
             "generate_photoz_convention_figure in the project; "
             "tests/data_vector/figures redraws the published PNGs)",
    )
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    figs.photoz_convention_figures(
        u,
        out_dir=args.output_dir,
        kind="real",
        # 5 source bins, 26 log-spaced angular bins between the two
        # theta [arcmin] values, the scale-cut mask of the frozen contract, and
        # the (rows, columns) panel grid the source pairs fill
        ntomo=5,
        nlen=26,
        x_min=2.5,
        x_max=900.0,
        mask_file=os.path.join(
            TESTS,
            "frozen",
            "data",
            "lsst_y1_M1_GGLOLAP0.05.mask",
        ),
        grid=(3, 5),
    )
