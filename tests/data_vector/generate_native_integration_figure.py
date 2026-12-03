"""Redraw the native integration figure from a saved selection table.

The native integration check (test_accuracy.py,
TestNativeIntegrationAccuracy) writes native_integration_selection.txt:
one row per candidate quadrature setting with the largest delta chi2 of
each likelihood against the level-7 reference, the CosmoLike time per
evaluation and the selection flags. This script draws
native_integration_candidates.png and .pdf from that table alone, with
plot_native_integration of test_accuracy.py; no likelihood is evaluated.

To run (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced), with the published table in
tests/data_vector/figures:

    python ./projects/lsst_y1/tests/data_vector/generate_native_integration_figure.py

or with the table of a fresh test run:

    python ./projects/lsst_y1/tests/data_vector/generate_native_integration_figure.py \\
        ./projects/lsst_y1/chains/native_integration
"""

import os
import sys

# The figure and the published table live in figures/ beside this script.
# Resolve the folder from this file so the script runs from any working
# directory.
DATA_VECTOR = os.path.dirname(os.path.abspath(__file__))
PUBLISHED = os.path.join(DATA_VECTOR, "figures")
sys.path.insert(0, DATA_VECTOR)
import test_accuracy

if "__main__" == __name__:
    # sys.argv[1], when given, names the folder of a fresh table
    directory = PUBLISHED
    if 2 == len(sys.argv):
        directory = sys.argv[1]
    elif 2 < len(sys.argv):
        raise SystemExit(
            f"expected at most one argument (a folder), got {sys.argv[1:]}")
    test_accuracy.plot_native_integration(directory=directory)
    print(f"wrote native_integration_candidates.png and .pdf in {directory}")
