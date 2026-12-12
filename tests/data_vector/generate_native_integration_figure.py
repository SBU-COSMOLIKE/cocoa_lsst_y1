"""Redraw the native integration figure from a saved selection table.

It draws native_integration_candidates.png and .pdf from the table
native_integration_selection.txt (written by test_accuracy.py) alone; no
likelihood is evaluated. The figure and a copy of the table go to --output
(default projects/lsst_y1/chains/generate_native_integration_figure/).

Run from the Cocoa/ folder with start_cocoa.sh sourced:

    python ./projects/lsst_y1/tests/data_vector/generate_native_integration_figure.py \\
        [TABLE_DIR] [--output ./projects/lsst_y1/tests/data_vector/figures]

TABLE_DIR defaults to tests/data_vector/figures (the published table);
--output with that folder redraws the published figure.
"""

import argparse
import os
import shutil
import sys

# The published table and figure live in figures/ beside this script; a
# redraw goes to the project's chains/ folder unless --output names
# another folder. Every path is resolved from this file, so the script
# runs from any working directory.
DATA_VECTOR = os.path.dirname(os.path.abspath(__file__))
PUBLISHED = os.path.join(DATA_VECTOR, "figures")
OUTPUT = os.path.join(
    os.path.dirname(os.path.dirname(DATA_VECTOR)),
    "chains",
    "generate_native_integration_figure",
)
TABLE = "native_integration_selection.txt"
sys.path.insert(0, DATA_VECTOR)
import test_accuracy

if "__main__" == __name__:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "directory",
        nargs="?",
        default=PUBLISHED,
        help=f"folder of {TABLE} (default: the published table in "
             "tests/data_vector/figures)",
    )
    parser.add_argument(
        "--output",
        default=OUTPUT,
        help="folder of the figure (default: chains/"
             "generate_native_integration_figure in the project; "
             "tests/data_vector/figures redraws the published figure)",
    )
    args = parser.parse_args()
    table = os.path.join(args.directory, TABLE)
    if not os.path.isfile(table):
        raise SystemExit(f"{table} does not exist; name the folder of a "
                         "native integration selection table")
    # the shared drawing function reads the table from the folder it
    # draws into, so the table is copied beside the figure first (the
    # folder then holds the figure and the table it was drawn from)
    os.makedirs(args.output, exist_ok=True)
    copy = os.path.join(args.output, TABLE)
    same = os.path.isfile(copy) and os.path.samefile(table, copy)
    if not same:
        shutil.copyfile(table, copy)
    test_accuracy.plot_native_integration(directory=args.output)
    print(f"wrote native_integration_candidates.png and .pdf in {args.output}")
