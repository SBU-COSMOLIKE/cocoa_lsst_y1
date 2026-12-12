"""Maintainer tool: (re)create the frozen state the unit tests run on.

Running this redefines what the tests protect, so it refuses to run
without the explicit --overwrite flag. Only run it when a change to
the data vectors, n(z), covariance, examples, or likelihood defaults
is deliberate, and review the printed chi2 values before committing:
they become the new references the tests compare against.

The machinery and its documentation live in
cosmolike_core/shared_test_units/freeze.py (freeze_main lists the modes
and the stage order); this script keeps the project's data:
the generated-vector roster and the per-mask
descriptor variants.

Usage (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced):

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --overwrite

To redraw the combined accuracy figure from saved points and scores:
    python projects/lsst_y1/tests/generate_frozen_reference.py --plot-nmodels example2 --output /tmp/lsst_nmodels75.png

Incremental modes on an existing frozen state (each verifies the
state against the manifest, then re-pins it):
  --tatt-masks rewrites the per-mask descriptors;
  --baryons regenerates the feedback vectors;
  --refreeze example writes one example's frozen configuration again
    from its baseline yaml and re-evaluates only its reference chi2
    values (the data vectors and the other examples stay);
  --nmodels [example ...] computes the stored high-accuracy
    vectors of the N-random-models check (all of its examples
    when none is listed); with --changed-rows only the rows whose
    point differs from the stored archive.
  --write-focused-draws example2 draws the 25 complete coordinate rows
    from the committed Fisher summary (NMODELS_FOCUSED_FISHER; --summary
    PATH for another one): 13 inside the joint 68% Fisher region and 12
    between the joint 68% and 95% regions. It writes the new table
    digest into tests/fisher_reference/pins.json, which
    NMODELS_FOCUSED_POINT_TABLES reads. No cosmological model runs.
    tests/fisher_region.py draw calls the same function.
  --replay-focused-draws example2 reproduces the 25 complete coordinate
    rows from the saved conditional Fisher precision, center and seed.
    It checks the full prior, accepted proposal numbers and the 13
    inner and 12 shell rows without running a cosmological model.
  --nmodels-focused example2 [--mpi] adds the 25 pushed vectors for
    the joint Fisher-region check, preserving the original 50 rows.
  --replace-nmodels-rows example2 replaces the broad N-models rows whose
    CAMB sigma8 lies outside SIGMA8_WINDOW with the next fresh seeds
    inside it and pins the new table; only CAMB runs.
  --draw-nmodels-gaussians example2 [--output PATH] draws the
    Gaussian-prior columns (shear calibrations, photo-z shifts) of the
    broad N-models rows from the priors of the example yaml, with each
    row's seed, and pins the new table; --output PATH writes PATH only.
    No cosmological model runs.

The baseline yamls of the tests (tests/baseline_yamls/, listed in
cocoa_test_utils.BASELINE_YAMLS; shared_test_units/baseline_yamls.py).
These modes never touch frozen/:
  --write-baseline-yamls creates the first copies, once: each
    likelihood block with every option of its class yaml. It refuses to
    run when a copy exists (later changes are reviewed developer edits)
    and refuses a copy that would compute differently from its example.
  --check-baseline-yamls [--report-output FILE] fails on a missing
    copy, a class option a copy leaves out or a CAMB block without the
    pinned keys, then prints the settings in which each example differs
    from its copy (report only).
  --report-baseline-yamls [--report-output FILE] prints that report only.
"""

import os

# The references must be produced under the same OpenMP thread count
# the tests enforce, and before any cobaya/cosmolike import.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys

# __file__ is this script's own path; insert(0, ...) puts the tests/
# folder first on the module search path, so the import below finds
# the shim no matter where the script was launched from
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cocoa_test_utils as u

# The data vectors --overwrite regenerates:
# {descriptor dataset: (generating example, TATT flag)}.
VECTORS = {u.TATT_DATASET: ("example2", True)}

# The --mask reruns of the comparison sweeps read one frozen TATT
# dataset descriptor per scale-cut mask: identical to the base TATT
# descriptor except for its mask_file line (the entries of
# cocoa_test_utils.FASTPT_MASK_DATASETS). variant -> (base, mask).
TATT_MASK_VARIANTS = {
    "tatt_lsst_y1_M2.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M2_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_M3.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M3_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_M4.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M4_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_M5.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M5_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_M6.dataset": ("tatt_lsst_y1.dataset", "lsst_y1_M6_GGLOLAP0.05.mask"),
    "tatt_lsst_y1_ones.dataset": ("tatt_lsst_y1.dataset", "ones.mask"),
}


# the modes of the baseline yamls run before freeze_main, so they
# never reach its --overwrite path
BASELINE_MODES = (
    "--write-baseline-yamls",
    "--check-baseline-yamls",
    "--report-baseline-yamls",
)


if "__main__" == __name__:
    for mode in BASELINE_MODES:
        if mode in sys.argv:
            sys.exit(u.baseline_main(u=u, argv=sys.argv[1:]))
    sys.exit(
        u.freeze_main(
            u,
            script_file=__file__,
            usage=__doc__,
            vectors=VECTORS,
            mask_variants=TATT_MASK_VARIANTS,
        ),
    )
