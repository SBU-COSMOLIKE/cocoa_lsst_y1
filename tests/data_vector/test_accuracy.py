"""Fiducial numerical-accuracy checks A0–A6 and 50-point check AX99.

For a frozen cosmology, nuisance point and survey precision P, compare
two predictions using delta chi2 = (v_pushed - v_ordinary).T @ P @
(v_pushed - v_ordinary). Each worker runs the same physical model in a
separate process. It captures the theory vector at full precision, including
the NLA or TATT prescription used by that check. The frozen observed-data
score is used only to verify that the captured vector reproduces the worker's
likelihood. It does not enter the prediction distance.

A0 changes one entry of ACCURACY_KNOBS at a time for the 3x2pt NLA
configuration. A1/A2 evaluate cosmic shear, A3/A4 evaluate 2x2pt and A5/A6
evaluate 3x2pt. In each pair the first uses NLA and the second uses TATT.
These checks report their fiducial prediction distances. The numerical
settings are defined by HIGH_ACCURACY_LIKELIHOOD and HIGH_ACCURACY_CAMB_EXTRA_ARGS.

AX99 uses the same quadratic distance at the 50 named input points in
tests/nmodels_points_example2.npz. It compares ordinary 3x2pt NLA predictions
with the stored pushed vectors and precision in tests/frozen/nmodels_example2.npz.
Its limit applies at every point.

The native integration check (TestNativeIntegrationAccuracy) is not
advisory. It keeps CAMB fixed and compares candidate settings of the
line-of-sight quadrature with a reference calculation:
  - integration_accuracy = the global level, which picks the number of
    Gauss-Legendre nodes of every radial integral;
  - integration_accuracy_ss, _gs and _gg = multipliers of the node
    count of the cosmic-shear, galaxy-galaxy lensing and galaxy
    clustering integrals alone.
The reference is level 7 with every multiplier at 1. The check
evaluates six likelihoods (cosmic shear, 2x2pt and 3x2pt, each with
NLA and TATT) at ten N-random-models points away from the fiducial,
picks the cheapest candidate with delta chi2 < 0.2 at every point,
and fails when the class yamls (likelihood/*.yaml) ship another
setting. It runs with eight OpenMP threads (the timing is part of the
selection) and is skipped at any other thread count:

    COCOA_TEST_OMP_THREADS=8 python -m pytest -s \\
        ./projects/lsst_y1/tests/data_vector/test_accuracy.py \\
        -k native_integration

Its tables and figure go to chains/native_integration;
generate_native_integration_figure.py redraws the figure.

A high-accuracy evaluation takes minutes, not seconds: the whole file
is far slower than the rest of the suite. To run only this file (from
the Cocoa/ folder, cocoa environment active, start_cocoa.sh sourced):

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_accuracy.py

and to run the rest of the suite without it:

    python -m pytest ./projects/lsst_y1/tests --ignore \\
        ./projects/lsst_y1/tests/data_vector/test_accuracy.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
import unittest

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u
# cocoa_test_utils put the core folder on the import path, so the
# shared package (largest_amplitude_ratio) resolves here
from shared_test_units.suites import nmodels_draw
from shared_test_units import projection_suites
import shared_test_units as cct
import numpy as np

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the advisory class; assigning its return value to the usual
# module-level name is what makes pytest collect it here, with
# unchanged test ids. Each roster row is (method name, advisory
# label, example, TATT flag, report label); knob_scan binds the
# example the one-knob-at-a-time scan evaluates.
TestAccuracyAdvisory = u.accuracy_suite(
    u,
    name="TestAccuracyAdvisory",
    checks=(
        (
            "test_a1_cosmic_shear_nla",
            "A1",
            "example1",
            False,
            "example1 (cosmic shear, NLA)",
        ),
        (
            "test_a2_cosmic_shear_tatt",
            "A2",
            "example1",
            True,
            "example1 (cosmic shear, TATT)",
        ),
        (
            "test_a3_2x2pt_nla",
            "A3",
            "example2_2x2pt",
            False,
            "example2_2x2pt (2x2pt, NLA)",
        ),
        (
            "test_a4_2x2pt_tatt",
            "A4",
            "example2_2x2pt",
            True,
            "example2_2x2pt (2x2pt, TATT)",
        ),
        (
            "test_a5_3x2pt_nla",
            "A5",
            "example2",
            False,
            "example2 (3x2pt, NLA)",
        ),
        (
            "test_a6_3x2pt_tatt",
            "A6",
            "example2",
            True,
            "example2 (3x2pt, TATT)",
        ),
    ),
    knob_scan="example2",
)


class TestAccuracyBoundaries(unittest.TestCase):
    """Check the accepted range of integration_accuracy, with no cosmology.

    integration_accuracy is an accuracy level, not a node count. Every
    quadrature of the shared core reads its magnitude |level| and picks
    a fixed number of Gauss-Legendre nodes from a table; level 0 already
    uses a nonzero number of nodes. Negative levels are accepted because
    the emulated-vector route of the likelihood (use_emulator = 1) asks
    for level -1, which therefore behaves as level 1.

    Most node tables stop growing at level 7 (8192 nodes). The rule of
    the cross-bin galaxy-clustering pairs grows more slowly, 128 + 64
    |level| nodes per panel, and reaches the same 8192-node cap at level
    126. init_accuracy_boost (cosmolike_core, generic_interface.cpp)
    therefore accepts [-126, 126] and exits the process outside it.

    Each trial imports the compiled project library in a separate
    process, so a refused level ends that process and not pytest.
    A failure means that guard changed: an accepted level exits, or
    +-127 is accepted or exits without the "must be in [-126, 126]"
    message.
    """

    def test_integration_levels(self):
        """Accept every level in [-126, 126]; refuse +-127 with the message."""
        from pathlib import Path
        import subprocess

        interface = Path(__file__).resolve().parents[2] / "interface"
        code = (
            "import sys\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "import cosmolike_lsst_y1_interface as ci\n"
            "ci.initial_setup()\n"
            "ci.init_accuracy_boost(accuracy_boost=1.0, "
            "integration_accuracy=int(sys.argv[2]))\n"
        )
        for level in (
            -1,
            0,
            10,
            62,
            126,
            -126,
            127,
            -127,
        ):
            with self.subTest(level=level):
                result = subprocess.run(
                    args=[
                        sys.executable,
                        "-c",
                        code,
                        str(interface),
                        str(level),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                if 126 >= abs(level):
                    self.assertEqual(
                        result.returncode,
                        0,
                        result.stderr,
                    )
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "must be in [-126, 126]",
                        result.stdout + result.stderr,
                    )


# The six likelihoods, in the order of the A-checks. Each entry names its
# frozen configuration (a key of u.EXAMPLES, which holds the MCMC example
# settings), the intrinsic-alignment model (tatt False = NLA, True = TATT)
# and the label of the figure.
NATIVE_FAMILIES = {
    "shear_nla": {
        "example": "example1",
        "tatt": False,
        "label": "cosmic shear, NLA",
    },
    "shear_tatt": {
        "example": "example1",
        "tatt": True,
        "label": "cosmic shear, TATT",
    },
    "2x2pt_nla": {
        "example": "example2_2x2pt",
        "tatt": False,
        "label": "2x2pt, NLA",
    },
    "2x2pt_tatt": {
        "example": "example2_2x2pt",
        "tatt": True,
        "label": "2x2pt, TATT",
    },
    "3x2pt_nla": {
        "example": "example2",
        "tatt": False,
        "label": "3x2pt, NLA",
    },
    "3x2pt_tatt": {
        "example": "example2",
        "tatt": True,
        "label": "3x2pt, TATT",
    },
}


def _native_points():
    """Return the ten N-random-models points of the native check.

    The named AX99 input fixes the 50 cosmologies and their actual seeds.
    Rank each group by its physical stress variable. Equal scores retain
    the order of the named input table.

    Returns:
      Ten (seed, point) pairs, drawn first and held second.
    """
    points, held = nmodels_draw(u=u, example="example2")
    table, _ = u.NMODELS_POINT_TABLES["example2"]
    with np.load(os.path.join(u.TESTS_DIR, table), allow_pickle=False) as data:
        seeds = data["seeds"].copy()
    fiducial = u.load_frozen_point("example2")
    selected = []
    print("\n  Native integration points from the AX99 input table:", flush=True)
    for group in (False, True):
        scores = []
        for index, point in enumerate(points):
            if held[index] == group:
                if group:
                    score = point["LSST_A1_2"]
                else:
                    score = cct.largest_amplitude_ratio(point=point, fiducial=fiducial)
                scores.append((score, index))
        assert len(scores) == 25
        for score, index in sorted(scores, key=lambda row: -row[0])[:5]:
            seed = int(seeds[index])
            point = points[index]
            print(
                f"    seed {seed}: held {group}, Omega_m {point['omegam']:.4f}, "
                f"n_s {point['ns']:.4f}, stress score {score:.3f}",
                flush=True,
            )
            selected.append((seed, point))
    return selected


def plot_native_integration(directory):
    """Redraw the native quadrature figure from saved survey results."""
    from shared_test_units.figures import plot_native_integration as draw

    draw(
        directory=directory,
        families=NATIVE_FAMILIES,
        n_candidates=len(projection_suites.NATIVE_CANDIDATES),
        tolerance=u.CHI2_TOLERANCE,
    )


TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="LSST Y1",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
)


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    unittest.main(verbosity=2)
