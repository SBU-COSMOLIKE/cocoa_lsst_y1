"""Accuracy advisory checks A1-A6: default vs high-accuracy settings.

Every reference in this suite is computed with the examples' default
numerical settings. These checks answer: how much numerical error do
those defaults carry? Each one re-evaluates a frozen configuration at
its frozen point with the numerical knobs pushed far beyond the
defaults (cosmolike: accuracyboost 3, internal_accuracyboost 2,
integration_accuracy 10, lmax 200000, kmax_boltzmann 40; CAMB:
AccuracyBoost 2.0, k_per_logint 50, kmax 50; the exact values live in
cocoa_test_utils.HIGH_ACCURACY_*) and reports

    delta chi2 = chi2(high accuracy) - chi2(default, frozen)

There is no pass/fail: how much numerical error an analysis tolerates
is a judgment call. The six checks cover the three probes with both
IA models:

  A1. cosmic shear (example1), NLA      A2. cosmic shear, TATT
  A3. 2x2pt (example2_2x2pt), NLA       A4. 2x2pt, TATT
  A5. 3x2pt (example2), NLA             A6. 3x2pt, TATT

The TATT checks evaluate against the TATT-generated data vector
(frozen/data/tatt_lsst_y1.dataset, written at freeze time), so the
chi2 sits at a minimum and the delta is a stable, quadratic response
instead of a linear one.

Before the all-knobs checks, one scan (K) evaluates each accuracy
knob alone on the example2 NLA configuration, so a large all-knobs
delta can be attributed to the knob causing it. The scan includes
accuracyboost 5 as a stress knob: in desy1xplanck that boost breaks
the interface instead of refining it (a suspected fixed-size table),
and the one-at-a-time delta is what tells such cases apart.

One check extends the scan beyond the fiducial: the N-random-models
check evaluates the same kind of delta at 50 fixed points across the
prior (seed 137 + m for model m; the draw settings are NMODELS_BOX,
NMODELS_HOLD and NMODELS_AMPLITUDE_CUT in cocoa_test_utils.py). The
pushed-settings vectors of those points are stored in
frozen/nmodels_example2.npz, so the check builds one model at the
default settings and compares its 50 vectors with them (see
test_ax99_nmodels). Another cosmology or prior means regenerating
the stored vectors:

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --nmodels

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


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    unittest.main(verbosity=2)
