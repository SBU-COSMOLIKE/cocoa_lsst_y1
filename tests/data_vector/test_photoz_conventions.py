"""Unit test: the runtime n(z) photo-z conventions.

Two likelihood keys (default 0) set how the n(z) tables are read:
photoz_interpolation_type (0 cubic spline, 1 linear, 2+ Steffen monotone)
and photoz_zmid_convention (0: the z column holds left bin edges, 1: bin
centers). In one process the test evaluates the frozen cosmic-shear
fiducial at the default, each alternative and the default again: every
alternative must give delta chi2 = delta^T C^-1 delta > 0 against the
default, and the return must reproduce the first vector, so the n(z)
caches must rebuild on a runtime flag change.

To run (from the Cocoa/ folder, start_cocoa.sh sourced):

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_photoz_conventions.py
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
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, with unchanged test ids.
TestPhotozConventions = u.photoz_conventions_suite(
    u, name="TestPhotozConventions")

# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    unittest.main(verbosity=2)
