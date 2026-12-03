"""Baryonic feedback drift tests and the EMUL2 provider check.

The class these tests live in is built by the shared factory
baryon_drift_suite (cosmolike_core/cocoa_testing_suites.py), and what
each test means physically is documented in the cosmolike_core
README's shared data-vector checks, baryonic-feedback section. In
short: each test evaluates this project's example1 configuration
(cosmic shear, NLA) with the bfmt theory block computing one feedback
method, against that method's frozen data vector (written at freeze
time by generate_frozen_reference.py --baryons, when the chi2 against
it was zero by construction), so the assertion

    chi2 <= chi2_tolerance

pins the whole feedback pipeline against drift. The methods and their
fixed parameter points live in cocoa_test_utils.BARYON_METHODS and
BARYON_POINT_OVERRIDES.

The EMUL2 check uses an injected theory block to isolate how the likelihood
applies the factors to nonlinear power and handles an invalid result.

One evaluation per drift test: expect minutes per test. To run only this
file (from the Cocoa/ folder, cocoa environment active,
start_cocoa.sh sourced):

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_baryons.py
"""

import os

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

import sys
import unittest
from pathlib import Path

# The tests folder is not a package; put it on the import path so the
# shared harness resolves no matter where pytest was launched from.
sys.path.insert(0, os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))
import cocoa_test_utils as u

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, with unchanged test ids.
TestBaryonDrift = u.baryon_drift_suite(u)


def test_emul2_applies_external_baryon_suppression():
    """Check the LSST Y1 shear sampler with known nonlinear power ratios.

    The test provider supplies unity or a ratio that varies across the
    requested grid. At fixed cosmology the factor at a chosen node must
    scale nonlinear power and leave linear power unchanged. A zero factor
    must raise before CosmoLike's tables are updated.
    """
    import numpy as np
    import pytest
    from cobaya.model import get_model
    from cobaya.theory import Theory
    from cobaya.yaml import yaml_load_file
    import cosmolike_lsst_y1_interface as ci

    class FixedSuppression(Theory):
        """Supply known power ratios on the grid requested by the likelihood."""

        params = {"feedback_factor": None}

        def must_provide(self, **requirements):
            """Store the redshifts and wavenumbers passed by Cobaya."""
            super().must_provide(**requirements)
            self.grid = requirements["baryon_suppression"]

        def get_can_provide(self):
            """Advertise the product the likelihood reads."""
            return ["baryon_suppression"]

        def calculate(
            self,
            state,  # Cobaya state receiving the baryon-suppression table
            want_derived=True,  # Cobaya derived-output request, unused here
            **params_values_dict,  # sampled feedback_factor used to construct the table
        ):
            """Write the sampled factor's table into the Cobaya state."""
            factor = params_values_dict["feedback_factor"]
            rows = {}
            k = self.grid["k"]
            for z in self.grid["z"]:
                if 1.0 == factor:
                    rows[z] = np.ones_like(k)
                else:
                    rows[z] = factor * (1.0 + 0.005 * z + 0.02 * np.log10(k))
            state["baryon_suppression"] = rows

    project = Path(__file__).resolve().parents[2]
    info = yaml_load_file(str(project / "EXAMPLE_EMUL2_EVALUATE1.yaml"))
    point = info.pop("sampler")["evaluate"]["override"]
    info.pop("output")
    info["likelihood"]["lsst_y1.cosmic_shear"]["external_baryon_suppression"] = True
    info["theory"]["fixed_suppression"] = {"external": FixedSuppression}
    info["params"]["feedback_factor"] = {"prior": {"min": -0.5, "max": 1.5}}
    point["feedback_factor"] = 1.0

    with get_model(info) as model:
        assert "camb" not in model.theory
        likelihood = model.likelihood["lsst_y1.cosmic_shear"]
        grid = likelihood.get_requirements()["baryon_suppression"]
        redshift = grid["z"][25]
        k_index = 987
        # Convert the requested node to CosmoLike's (c/H0)^-1 units.
        k = grid["k"][k_index] * 299792.458 / point["H0"]
        a = 1.0 / (1.0 + redshift)
        unity = model.logposterior(point, cached=False)
        assert np.isfinite(unity.logpost)
        linear = ci.p_lin(k=k, a=a)
        nonlinear = ci.Pdelta(k=k, a=a)

        point["feedback_factor"] = 0.8
        suppressed = model.logposterior(point, cached=False)
        assert np.isfinite(suppressed.logpost)
        assert ci.p_lin(k=k, a=a) == linear
        rows = model.provider.get_result("baryon_suppression")
        expected = rows[redshift][k_index] * nonlinear
        scaled_power = ci.Pdelta(k=k, a=a)
        np.testing.assert_allclose(scaled_power, expected)
        assert scaled_power != nonlinear
        assert not np.array_equal(suppressed.loglikes, unity.loglikes)

        point["feedback_factor"] = 0.0
        with pytest.raises(ValueError, match="Invalid baryon suppression"):
            model.logposterior(point, cached=False)
        assert ci.Pdelta(k=k, a=a) == scaled_power

        point["feedback_factor"] = 1.0
        restored = model.logposterior(point, cached=False)
        np.testing.assert_array_equal(restored.loglikes, unity.loglikes)
        assert ci.Pdelta(k=k, a=a) == nonlinear


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    unittest.main(verbosity=2)
