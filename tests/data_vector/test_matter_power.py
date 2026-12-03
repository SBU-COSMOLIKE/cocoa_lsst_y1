"""Matter-power models, baryon feedback and their numerical accuracy."""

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

# Baryonic feedback accuracy checks BF0-BF7: default vs high accuracy.
#
# The class these checks live in is built by the shared factory
# baryon_accuracy_suite (cosmolike_core/shared_test_units/suites.py), and
# what each check means physically is documented in the cosmolike_core
# README's shared data-vector checks, baryonic-feedback section. In
# short: each check evaluates this project's example1 configuration
# (cosmic shear, NLA) with the bfmt theory block computing one feedback
# method and reports the advisory delta
#
#     delta chi2 = chi2(high accuracy) - chi2(default)
#
# against a vector the default-settings model generated on the fly, and
# BF0 scans the accuracy knobs one at a time with the Akino SP(k)
# method on. The methods and their fixed parameter points live in
# cocoa_test_utils.BARYON_METHODS and BARYON_POINT_OVERRIDES.
#
# This file adds to test_accuracy.py and does not replace or modify
# it. Two evaluations per check, one of them at high accuracy: expect
# minutes per check. To run only this file (from the Cocoa/ folder,
# cocoa environment active, start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_matter_power.py::TestBaryonAccuracyAdvisory

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
TestBaryonAccuracyAdvisory = u.baryon_accuracy_suite(u)


# Baryonic feedback drift tests and the EMUL2 provider check.
#
# The class these tests live in is built by the shared factory
# baryon_drift_suite (cosmolike_core/shared_test_units/suites.py), and what
# each test means physically is documented in the cosmolike_core
# README's shared data-vector checks, baryonic-feedback section. In
# short: each test evaluates this project's example1 configuration
# (cosmic shear, NLA) with the bfmt theory block computing one feedback
# method, against that method's frozen data vector (written at freeze
# time by generate_frozen_reference.py --baryons, when the chi2 against
# it was zero by construction), so the assertion
#
#     chi2 <= chi2_tolerance
#
# pins the whole feedback pipeline against drift. The methods and their
# fixed parameter points live in cocoa_test_utils.BARYON_METHODS and
# BARYON_POINT_OVERRIDES.
#
# The EMUL2 check uses an injected theory block to isolate how the likelihood
# applies the factors to nonlinear power and handles an invalid result.
#
# One evaluation per drift test: expect minutes per test. To run only this
# file (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_matter_power.py -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"

# The factory builds the test class bound to this project's tables;
# assigning it to the usual module-level name is what makes pytest
# collect it here, under the original test class names.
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


# Unit tests 18-19: the Cocoa modifications of EuclidEmulator2.
#
# Cocoa pins a modified EuclidEmulator2 (the EE2_GIT_COMMIT of
# set_installation_options.sh): OpenMP threading, a 1,010-redshift
# capacity, the get_boost2 API with a pre-built emulator, memory-leak
# fixes, and a bilinear interpolation with a border fix (the
# repository's README documents them). These tests pin the
# modifications two ways:
#
#  18. the installed, modified EE2 against the pre-modification code
#      (commit ff59f66), built side by side into a temporary prefix
#      from the local clone (offline; --ignore-installed protects
#      .local). Both builds evaluate the cosmic-shear NLA data vector
#      with non_linear_emul: 1 at the ten shared cosmologies
#      (NONLINEAR_COMPARISON_POINTS), and the per-cosmology
#      delta^T C^-1 delta of the original against the modified build
#      must stay below CHI2_TOLERANCE (0.2). The original cannot run
#      inside Cocoa as-is (it lacks get_boost2 and overflows beyond
#      101 redshifts), so its worker carries the compatibility patch
#      (EE2_ORIGINAL_SHIM: a get_boost2 adapter plus 100-redshift
#      chunking) that leaves its numerics untouched.
#  19. the race check with EE2 on: the fiducial evaluated fresh and
#      again as the 10th of 10 cosmologies on one model instance,
#      with the nonlinear P(k) from EE2 (non_linear_emul: 1). EE2's
#      compute is OpenMP-threaded, so leaked state or a thread race
#      inside it shifts the second fiducial value; the two must agree
#      within RACE_TOLERANCE (1e-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_matter_power.py::TestEE2Modifications
#
# Test 18 compiles the original EE2 once per run (about half a
# minute); it skips, rather than fails, when the local euclidemu2
# clone does not carry the original commit.

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestEE2Modifications = u.ee2_suite(
    u,
    name="TestEE2Modifications",
    race=(
        'test_x19_ee2_race_ten_in_a_row',
        19,
        'example1',
        'example1 (cosmic shear, NLA+EE2)',
    ),
    original=(
        'test_x18_ee2_modifications_vs_original',
        18,
        'example1',
    ),
)


# Unit tests 9, 10, and 15-17: the TATT terms computed with python FAST-PT.
#
# Cosmolike offers two implementations of the perturbation-theory
# integrals that the TATT intrinsic-alignment model needs: cfastpt, a C
# implementation built into the cosmolike interface (`IA_code: 0`, the
# default everywhere else in this suite), and the python FAST-PT package
# used through the fastpt theory block (`IA_code: 1`). The two
# implementations compute the same integrals with different numerics,
# so their chi2 values at the same point differ by a small amount.
#
# Tests 9 and 10 evaluate the frozen TATT point with FASTPT and:
#
#   - compare the chi2 with its own frozen FASTPT reference: the
#     difference must stay below CHI2_TOLERANCE (0.2), the same pass
#     rule as tests 1-8;
#   - print the FASTPT-minus-CFASTPT difference next to the frozen
#     value of that difference, so a numerics change in either
#     implementation is visible at a glance.
#
#   9. example1 (cosmic shear), TATT with LSST_A2_1 = 0.05,
#      LSST_BTA_1 = 0.05, LSST_A2_2 = -1.51541.
#  10. example2 (3x2pt), same TATT point.
#  15. example1 (cosmic shear): the same 30 hard-coded points across
#      the intrinsic-alignment prior (FASTPT_COMPARISON_POINTS;
#      cosmology fixed at the frozen fiducial) evaluated three times:
#      with cfastpt, with FASTPT at the converged two-grid defaults
#      (FASTPT_LOW_SETTINGS, hard-coded), and with FASTPT at the
#      doubled boosts (FASTPT_HIGH_SETTINGS). Every block
#      prints its theory vector at every point, and the CFASTPT vector
#      is the fiducial of that point: its own chi2 against it is zero
#      by construction, so the pass rule is the chi2 of the
#      FASTPT(low) vector against it (delta^T C^-1 delta, a pure
#      second-order deviation; a chi2 difference against the shipped
#      data would ride the slope instead). FASTPT(high)'s deviation is
#      printed as the advisory FAST-PT grid response. Each
#      configuration runs in its own subprocess, so no cache survives
#      from one block to the next; inside a block the shared cosmology
#      makes CAMB run once and the 30 points cheap.
#  16. example2 (3x2pt): the same three-block sweep as test 15 on the
#      3x2pt likelihood, so the TATT terms are also scored inside
#      galaxy-galaxy lensing and under the 3x2pt covariance. The
#      frozen configuration fixes the one-loop bias amplitudes
#      (LSST_B2_*) at zero, so the one-loop galaxy-bias tables both
#      implementations compute multiply by zero here: this sweep
#      compares the intrinsic-alignment tables only, on the wider
#      data vector.
#  17. example2_2x2pt (2x2pt): the same sweep on the 2x2pt likelihood
#      (galaxy clustering plus galaxy-galaxy lensing, cosmic shear
#      dropped). Clustering carries no intrinsic alignment, so here
#      the TATT tables are scored through galaxy-galaxy lensing
#      alone, under the 2x2pt covariance; LSST_B2_* stays zero as in
#      test 16.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector
#
# Tests 15-17 repeat at the pushed numerical settings of the
# low-vs-high accuracy checks (HIGH_ACCURACY_LIKELIHOOD and
# HIGH_ACCURACY_CAMB_EXTRA_ARGS, applied to every block) when the
# --high=1 option is given; the full comparison is one run without the
# option and one with it, so the 30 points go through the FASTPT side
# four times (fastpt low and high, under each camb/cosmolike setting):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_matter_power.py -k "TestCfastptVsFastptSweep or TestFastptTatt" --high=1
#
# Tests 15-17 also read the --mask option (see conftest.py and
# FASTPT_MASK_DATASETS): --mask=frozen (the default) keeps the M1
# mask of the frozen contract, --mask=M2 .. --mask=M6 select the
# other shipped scale cuts, and --mask=ones keeps every data point
# (no scale cuts), the strictest comparison; the 0.2 pass rule
# applies unchanged:
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_matter_power.py -k "TestCfastptVsFastptSweep or TestFastptTatt" --mask=ones

# The shared factories (cosmolike_core/shared_test_units/suites.py) build
# the classes; assigning each return value to the usual module-level
# name is what makes pytest collect it here, under the original test class names.
TestFastptTatt = u.fastpt_reference_suite(
    u,
    name="TestFastptTatt",
    cases=(
        (
            'test_9_fastpt_example1_tatt',
            9,
            'example1',
            'example1 (cosmic shear, TATT+FASTPT) chi2 vs frozen reference',
        ),
        (
            'test_x10_fastpt_example2_tatt',
            10,
            'example2',
            'example2 (3x2pt, TATT+FASTPT) chi2 vs frozen reference',
        ),
    ),
)

TestCfastptVsFastptSweep = u.fastpt_sweep_suite(
    u,
    name="TestCfastptVsFastptSweep",
    cases=(
        (
            'test_x15_cfastpt_vs_fastpt_sweep',
            15,
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_x16_cfastpt_vs_fastpt_sweep_3x2pt',
            16,
            'example2',
            'example2 (3x2pt',
        ),
        (
            'test_x17_cfastpt_vs_fastpt_sweep_2x2pt',
            17,
            'example2_2x2pt',
            'example2_2x2pt (2x2pt',
        ),
    ),
)


# NL1 compares cosmic shear and NL2 full 3×2pt for ten shared cosmologies.
# Each probe uses the same masked inverse covariance to score two nonlinear
# matter-power prescriptions against the EE2 gravity-only reference:
# CAMB's mead2020, and mead2020_feedback at log10(T_AGN/K) = 7.7.
# EE2 supplies its boost below z=10; higher redshifts use mead2020.
# The feedback distance therefore includes the physical suppression itself.
#
# Paired tables from each mask are saved under chains/nonlinear_comparison/.
# The module's --redraw option reads one pair without evaluating a model.
# The class and method names preserve the existing pytest selectors.
TestHalofitVsEE2 = u.nonlinear_suite(
    u,
    name="TestHalofitVsEE2",
    cases=(
        (
            'test_nl1_halofit_vs_ee2_cosmic_shear',
            'NL1',
            'example1',
            'example1 (cosmic shear',
        ),
        (
            'test_nl2_halofit_vs_ee2_3x2pt',
            'NL2',
            'example2',
            'example2 (3x2pt',
        ),
    ),
)


def redraw_nonlinear_comparison(directory):
    """Draw both HMCode2020 distances from paired LSST shear and 3x2pt tables.

    Each row of panels shows one probe. Each column places the same ten
    distances against one of the three varied cosmological coordinates.
    Returns the output PNG path and also writes a PDF beside the tables.
    """
    import matplotlib
    import numpy as np

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    parameters = ("omegam", "ns", "As_1e9")
    header = (*parameters, "delta_chi2_hmcode2020", "delta_chi2_hmcode2020_feedback")
    points = u.NONLINEAR_COMPARISON_POINTS
    expected = np.array([[point[k] for k in parameters] for point in points])
    tables = []
    for example in ("example1", "example2"):
        path = directory / f"nonlinear_{example}.txt"
        with path.open() as stream:
            names = stream.readline().removeprefix("#").split()
        if tuple(names) != header:
            raise ValueError(f"{path}: expected the coordinates and both distance columns.")
        table = np.loadtxt(path, ndmin=2)
        if table.shape != (len(expected), len(header)) or not np.all(np.isfinite(table)):
            raise ValueError(f"{path}: expected ten finite rows and five columns.")
        if not np.array_equal(table[:, :3], expected) or np.any(table[:, 3:] < 0):
            raise ValueError(f"{path}: check the fixed coordinates and nonnegative scores.")
        tables.append(table)

    with matplotlib.rc_context():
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
        figure, axes = plt.subplots(
            2, 3, figsize=(13, 7), sharex="col", sharey=True,
        )
        figure.subplots_adjust(left=.105, right=.91, bottom=.14, top=.85,
                               hspace=.12, wspace=.06)
        variants = (
            ("Gravity-only HMCode2020", "#0072B2", "o", 90, "#0072B2", 1.4),
            ("HMCode2020 with feedback", "#E69F00", "s", 120, "none", 2.4),
        )
        labels = (r"$\Omega_m$", r"$n_s$", r"$10^9 A_s$")
        for row, (probe, table) in enumerate(zip(("Cosmic shear", "3×2pt"), tables)):
            axes[row, -1].set_ylabel(probe, fontsize=22, rotation=270, labelpad=28)
            axes[row, -1].yaxis.set_label_position("right")
            for col, coordinate in enumerate(labels):
                axis = axes[row, col]
                for offset, variant in enumerate(variants):
                    label, color, marker, size, face, edge = variant
                    axis.scatter(
                        table[:, col], table[:, 3 + offset], marker=marker, s=size,
                        facecolors=face, edgecolors=color, linewidths=edge, label=label,
                    )
                axis.xaxis.set_major_locator(MaxNLocator(nbins=4))
                axis.tick_params(axis="both", labelsize=19)
                axis.margins(x=.10, y=.10)
                if row == 1:
                    axis.set_xlabel(coordinate, fontsize=24)
        # A shared logarithmic axis makes several decades readable when both
        # prescriptions give strictly positive distances. Zero remains visible
        # on the linear scale used otherwise.
        distances = np.concatenate([table[:, 3:] for table in tables])
        if 0 < distances.min() and 100 <= distances.max() / distances.min():
            axes[0, 0].set_yscale("log")
        else:
            axes[0, 0].set_ylim(bottom=0)
        figure.supylabel(r"$\Delta\chi^2$ relative to EE2", x=.015, fontsize=24)
        handles, names = axes[0, 0].get_legend_handles_labels()
        legend = figure.legend(
            handles, names, loc="upper center", frameon=False, ncol=2, fontsize=20,
        )
        figure.canvas.draw()
        renderer = figure.canvas.get_renderer()
        if any(legend.get_window_extent(renderer).overlaps(ax.bbox) for ax in axes.flat):
            raise RuntimeError("The legend overlaps a panel in the nonlinear comparison.")
        prefix = directory / "hmcode2020_vs_ee2"
        figure.savefig(prefix.with_suffix(".pdf"))
        figure.savefig(prefix.with_suffix(".png"), dpi=180)
        plt.close(figure)
    return prefix.with_suffix(".png")


if "__main__" == __name__:
    if "--ee2-benchmark" in sys.argv[1:] or "--redraw-ee2" in sys.argv[1:]:
        from shared_test_units.ee2_benchmark import main

        main(u, sys.argv[1:])
    elif "--redraw" in sys.argv[1:]:
        import argparse

        parser = argparse.ArgumentParser(description="Redraw the nonlinear comparison.")
        parser.add_argument(
            "--redraw", type=Path, required=True, metavar="TABLE_DIRECTORY",
        )
        print(redraw_nonlinear_comparison(directory=parser.parse_args().redraw))
    else:
        unittest.main(verbosity=2)
