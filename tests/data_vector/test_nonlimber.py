"""Non-Limber clustering and galaxy–galaxy lensing predictions, tolerances and scale cuts."""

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
import cosmolike_lsst_y1_interface as ci
from pathlib import Path

# Unit test: non-Limber galaxy clustering (adopt_limber_gg).
#
# The galaxy clustering (gg) spectrum C_l^gg enters the data vector
# through w(theta) in real space and directly in Fourier space. The
# likelihood yaml key adopt_limber_gg chooses how it is computed:
#
#   adopt_limber_gg: 0 - below l = 225 the exact projection, computed by
#       cosmolike's C_cl_tomo with the split of Fang, Krause, Eifler &
#       MacCrann (arXiv:1911.11947): an FFTLog integral of the linear
#       power spectrum plus, in Limber, what linear theory misses. In
#       Fourier space each band center takes the Limber value plus the
#       non-Limber correction interpolated between integer multipoles.
#   adopt_limber_gg: 1 - Limber approximation at every multipole.
#
# This project's default is adopt_limber_gg: 0 (non-Limber). The
# lens galaxy redshift distributions are narrow, so the Limber
# approximation fails at low l for the clustering auto spectra; this
# test measures by how much.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process: the default, the other setting, the default again, and
# computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 a Limber model would
# score against a data set generated with non-Limber clustering. It
# prints the total and the contribution of each lens bin (the bin's own
# block of delta, cross-covariance with other bins ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the clustering cache notices the change (a stale cache gives
#      zero);
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal between the two
#      evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default evaluation reproduces the frozen reference chi2
#      (checked last, so a stale snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGG

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGG = u.nonlimber_suite(
    u,
    name="TestNonLimberGG",
    kind="gg",
    measured=148.9673372,
    default=0,
)


# Unit test: non-Limber galaxy-galaxy lensing (adopt_limber_gs).
#
# The galaxy-galaxy lensing (ggl) spectrum C_l^gs enters the data vector
# through gamma_t(theta) in real space and directly in Fourier space. The
# likelihood yaml key adopt_limber_gs chooses how it is computed:
#
#   adopt_limber_gs: 0 (the default) - below l = 225 the exact
#       projection, computed by cosmolike's C_gs_tomo with the split of
#       Fang, Krause, Eifler & MacCrann (arXiv:1911.11947): an FFTLog
#       integral of the linear power spectrum plus, in Limber, what
#       linear theory misses. In Fourier space each band center takes
#       the Limber value plus the non-Limber correction interpolated
#       between integer multipoles.
#   adopt_limber_gs: 1 - Limber approximation at every multipole.
#
# The Limber approximation fails at low l for the lens-source pairs
# whose kernels overlap in redshift (lens bin = source bin, or the
# source bin in front of the lens bin, where the signal is the intrinsic
# alignment of the sources times the lens density); this project defaults
# to the exact projection because the delta chi2 below is too large to
# absorb (galaxy clustering has its own key, adopt_limber_gg; see
# test_nonlimber.py). This test measures what Limber would cost.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in
# one process: non-Limber, Limber, non-Limber again, and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(non-Limber) - dv(Limber),
#
# with C^-1 the masked inverse covariance: the chi2 the Limber model
# would score against a data set generated with non-Limber ggl. It prints
# the total and the contribution of each lens-source pair (the pair's own
# block of delta, cross-covariance with other pairs ignored).
#
# Assertions:
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C code
#      and the ggl cache notices the change (a stale cache gives zero);
#   2. only ggl entries change: cosmic shear, clustering, and every other
#      block are bitwise equal between the two evaluations;
#   3. switching back to the default reproduces the first data vector
#      bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 5%: a change in the non-Limber code, the
#      kernels, or the covariance shows up here;
#   5. the default (non-Limber) evaluation reproduces the frozen
#      reference chi2 (checked last, so a stale snapshot cannot hide
#      checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGGL

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberGGL = u.nonlimber_suite(
    u,
    name="TestNonLimberGGL",
    kind="ggl",
    measured=1.887714086,
    default=0,
)


# Unit test: FKEM vs low-rank SVD non-Limber clustering.
#
# The likelihood yaml key nonlimber_lowrank_gg picks the engine behind
# the non-Limber galaxy clustering C_l^gg (active when
# adopt_limber_gg: 0):
#
#   nonlimber_lowrank_gg: 0 - FKEM (Fang, Krause, Eifler & MacCrann,
#       arXiv:1911.11947): an FFTLog integral of the separable linear
#       spectrum plus, in Limber, what linear theory misses. The
#       default of every project.
#   nonlimber_lowrank_gg: 1 - the low-rank SVD engine
#       (C_cl_tomo_lowrank in cosmo2D.c): the full nonlinear sqrt(P_g)
#       decomposed into a short sum of separable terms, each projected
#       by FFTLog, so the density-density term needs no Limber hand-off
#       at any multipole. Built for thin spectroscopic lens bins; on
#       this project's wide bins it is a consistency check.
#
# Both are exact low-l projections, so the engine difference is small -
# the SVD's rank truncation against FKEM's Limber hand-off of the
# nonlinear density term - and the runtimes are comparable (wide bins
# bring few rank rows). This test freezes both statements.
#
# It evaluates the frozen 3x2pt fiducial (NLA) three times in one
# process (FKEM, SVD, FKEM again) and computes
#
#     delta chi2 = delta^T C^-1 delta,
#     delta = dv(FKEM) - dv(SVD),
#
# with C^-1 the masked inverse covariance. It also reports each
# engine's steady-state evaluation time (informational).
#
# Assertions (the shared factory's five checks):
#   1. delta chi2 is above a dead-flag floor: the flag reaches the C
#      code and the clustering cache notices the change;
#   2. only clustering entries change: cosmic shear, galaxy-galaxy
#      lensing, and every other block are bitwise equal;
#   3. switching back to FKEM reproduces the first data vector bitwise;
#   4. delta chi2 matches the value measured for this project
#      (DCHI2_MEASURED below) to 10%: a change in either non-Limber
#      engine, the kernels, or the covariance shows up here;
#   5. the FKEM default reproduces the frozen reference chi2 (checked
#      last, so a stale snapshot cannot hide checks 1-4).
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG

# The engine delta chi2 of this project's frozen fiducial, measured
# with SVD rank 5 and cap 200, FKEM cap 225 and early-exit tolerances
# of 0.0001 for both probes. The saved comparisons separate the CAMB,
# early-exit and FKEM cap changes from the former cap-200 settings.
DCHI2_MEASURED = 0.001881201

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here, under the original test class names.
TestNonLimberLowrankGG = u.lowrank_gg_suite(
    u,
    name="TestNonLimberLowrankGG",
    measured=DCHI2_MEASURED,
)


# Unit test: the non-Limber early-exit tolerance, the FKEM hand-off
# and the noise of the low-rank (SVD) engine.
#
# The non-Limber real-space C_l switch a lens bin (gg) or a lens-source
# pair (gs) to Limber once they agree with Limber within a tolerance; the
# switch multipole moves with the parameters and puts steps into
# finite-difference derivatives. init_nonlimber_tolerance sets the
# tolerances (core defaults 0.002 for gg and 0.01 for gs; 0 = no early
# exit). The Lambda-CDM CPL benchmark pins both likelihood tolerances
# at 0.0001, as do the class defaults. The suite compares
# the exits-off and core-default settings. The
# shared factory (shared_test_units/projection_suites.py) documents these
# checks. They run at the CPL benchmark fiducial:
#
#     This project's 3x2pt data vector is in real space: w(theta)
#     (and gamma_t where adopt_limber_gs = 0) runs the non-Limber
#     path with the early exit, so tests 3 and 4 measure what the
#     tolerance does here.
#
# The stencil noise is the whitened fourth difference of five evaluations
# (cosmolike_notebook_utils.fisher.get_stencil_noise, step h = 0.025) of
# the physical w0, wa and LSST_B1_5 columns of the CPL 3x2pt benchmark.
#
# At the stored fiducial, the hand-off check compares FKEM caps 150 and
# 200 with the numerical bounds supplied below. Its one-sided fourth-
# difference bound is a regression diagnostic, not a proof that a hand-off
# contribution is absent. Smooth fourth-order curvature also contributes.
#
# The SVD comparison sets the same galaxy-shear FKEM cap in both runs:
# only the galaxy-clustering engine changes. The measured fourth differences
# must satisfy this project's unchanged relative margin and absolute floor.
# The controlled comparison and validation are recorded in
# `tests/nonlimber_matched_caps_20261119.json`.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberTolerance -s

def _ordinary_nonlimber_inputs(
    example,  # path of the CPL benchmark relative to the project's tests folder
    tatt,  # this comparison uses nonlinear alignment
):
    """Read the CPL 3x2pt fiducial at ordinary likelihood and CAMB settings."""
    from cobaya.yaml import yaml_load_file

    assert not tatt
    path = Path(__file__).resolve().parents[1] / example
    info = yaml_load_file(str(path))
    point = info.pop("sampler")["evaluate"]["override"]
    return info, point


def _benchmark_nonlimber_settings():
    """Return the non-Limber settings the 3x2pt benchmark runs with.

    The focused non-Limber selection (nonlimber_settings_scan.py
    --apply-selection) writes the chosen tolerances into the class yaml and
    into this benchmark, so the expected values are read here, not written
    as literals: a new default needs no edit of this file.

    Returns:
      ((gg tolerance, gs tolerance), lmax_nonlimber) of the benchmark's
      likelihood block.
    """
    from cobaya.yaml import yaml_load_file

    path = Path(__file__).resolve().parents[1] / "fisher_reference" / "3x2pt" / "benchmark.yaml"
    block = yaml_load_file(str(path))["likelihood"]["lsst_y1.combo_3x2pt"]
    tolerances = (block["nonlimber_tolerance_gg"], block["nonlimber_tolerance_gs"])
    return tolerances, block["lmax_nonlimber"]


_EXPECTED_TOLERANCES, _EXPECTED_LMAX_NONLIMBER = _benchmark_nonlimber_settings()

TestNonLimberTolerance = u.nonlimber_tolerance_suite(
    u,
    name="TestNonLimberTolerance",
    example="fisher_reference/3x2pt/benchmark.yaml",
    bias_parameter="LSST_B1_5",
    expected_defaults=_EXPECTED_TOLERANCES,
    expected_lmax_nonlimber=_EXPECTED_LMAX_NONLIMBER,
    evaluate_inputs=_ordinary_nonlimber_inputs,
    interface=ci,
    change_bound=0.1,
    noise_bound=0.002,
    handoff_margin=0.1,
    svd_rule='not_larger',
    svd_margin=0.15,
)


# Unit test: the UV-fraction scale cut of w(theta) (cosmo2D_scuts).
#
# The scale cut of arXiv:2603.13031 splits each galaxy clustering
# spectrum C_l into the part sourced by modes below a cut k_max/D(z)
# (the IR part) and the rest (the UV part), projects both with the
# bin-averaged Legendre kernel of w(theta), and keeps an angular bin
# while the UV fraction |w_UV|/(|w_UV| + |w_IR|) stays below alpha =
# 0.05. k_max is quoted at z = 0 in h/Mpc, and D is the linear growth
# factor with D(0) = 1. Scanning from the largest angle down, the kept
# bins of a lens bin are a suffix in theta; its smallest angle is
# theta_min(k_max).
#
# The checks (the shared factory w_gg_scale_cut_suite of
# cosmolike_core/shared_test_units/suites.py), on the frozen 3x2pt
# fiducial, run on each clustering projection the cut can follow: Limber
# at every multipole, the FKEM non-Limber split and the low-rank (SVD)
# non-Limber engine:
#   1. window off, the scale-cut driver against w_gg_tomo: bit for bit
#      on the Limber path, within a stated tolerance on the non-Limber
#      engines (the driver has no early exit there);
#   2. w_IR + w_UV = w;
#   3. on the Limber path, w_IR agrees with a reference summed from the
#      exact Limber C_l at every integer multipole;
#   4. at k_max = 20 h/Mpc the UV fraction is below alpha in every bin;
#   5. theta_min does not increase with k_max, and the kept bins form
#      nested suffixes in theta;
# and the next ordinary evaluation after the cut gives the data vector
# of before bit for bit.
#
# To run (from the Cocoa/ folder, cocoa environment active,
# start_cocoa.sh sourced):
#
#     python -m pytest ./projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestWggScaleCut

# The shared factory (cosmolike_core/shared_test_units/suites.py) builds
# the class; assigning its return value to the usual module-level name
# is what makes pytest collect it here.
TestWggScaleCut = u.w_gg_scale_cut_suite(
    u,
    name="TestWggScaleCut",
    example="example2",
)


def test_focused_projection_tolerance():
    """A broad disagreement is advisory and a focused value at the limit fails."""
    import numpy as np
    import pytest
    from nonlimber_bias import check_focused_agreement

    groups = np.repeat(["prior", "focused"], 25)
    distances = np.zeros(len(groups))
    distances[0] = 1.
    check_focused_agreement(
        distances=distances,
        groups=groups,
        limit=.2,
    )
    distances[-1] = .2
    with pytest.raises(ValueError, match="strictly below"):
        check_focused_agreement(
            distances=distances,
            groups=groups,
            limit=.2,
        )


def test_svd_nonlinear_bias_white_noise_window():
    """Split the SVD white-noise term at high k and recover ordinary clustering.

    With nonzero quadratic bias, k_cut = 4 h/Mpc and a multipole cap of
    250, this projection samples spherical Bessel functions far above the
    turning point in their argument. Check both the spectrum near the cap
    and the angular correlation that sums all retained multipoles.
    """
    import numpy as np
    from nonlimber_bias import configuration, model_at_center, prediction
    from shared_test_units.projection_suites import W_GG_SCALE_CUT_PARTITION_RTOL

    (
        info,
        center,
        _,
    ) = configuration(u, mode="svd16")
    (
        model,
        ordinary,
        _,
    ) = model_at_center(
        u=u,
        ci=ci,
        info=info,
        center=center,
    )
    with model:
        # Orders below 249 enter the Bessel table; 249–251 straddle the splice.
        ells = np.array([
            100.,
            248.,
            249.,
            250.,
            251.,
        ])
        for observable in ("spectrum", "angular correlation"):
            pieces = []
            for cut, keep_ir in (
                (-1., 1),
                (4., 1),
                (4., 0),
            ):
                if observable == "spectrum":
                    part, _ = ci.C_gg_kwindow_tomo_ells(
                        kmax=cut,
                        keep_ir=keep_ir,
                        ells=ells,
                    )
                else:
                    part = ci.w_gg_kwindow_tomo(kmax=cut, keep_ir=keep_ir)
                assert np.isfinite(part).all(), observable
                pieces.append(part)
            (
                full,
                infrared,
                ultraviolet,
            ) = pieces
            scale = np.abs(infrared) + np.abs(ultraviolet)
            residual = np.abs(infrared + ultraviolet - full)
            assert np.all(residual <= W_GG_SCALE_CUT_PARTITION_RTOL * scale), observable
        np.testing.assert_array_equal(
            ordinary,
            prediction(
                model=model,
                ci=ci,
                point=center,
            ),
        )


if "__main__" == __name__:
    if "--bias-study" in sys.argv[1:]:
        from nonlimber_bias import main

        main(
            u=u,
            ci=ci,
            argv=sys.argv[1:],
        )
    else:
        unittest.main(verbosity=2)
