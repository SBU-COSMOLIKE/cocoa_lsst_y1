"""Unit test: the scale-cut diagnostic functions (cosmo2D_scuts).

These are the notebook-facing derivative diagnostics of
arXiv:2011.06469, eq. 17: the normalized Fourier derivative
dlnC_ss/dlnk (how much of the shear spectrum comes from the matter
power at wavenumber k), its real-space sibling dlnxi_pm/dlnk, and the
response functions rf_C_ss and rf_xi that accumulate |dln X/dlnk| up
to a cutoff wavenumber. They are computed by the batch engines of
cosmo2D_scuts.c (dC_ss_dlnk_tomo_limber_work and the Gauss-Legendre
node arrays of the RF functions).

The multipoles l <= 20 take a separate low-l branch of rf_C_ss: if k
underflowed to 0 inside its normalization integrand there, the k > 0
guard would stop the process with exit(1), which also kills a Jupyter
kernel running the function. The low multipoles in ELL keep that
branch under test.

Checks, all in one process on the frozen TATT cosmic-shear fiducial:
  1. every scalar and array overload returns finite values;
  2. the scalar overloads agree with the matching array-overload
     entries (they run the same batch engines);
  3. the response functions lie in [0, 1] up to quadrature slack and
     grow with the cutoff wavenumber.
"""
import os
from pathlib import Path
import sys

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load;
# setdefault sets 4 only when the variable is not already set
os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np
import pytest

# cocoa_test_utils resolves because tests/conftest.py puts the tests
# folder on the import path before pytest imports this module
if "__main__" == __name__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cocoa_test_utils as u

# the probed grid: three wavenumbers (cutoffs, for the response
# functions) and four multipoles, two of them on the low-l branch
# (l <= 20); RTOL = the agreement required between the scalar and
# array overloads, which run the same batch engines (rounding only)
KK = np.array([
    0.05,
    0.2,
    1.0,
])       # wavenumbers in (Mpc/h)^-1
ELL = np.array([
    3.0,
    10.0,
    100.0,
    1000.0,
])  # includes the old fatal l <= 20
RTOL = 1e-10


def _shear_model():
    """Initialize the frozen Example1 TATT fiducial shared by the tests and figure."""
    info = u.load_frozen_info("example1", tatt=True)
    model = u.make_model(info)
    point = u.build_point(
        model,
        "example1",
        tatt=True,
    )
    u.evaluate_chi2(model, point)
    return model


@pytest.fixture(scope="module")
def shear_state():
    """Leave the compiled interface at the common cosmic-shear fiducial."""
    _shear_model()
    import cosmolike_lsst_y1_interface as ci
    return ci


def test_dlnC_ss_dlnk(shear_state):
    """dlnC_ss/dlnk is finite, and its scalar and array overloads agree."""
    ci = shear_state
    # array overload: EE, BB of shape (n_k, n_ell, n_source, n_source);
    # [1, 2, 0, 1] = k = 0.2, l = 100, source bins (0, 1), the entry the
    # scalar call below computes
    (EE, BB) = ci.dlnC_ss_dlnk_tomo_limber(k=KK, l=ELL)
    EE, BB = np.asarray(EE), np.asarray(BB)
    assert np.isfinite(EE).all() and np.isfinite(BB).all()
    (ee, bb) = ci.dlnC_ss_dlnk_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[2]),
        ni=0,
        nj=1,
    )
    assert np.isclose(
        ee,
        EE[1, 2, 0, 1],
        rtol=RTOL,
    )
    assert np.isclose(
        bb,
        BB[1, 2, 0, 1],
        rtol=RTOL,
    )


def test_rf_C_ss(shear_state):
    """rf_C_ss is a finite fraction in [0, 1] that grows with the cutoff."""
    ci = shear_state
    (EE, tmp) = ci.rf_C_ss_tomo_limber(k=KK, l=ELL)
    EE = np.asarray(EE)
    assert np.isfinite(EE).all()
    # a normalized cumulative fraction, monotone in the cutoff; the
    # slack (1e-6 below 0, 1% above 1) absorbs quadrature error
    assert (-1e-6 < EE).all() and (EE < 1.0 + 1e-2).all()
    # filled = the entries the array overload computes (bin pairs with
    # i <= j; the others stay 0); EE[-1] (largest cutoff) must not lie
    # below EE[0] (smallest cutoff) on them
    filled = 1e-12 < np.abs(EE[-1])
    assert (EE[-1][filled] >= EE[0][filled] - 1e-6).all()
    (ee, bb) = ci.rf_C_ss_tomo_limber(
        k=float(KK[1]),
        l=float(ELL[0]),
        ni=0,
        nj=1,
    )  # l = 3: the old fatal
    assert np.isclose(
        ee,
        EE[1, 0, 0, 1],
        rtol=RTOL,
    )


def test_dlnxi_dlnk(shear_state):
    """dlnxi_pm/dlnk is finite, and its two overloads agree."""
    ci = shear_state
    (XP, XM) = ci.dlnxi_dlnk_pm_tomo_limber(k=KK)
    XP, XM = np.asarray(XP), np.asarray(XM)
    assert np.isfinite(XP).all() and np.isfinite(XM).all()
    (xp, xm) = ci.dlnxi_dlnk_pm_tomo_limber(k=float(KK[1]))
    assert np.allclose(
        np.asarray(xp),
        XP[1],
        rtol=RTOL,
    )
    assert np.allclose(
        np.asarray(xm),
        XM[1],
        rtol=RTOL,
    )


def test_rf_xi(shear_state):
    """rf_xi is finite, within [0, 1], and its two overloads agree."""
    ci = shear_state
    # XP, XM of shape (n_k, n_theta, n_source, n_source); [0, 5, 0, 1]
    # = k = 0.05, angular bin 5, source bins (0, 1)
    (XP, XM) = ci.rf_xi_tomo_limber(k=KK[:2])
    XP, XM = np.asarray(XP), np.asarray(XM)
    assert np.isfinite(XP).all() and np.isfinite(XM).all()
    assert (-1e-6 < XP).all() and (XP < 1.0 + 1e-2).all()
    (xp, xm) = ci.rf_xi_tomo_limber(
        k=float(KK[0]),
        nt=5,
        ni=0,
        nj=1,
    )
    assert np.isclose(
        xp,
        XP[0, 5, 0, 1],
        rtol=RTOL,
    )
    assert np.isclose(
        xm,
        XM[0, 5, 0, 1],
        rtol=RTOL,
    )


def _save_responses(
    path,  # compressed output containing evaluated response curves
    samples,  # logarithmically spaced wavenumbers, before adding test coordinates
):
    """Save the signed native responses and their native cumulative integrals."""
    import ctypes

    import cosmolike_lsst_y1_interface as ci
    from shared_test_units.freeze import configure_nmodels_threads
    from threadpoolctl import threadpool_info

    u.require_cocoa_environment()
    u.verify_frozen()
    configure_nmodels_threads(u=u)
    source_pair = (0, 1)
    first, second = source_pair
    k = np.unique(np.r_[np.geomspace(0.01, 10.0, samples), KK])
    ell = ELL[[0, 2, 3]]
    bins = [5, 13]
    with _shear_model() as model:
        camb = model.theory["camb.transfers"].get_CAMB_transfers()[1].Params
        threads = ctypes.CDLL(ci.__file__).omp_get_max_threads()
        blas = {lib["num_threads"] for lib in threadpool_info() if lib["user_api"] == "blas"}
        print(
            f"Frozen TATT shear: CAMB boost={camb.Accuracy.AccuracyBoost}, "
            f"k_per_logint={camb.Transfer.k_per_logint}, kmax={camb.Transfer.kmax}, "
            f"N_eff={camb.N_eff}, {camb.NonLinearModel.halofit_version}; "
            f"OpenMP={threads}, BLAS={sorted(blas)}",
            flush=True,
        )
        if threads != int(os.environ["OMP_NUM_THREADS"]) or blas != {1}:
            raise RuntimeError("Unexpected thread allocation for the response calculation.")
        c_ee, _ = ci.dlnC_ss_dlnk_tomo_limber(k=k, l=ell)
        r_ee, _ = ci.rf_C_ss_tomo_limber(k=k, l=ell)
        xi = ci.dlnxi_dlnk_pm_tomo_limber(k=k)
        r_xi = ci.rf_xi_tomo_limber(k=k)
        theta = np.asarray(ci.get_binning_real_space()).ravel()[bins]
        np.savez_compressed(
            file=path,
            k=k,
            ell=ell,
            test_k=KK,
            source_pair=source_pair,
            angular_indices=bins,
            theta_arcmin=theta,
            c_ee=np.asarray(c_ee)[:, :, first, second],
            r_ee=np.asarray(r_ee)[:, :, first, second],
            xi=np.array([np.asarray(x)[:, bins, first, second] for x in xi]),
            r_xi=np.array([np.asarray(x)[:, bins, first, second] for x in r_xi]),
        )


def _plot_responses(path):
    """Plot local and cumulative shear responses from the adjacent saved NPZ."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Figure style of the whole notebook: the shared plotting functions never change
    # rcParams, so these lines set every font, tick and grid default.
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

    with np.load(path.with_suffix(".npz"), allow_pickle=False) as saved:
        k = saved["k"]
        ell = saved["ell"]
        theta = saved["theta_arcmin"]
        c_ee = saved["c_ee"].T
        r_ee = saved["r_ee"].T
        xi = saved["xi"].transpose(0, 2, 1).reshape(-1, len(k))
        r_xi = saved["r_xi"].transpose(0, 2, 1).reshape(-1, len(k))
        marked = np.flatnonzero(np.isin(k, saved["test_k"])).tolist()
        pair = saved["source_pair"] + 1

    fig, axes = plt.subplots(2, 2, figsize=(10.0, 5.6), sharex=True, sharey="row")
    fig.subplots_adjust(hspace=0.12, wspace=0.12, top=0.77)
    colors = ("#0072B2", "#E69F00", "#CC79A7", "#333333")
    styles = ("-", "--", "-.", ":")
    markers = ("o", "s", "^", "D")
    titles = (r"Angular power spectrum $C_\ell^{EE}$", r"Shear correlations $\xi_\pm$")
    harmonic_labels = [rf"$\ell={v:.0f}$" for v in ell]
    real_labels = [
        rf"$\xi_{{{sign}}}$, {v:.1f}′" for sign in ("+", "-") for v in theta
    ]
    for column, local, cumulative, labels in (
        (0, c_ee, r_ee, harmonic_labels),
        (1, xi, r_xi, real_labels),
    ):
        for i, label in enumerate(labels):
            peak = np.max(np.abs(local[i]))
            if not np.isfinite(peak) or 0.0 == peak or not np.isfinite(cumulative[i]).all():
                raise ValueError("Cannot display a zero or nonfinite shear response.")
            color = colors[i]
            style = styles[i]
            if column:
                color = colors[i % 2]
                style = "-" if i < 2 else "--"
            for ax, values in zip(axes[:, column], (local[i] / peak, cumulative[i])):
                ax.plot(
                    k,
                    values,
                    color=color,
                    linestyle=style,
                    linewidth=2.4 - 0.2 * i,
                    marker=markers[i],
                    markevery=marked,
                    markersize=4,
                    label=label,
                )
        axes[1, column].set_xscale("log")
        axes[0, column].legend(
            title=titles[column],
            loc="lower center",
            bbox_to_anchor=(0.5, 1.02),
            ncol=2 if column else 3,
            frameon=False,
        )
        axes[1, column].set_xlabel(r"Wavenumber $k$ or cutoff $k_{\max}$ [$h$ Mpc$^{-1}$]")
    axes[0, 0].set_ylabel(r"$d\ln X/d\ln k$ (unit peak)")
    axes[1, 0].set_ylabel("Cumulative absolute response")
    axes[0, 0].axhline(0, color="0.7", linewidth=0.7, zorder=0)
    axes[0, 1].axhline(0, color="0.7", linewidth=0.7, zorder=0)
    fig.suptitle(
        f"Cosmic shear · source bins {pair[0]} × {pair[1]}",
        y=0.99,
    )
    fig.savefig(path, dpi=180)
    plt.close(fig)


if "__main__" == __name__:
    import argparse

    parser = argparse.ArgumentParser(description="Draw the scale-cut response diagnostics.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--plot", type=Path, help="evaluate and save a PNG and its inputs")
    mode.add_argument("--redraw", type=Path, help="draw the PNG from the adjacent NPZ")
    parser.add_argument("--samples", type=int, default=497,
                        help="log-spaced wavenumbers for --plot (default: 497)")
    args = parser.parse_args()
    destination = (args.plot or args.redraw).resolve()
    if ".png" != destination.suffix.lower():
        parser.error("Choose a .png figure destination.")
    if args.samples < 3:
        parser.error("--samples must be at least 3.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if args.plot:
        _save_responses(path=destination.with_suffix(".npz"), samples=args.samples)
    _plot_responses(destination)
