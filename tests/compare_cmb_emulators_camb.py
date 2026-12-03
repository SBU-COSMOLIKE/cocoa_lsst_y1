"""Compare the full EMUL2 CMB prediction with CAMB in Plik.

Run in activated Cocoa (from the Cocoa/ folder):
    python projects/lsst_y1/tests/compare_cmb_emulators_camb.py
    python projects/lsst_y1/tests/compare_cmb_emulators_camb.py \
      --point fiducial

An optional --output path saves a JSON report and a same-stem NPZ of
raw C_ell in microkelvin squared. Run with --redraw REPORT.json to draw
the residuals from these files. Both commands return a nonzero status
if any recorded distance misses the target. Set OMP_NUM_THREADS to change CAMB's
thread count. BLAS and Torch use one thread.

The comparison covers the one LSST Y1 sampler that combines the hybrid
emulators (EMUL2) with Planck: mcmc/EXAMPLE_EMUL2_MCMC2.yaml, LCDM
(w0 = -1 and w0 + wa = -1 fixed) with Planck 2018, DESI DR2 BAO,
DES Y5 supernovae and LSST Y1 cosmic shear. It reuses that file's
emultheta and emulcmb theory blocks for the CMB prediction. The
comparison scores only its Plik likelihood and applies its cosmology cuts (background_caps: H0 < 85; omegam_cap:
0.2 < Omega_m < 0.475).

Terms:
  - Plik = the Planck 2018 high-ell likelihood of the TT, TE and EE
    spectra (TT temperature, EE E-mode polarization, TE their cross);
  - emultheta = the acoustic-scale emulator: it maps 100 theta_* (the
    angular size of the sound horizon at recombination) and the
    densities to H0;
  - emulcmb = the spectrum emulator: it predicts TT, TE and EE from the
    densities, H0, tau, n_s, ln(10^10 A_s), mnu, w and wa.

How one point is compared:
  - CAMB computes the reference lensed spectra and 100 theta_* at a
    tabulated H0;
  - the EMUL2 model receives that 100 theta_*; emultheta returns H0 and
    emulcmb uses it to predict TT, TE and EE;
  - the prediction distance Delta chi2 uses the Plik covariance with
    the Planck foreground and calibration parameters fixed (see
    plik_spectrum_error).

CAMB uses N_eff = 3.046 (Cocoa's value; CAMB's own default is 3.044).
The emulators have a fixed training prescription for N_eff and do not
accept it as an input. Both routes receive a neutrino mass of 0.06 eV.
The optical depth
defaults to the center of the tau reference distribution of the
sampler YAML, where tau is sampled; --tau overrides it.
"""

import argparse
from collections.abc import Mapping
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
os.environ["ROOTDIR"] = str(ROOT)
# Set the thread counts before CAMB, NumPy or Torch loads: each library
# reads its count once, when it loads. OpenMP runs CAMB (1 thread unless
# the user sets OMP_NUM_THREADS); BLAS stays serial. The script runs in
# one process, so Cobaya's MPI support stays off.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OPENBLAS_DEFAULT_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"
sys.path.insert(0, str(ROOT / "cobaya"))
sys.path.insert(0, str(ROOT / "external_modules/code/CAMB"))

import numpy as np


# The Planck 2018 high-ell Plik TT, TE, EE likelihood and its clik file.
PLIK = "planck_2018_highl_plik.TTTEEE"
PLIK_FILE = "plc_3.0/hi_l/plik/plik_rd12_HM_v22b_TTTEEE_33_396.clik"
SPECTRA = (
    "tt",
    "te",
    "ee",
)
# The SMICA header in the file named 33_396 starts at ell = 35 (SMICA
# is the clik likelihood format of this file; main reads its multipole
# range from clik/lkl_0/_mdb and stops when it differs).
PLIK_ELL_MIN = 35
PLIK_ELL_MAX = 396
# CAMB computes the lensed spectra to ell 1200 even though Plik reads
# only ell <= 396: lensing mixes multipoles, so a short CAMB range would
# bias the low-ell spectra.
CAMB_SPECTRA_LMAX = 1200
# The spectrum emulator covers 2 <= ell < 5000; the script checks that
# coverage is complete and finite.
EMULATOR_ELL_STOP = 5000
# The 0.2 chi2 rule of the Cocoa accuracy tests: a point passes when the
# prediction distance is below 0.2.
VECTOR_ERROR_TARGET = 0.2
# Effective number of relativistic species (Cocoa's 3.046, written out
# because CAMB's own default is 3.044) and the summed neutrino mass in
# eV, carried by one massive state; build_model checks the mass against
# the sampler YAML.
NNU = 3.046
MNU = 0.06
# The CAMB accuracy settings of the project's MCMC runs: those of
# mcmc/EXAMPLE_MCMC1.yaml, the CAMB counterpart of the cosmic-shear
# likelihood that EXAMPLE_EMUL2_MCMC2.yaml combines with Planck (golden
# rule 3: every emulator-vs-CAMB comparison runs at MCMC settings).
# lens_potential_accuracy = 1 of the same file is passed in
# camb_spectra.
CAMB_NUMERICS = {
    "AccuracyBoost": 1.05,
    "lSampleBoost": 1.0,
    "lAccuracyBoost": 1.0,
    "k_per_logint": 10,
    "kmax": 10.0,
    "accurate_massive_neutrino_transfers": False,
    "neutrino_hierarchy": "degenerate",
    "MassiveNuMethod": "Nu_best",
    "meffsterile": 0.0,
    "TCMB": 2.7255,
    "bbn_predictor": "PRIMAT_Yp_DH_ErrorMC_2021.dat",
    "Alens": 1.0,
    "omk": 0.0,
    "recombination_model": "Recfast",
    "reionization_model": "TanhReionization",
    "non_linear_model": "Halofit",
    "initial_power_model": "InitialPowerLaw",
    "DoLateRadTruncation": True,
}

# The test points. CAMB takes H0 first, so each point is defined inside
# the sampler cuts; CAMB's numerical acoustic scale then becomes the
# shared input of both predictions. Columns are H0, omega_b h^2,
# omega_c h^2, 10^9 A_s, n_s, w0, wa. The fiducial lies near the centers
# of the sampler's reference distributions. Its tilt and amplitude are
# rounded, and CAMB computes theta_* from the chosen H0. The other points
# move H0 up or down by about 4 to 5 km/s/Mpc and vary the densities.
LCDM_POINTS = {
    "fiducial": (
        67.32,
        0.022383,
        0.12011,
        2.10,
        0.966,
        -1.0,
        0.0,
    ),
    "interior_high_h0": (
        71.0,
        0.0230,
        0.1135,
        2.23,
        0.980,
        -1.0,
        0.0,
    ),
    "interior_low_h0": (
        62.0,
        0.0215,
        0.1300,
        1.94,
        0.950,
        -1.0,
        0.0,
    ),
}
FAMILY_POINTS = {
    "lcdm": LCDM_POINTS,
}
# The numbered mcmc/EXAMPLE_EMUL2_MCMC<case>.yaml whose theory block each
# family loads. LSST Y1 has no w0wa EMUL2 sampler with Planck.
FAMILY_CASE = {
    "lcdm": 2,
}
# The cosmology cuts of the sampler, applied to every reference point
# before the comparison: H0 below the background_caps limit, Omega_m
# inside the omegam_cap box, omega_b h^2 below the emulators' cap.
H0_MAX = 85.0
OMEGAM_RANGE = (
    0.2,
    0.475,
)
OMEGABH2_MAX = 0.035


def build_model(
    family,  # cosmology family selecting the sampler configuration
    tau_override,  # optional override of the reionization optical depth
):
    """Load the CMB emulators, the cuts and Plik from the sampler YAML.

    The candidate needs only the acoustic-scale and spectrum emulators
    for Plik; the other theory blocks of the sampler serve the BAO,
    supernova and cosmic-shear likelihoods and are left out. The model
    keeps the sampler's background_caps and omegam_cap likelihoods, so a
    point outside the sampler cuts scores -inf here as in a chain.

    Arguments:
      family       = a key of FAMILY_CASE.
      tau_override = None, or the optical depth to use at every point.

    Returns:
      (model, nuisances, tau, source): the Cobaya model, the fixed Plik
      foreground and calibration values, the optical depth and the
      sampler YAML path relative to Cocoa/.

    Raises:
      ValueError when the YAML names another Plik file or neutrino mass;
      RuntimeError when H0 or the spectra come from a provider other than
      the two emulators.
    """
    from cobaya.input import get_default_info
    from cobaya.model import get_model
    from cobaya.yaml import yaml_load_file

    case = FAMILY_CASE[family]
    source = Path(f"projects/lsst_y1/mcmc/EXAMPLE_EMUL2_MCMC{case}.yaml")
    example = yaml_load_file(str(ROOT / source))
    theory = {
        "emultheta": example["theory"]["emultheta"],
        "emulcmb": example["theory"]["emulcmb"],
    }
    likelihood = {
        "background_caps": example["likelihood"]["background_caps"],
        "omegam_cap": example["likelihood"]["omegam_cap"],
        PLIK: example["likelihood"][PLIK],
    }
    if likelihood[PLIK]["clik_file"] != PLIK_FILE:
        raise ValueError(f"Unexpected Plik file in {source}.")

    # Fix each foreground and calibration parameter at its Plik
    # reference: the center of its ref distribution when it is sampled,
    # else its fixed value.
    nuisances = {}
    for name, spec in get_default_info(PLIK, "likelihood")["params"].items():
        if isinstance(spec, Mapping) and "prior" in spec:
            ref = spec["ref"]
            if isinstance(ref, Mapping):
                nuisances[name] = ref["loc"]
            else:
                nuisances[name] = ref
        elif isinstance(spec, Mapping):
            nuisances[name] = spec["value"]
        else:
            nuisances[name] = spec

    # The cosmology block of the sampler that the two emulators and the
    # cuts read. logA is sampled; As and As_1e9 are derived from it.
    cosmology_names = (
        "logA",
        "ns",
        "thetastar",
        "omegabh2",
        "omegach2",
        "w",
        "wa",
        "w0pwa",
        "mnu",
        "tau",
        "omegamh2",
        "H0",
        "omegam",
        "omegab",
    )
    params = {}
    for name in cosmology_names:
        if name in example["params"]:
            params[name] = example["params"][name]
    # tau is sampled in this sampler: its default is the center of the
    # reference distribution. A fixed tau (a "value" entry) is read as is.
    if "value" in params["tau"]:
        tau = params["tau"]["value"]
    else:
        tau = params["tau"]["ref"]["loc"]
    if tau_override is not None:
        tau = tau_override
        if "value" in params["tau"]:
            params["tau"]["value"] = tau
    if params["mnu"]["value"] != MNU:
        raise ValueError(f"Unexpected neutrino mass in {source}.")

    model = get_model(
        {
            "theory": theory,
            "likelihood": likelihood,
            "params": params | nuisances,
            "stop_at_error": True,
        },
    )
    providers = model.provider.requirement_providers
    if (
        set(model.theory) != {"emultheta", "emulcmb"}
        or "emultheta" != str(providers.get("H0"))
        or "emulcmb" != str(providers.get("Cl"))
    ):
        model.close()
        raise RuntimeError(
            f"Expected emulator providers for H0 and spectra in {source}.")
    return (
        model,
        nuisances,
        tau,
        source,
    )


def camb_params(
    cosmology,  # cosmological parameters for the CAMB reference
    h0,  # Hubble constant in km/s/Mpc
):
    """Set the reference CAMB cosmology at the tabulated Hubble constant.

    Arguments:
      cosmology = {"omegabh2", "omegach2", "As_1e9", "ns", "tau", "w",
                  "wa": values} of one point.
      h0        = Hubble constant in km/s/Mpc.

    Returns:
      the configured camb.CAMBparams.
    """
    import camb

    return camb.set_params(
        H0=h0,
        ombh2=cosmology["omegabh2"],
        omch2=cosmology["omegach2"],
        As=1e-9*cosmology["As_1e9"],
        ns=cosmology["ns"],
        tau=cosmology["tau"],
        w=cosmology["w"],
        wa=cosmology["wa"],
        dark_energy_model="ppf",
        mnu=MNU,
        nnu=NNU,
        # the N_eff of the neutrino split; CAMB's own default is 3.044
        standard_neutrino_neff=NNU,
        num_massive_neutrinos=1,
        halofit_version="mead2020",
        **CAMB_NUMERICS,
    )


def camb_spectra(
    params,  # configured CAMB parameters
    lmax,  # largest CMB multipole requested
):
    """Compute lensed CAMB spectra up to lmax.

    Arguments:
      params = the camb.CAMBparams of camb_params.
      lmax   = largest CMB multipole requested.

    Returns:
      ({"tt", "ee", "te": raw C_ell in microkelvin squared}, 100 theta_*,
      Omega_m = Omega_b + Omega_cdm + Omega_nu).
    """
    import camb

    # Include lensing out to high enough multipoles that truncating the
    # theory at the Plik likelihood's small lmax does not bias low-ell Cl.
    params.set_for_lmax(
        lmax=max(lmax, CAMB_SPECTRA_LMAX),
        lens_potential_accuracy=1,
        lens_margin=150,
        k_eta_fac=2.5,
        lens_k_eta_reference=18000.0,
    )
    results = camb.get_results(params)
    total = results.get_total_cls(
        lmax=lmax,
        CMB_unit="muK",
        raw_cl=True,
    )
    omega_m = (
        results.get_Omega("baryon")
        + results.get_Omega("cdm")
        + results.get_Omega("nu")
    )
    # get_total_cls columns are TT, EE, BB, TE; BB (column 2) is unused.
    return (
        {
            "tt": total[:, 0],
            "ee": total[:, 1],
            "te": total[:, 3],
        },
        results.get_derived_params()["thetastar"],
        omega_m,
    )


def spectral_errors(
    reference,  # reference CMB spectra
    candidate,  # candidate CMB spectra
    lmax,  # upper multipole of the comparison band, per spectrum
):
    """Summarize the fractional spectrum residuals over the Plik band.

    Arguments:
      reference = {"tt", "te", "ee": CAMB C_ell}.
      candidate = {"tt", "te", "ee": EMUL2 C_ell}, same units.
      lmax      = {spectrum: upper multipole of the band}.

    Returns:
      for each spectrum, the root-mean-square and largest fractional
      residual and the largest residual in
      D_ell = ell (ell + 1) C_ell / (2 pi).
    """
    errors = {}
    for cl, limit in lmax.items():
        band = slice(PLIK_ELL_MIN, limit + 1)
        delta = candidate[cl][band] - reference[cl][band]
        # TE crosses zero. Normalize its residual to sqrt(TT EE) at each
        # ell to keep it finite while retaining a local scale.
        if "te" == cl:
            scale = np.sqrt(reference["tt"][band]*reference["ee"][band])
        else:
            scale = reference[cl][band]
        fraction = delta/scale
        ell = np.arange(PLIK_ELL_MIN, limit + 1)
        delta_dl = delta*ell*(ell + 1)/(2*np.pi)
        errors[cl] = {
            "rms_fraction": float(np.sqrt(np.mean(fraction**2))),
            "max_abs_fraction": float(np.max(np.abs(fraction))),
            "max_abs_Dl_uK2": float(np.max(np.abs(delta_dl))),
        }
    return errors


def plik_spectrum_error(
    plik,  # Plik likelihood
    nuisances,  # fixed foreground and calibration values
    reference,  # reference CMB spectra
    candidate,  # candidate CMB spectra
    chi2_camb,  # Plik chi-squared of the CAMB prediction
    chi2_candidate,  # Plik chi-squared of the candidate
):
    """Score the model residual with Plik's fixed Gaussian precision.

    At fixed foregrounds and calibration, the Plik bandpowers are linear
    in the input spectra. Reflecting the residual about CAMB cancels the
    linear term against the observed data and leaves the prediction
    distance Delta chi2 = delta_d^T C^-1 delta_d on those bandpowers.

    Worked form: let r be the CAMB spectra and delta the candidate minus
    CAMB. For a Gaussian likelihood,
    chi2(r + t delta) = chi2(r) - 2 t b + t^2 Delta chi2, where b is the
    term against the data. The mean at t = +1 and t = -1 cancels the
    linear terms. The same mean at t = +1/2 and -1/2 gives one quarter of
    the distance; the function checks this factor to confirm the
    quadratic form.

    Arguments:
      plik           = the Plik likelihood instance of the model.
      nuisances      = the fixed foreground and calibration values.
      reference      = {"tt", "te", "ee": CAMB C_ell} in microkelvin^2.
      candidate      = {"tt", "te", "ee": EMUL2 C_ell}, same units.
      chi2_camb      = Plik chi2 of the CAMB spectra.
      chi2_candidate = Plik chi2 of the EMUL2 spectra (t = +1).

    Returns:
      the prediction distance Delta chi2.

    Raises:
      ValueError when a shifted spectrum is nonpositive, a chi2 is not
      finite, or the result is negative beyond roundoff.
    """
    # The emulated spectra cover more multipoles than the computed CAMB
    # reference; truncate each candidate spectrum to the reference length
    # before subtracting.
    delta = {}
    for cl in SPECTRA:
        delta[cl] = candidate[cl][:len(reference[cl])] - reference[cl]
    scores = {1.0: chi2_candidate}
    for offset in (
        -1.0,
        0.5,
        -0.5,
    ):
        spectra = {}
        for cl in SPECTRA:
            spectra[cl] = reference[cl] + offset*delta[cl]
        for cl in ("tt", "ee"):
            if np.any(0 >= spectra[cl][PLIK_ELL_MIN:]):
                raise ValueError(
                    f"Nonpositive {cl.upper()} at residual amplitude {offset}")
        scores[offset] = float(-2*plik.log_likelihood(spectra, **nuisances))
        if not np.isfinite(scores[offset]):
            raise ValueError(
                f"Nonfinite Plik chi2 at residual amplitude {offset}")
    error = (scores[1.0] + scores[-1.0])/2 - chi2_camb
    half_error = (scores[0.5] + scores[-0.5])/2 - chi2_camb
    np.testing.assert_allclose(
        error,
        4*half_error,
        rtol=1e-7,
        atol=1e-9,
    )
    if -1e-10 > error:
        raise ValueError(
            f"Negative Delta chi2 between the predicted Plik bandpowers: "
            f"{error}")
    return max(0.0, error)


def compare_point(
    model,  # the Cobaya model of build_model (emulators, cuts and Plik)
    nuisances,  # the fixed Plik foreground and calibration values
    values,  # one row of LCDM_POINTS
    tau,  # the optical depth of this family
):
    """Compare CAMB and the joint sampler's emulated spectra at one point.

    Arguments:
      model     = the Cobaya model of build_model.
      nuisances = the fixed Plik foreground and calibration values.
      values    = one row of LCDM_POINTS.
      tau       = the optical depth of this family.

    Returns:
      (result, spectra): the JSON-ready summary of this point, and
      {"camb", "emul2": {"tt", "te", "ee": raw C_ell in microkelvin
      squared}}.

    Raises:
      ValueError or RuntimeError when the point leaves the sampler cuts,
      the emulator coverage is incomplete, or a score is not finite.
    """
    (
        h0,
        ombh2,
        omch2,
        as_1e9,
        ns,
        w,
        wa,
    ) = values
    cosmology = {
        "omegabh2": ombh2,
        "omegach2": omch2,
        "As_1e9": as_1e9,
        "ns": ns,
        "tau": tau,
        "w": w,
        "wa": wa,
    }
    plik = model.likelihood[PLIK]
    lmax = plik.get_requirements()["Cl"]
    # Plik must request each of TT, TE and EE up to PLIK_ELL_MAX
    expected_lmax = {}
    for cl in SPECTRA:
        expected_lmax[cl] = PLIK_ELL_MAX
    if lmax != expected_lmax:
        raise RuntimeError(f"Unexpected Plik spectrum requirements: {lmax}")

    (
        reference,
        target_theta,
        omega_m,
    ) = camb_spectra(
        camb_params(cosmology, h0),
        max(lmax.values()),
    )
    inside = (
        h0 < H0_MAX
        and OMEGAM_RANGE[0] < omega_m < OMEGAM_RANGE[1]
        and OMEGABH2_MAX > ombh2
    )
    if not inside:
        raise ValueError(
            f"Reference point outside the sampler cosmology cuts: {values}")

    # Both predictions use the same acoustic scale. The EMUL2 sampler
    # receives that scale and the sampled coordinates Plik needs:
    # logA = ln(10^10 A_s) = ln(10 * 10^9 A_s) is the sampled amplitude.
    point = dict(cosmology)
    point["thetastar"] = float(target_theta)
    point["w0pwa"] = w + wa
    point["logA"] = float(np.log(10.0*as_1e9))
    sample = {}
    for name in model.parameterization.sampled_params():
        sample[name] = point[name]
    posterior = model.logposterior(sample, cached=False)
    if not np.isfinite(posterior.logpost):
        raise ValueError(
            f"Point outside the sampler support or invalid: {sample}")
    # {derived name: value}; strict=True refuses lists of different length
    outputs = dict(
        zip(
            model.parameterization.derived_params(),
            posterior.derived,
            strict=True,
        ),
    )
    candidate = model.provider.get_Cl(units="FIRASmuK2")
    for cl, limit in lmax.items():
        covered = candidate[cl][2:EMULATOR_ELL_STOP]
        if len(covered) != EMULATOR_ELL_STOP - 2 or not np.all(np.isfinite(covered)):
            raise RuntimeError(f"EMUL2 has incomplete {cl.upper()} coverage.")
        if "te" != cl and not np.all(0 < candidate[cl][PLIK_ELL_MIN:limit + 1]):
            raise RuntimeError(
                f"EMUL2 has nonpositive {cl.upper()} in the Plik band.")

    chi2_camb = float(-2*plik.log_likelihood(reference, **nuisances))
    index = list(model.likelihood).index(PLIK)
    chi2_emul2 = float(-2*posterior.loglikes[index])
    if not np.isfinite(chi2_camb) or not np.isfinite(chi2_emul2):
        raise RuntimeError("Nonfinite Plik score.")
    distance = plik_spectrum_error(
        plik=plik,
        nuisances=nuisances,
        reference=reference,
        candidate=candidate,
        chi2_camb=chi2_camb,
        chi2_candidate=chi2_emul2,
    )
    inputs = dict(cosmology)
    inputs["H0"] = h0
    inputs["thetastar"] = float(target_theta)
    inputs["mnu"] = MNU
    result = {
        "input": inputs,
        "H0_emulated": float(outputs["H0"]),
        "prediction_delta_chi2": distance,
        "spectral_errors": spectral_errors(
            reference,
            candidate,
            lmax,
        ),
    }
    spectra = {
        "camb": reference,
        "emul2": candidate,
    }
    return (
        result,
        spectra,
    )


def plot_spectrum_residuals(
    report,  # recorded model inputs and Plik multipole range
    spectra_path,  # archive of raw TT, TE and EE in microkelvin squared
):
    """Draw the fractional EMUL2 minus CAMB residuals over the Plik band.

    TT and EE use their respective CAMB spectra as the denominator. TE
    crosses zero, so its residual uses sqrt(C_TT C_EE) at each multipole.
    PNG and PDF figures are written alongside the input spectra.
    """
    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    from matplotlib.ticker import MaxNLocator

    colors = (
        "#0072B2",
        "#E69F00",
        "#CC79A7",
    )
    styles = (
        "-",
        "--",
        "-.",
    )
    point_labels = {
        "fiducial": "Fiducial",
        "interior_high_h0": "Test A",
        "interior_low_h0": "Test B",
    }
    widths = (2.4, 1.8, 1.3)
    markers = ("o", "s", "D")
    band = report["plik"]
    with np.load(spectra_path) as saved, matplotlib.rc_context():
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
        matplotlib.rcParams['axes.labelsize'] = 24
        matplotlib.rcParams['xtick.labelsize'] = 22
        matplotlib.rcParams['ytick.labelsize'] = 19
        ell = saved["ell"]
        order = list(saved["spectrum_order"])
        if set(SPECTRA) != set(order) or 3 != len(order):
            raise ValueError(f"{spectra_path}: expected TT, TE and EE, found {order}.")
        retained = (band["ell_min"] <= ell) & (ell <= band["ell_max"])
        expected = np.arange(band["ell_min"], band["ell_max"] + 1)
        if not np.array_equal(ell[retained], expected):
            raise ValueError(f"{spectra_path}: incomplete multipole range for Plik.")
        fig, axes = plt.subplots(
            nrows=3,
            sharex=True,
            figsize=(9, 7),
        )
        try:
            for ax, cl in zip(axes, SPECTRA, strict=True):
                ax.axhline(y=0, color="0.55", linewidth=0.7)
                for name, point in report["families"]["lcdm"].items():
                    prefix = f"lcdm__{name}__"
                    reference = saved[prefix + "camb"][:, retained]
                    candidate = saved[prefix + "emul2"][:, retained]
                    index = order.index(cl)
                    delta = candidate[index] - reference[index]
                    scale = reference[index]
                    if "te" == cl:
                        tt = reference[order.index("tt")]
                        ee = reference[order.index("ee")]
                        scale = np.sqrt(tt * ee)
                    if not np.all(0 < scale) or not np.all(np.isfinite(delta)):
                        raise ValueError(f"{spectra_path}: invalid {cl.upper()} for {name}.")
                    case = list(LCDM_POINTS).index(name)
                    ax.plot(
                        ell[retained],
                        100 * delta / scale,
                        color=colors[case],
                        linestyle=styles[case],
                        linewidth=widths[case],
                        marker=markers[case],
                        markersize=4,
                        markevery=45,
                        label=point_labels[name],
                    )
                ax.set_ylabel(cl.upper(), rotation=0, labelpad=25)
                ax.yaxis.set_label_position("right")
                ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
                ax.set_xlim(band["ell_min"], band["ell_max"])
            axes[-1].set_xlabel(r"Multipole $\ell$")
            fig.supylabel("Residual [%]", x=0.02, fontsize=24)
            handles, labels = axes[0].get_legend_handles_labels()
            legend = fig.legend(
                handles=handles,
                labels=labels,
                loc="upper center",
                ncol=len(labels),
                frameon=False,
                fontsize=22,
            )
            fig.align_ylabels(axes)
            fig.subplots_adjust(
                left=0.18,
                right=0.90,
                top=0.9,
                bottom=0.1,
                hspace=0.15,
            )
            # The legend sits above every panel. Its lower edge must clear
            # the axes, which contain all clipped curves and reference lines.
            fig.canvas.draw()
            renderer = fig.canvas.get_renderer()
            legend_box = legend.get_window_extent(renderer=renderer)
            for ax in axes:
                if legend_box.overlaps(ax.get_window_extent(renderer=renderer)):
                    raise ValueError("The CMB legend overlaps a spectrum panel.")
            for suffix in (".png", ".pdf"):
                figure_path = spectra_path.with_name("cmb_emulator_residuals" + suffix)
                fig.savefig(fname=figure_path, dpi=180)
        finally:
            plt.close(fig)


def report_status(report):
    """Return a failing status for an empty record or any missed accuracy target."""
    count = 0
    passing = 0
    target = report["prediction_delta_chi2_target"]
    if not np.isfinite(target) or 0 >= target:
        raise ValueError("The saved prediction-distance target must be finite and positive.")
    for points in report["families"].values():
        for values in points.values():
            count += 1
            distance = values["prediction_delta_chi2"]
            if np.isfinite(distance) and 0 <= distance < target:
                passing += 1
    report["points_below_target"] = passing
    report["number_of_points"] = count
    print(f"{passing}/{count} points at Δχ² < {target:g}", flush=True)
    if 0 == count or passing != count:
        return 1
    return 0


def main():
    """Run the comparison at the selected points and print it.

    Side effects: with --output, writes the JSON report and an NPZ of
    the paired spectra next to it (creating the folder).
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--family",
        choices=FAMILY_POINTS,
        action="append",
    )
    parser.add_argument(
        "--point",
        choices=LCDM_POINTS,
        action="append",
    )
    parser.add_argument(
        "--tau",
        type=float,
        help="Override the optical depth at every selected point",
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--redraw",
        type=Path,
        metavar="REPORT.json",
        help="Draw the residuals from a previous JSON report and its paired NPZ",
    )
    args = parser.parse_args()
    if args.redraw is not None:
        fresh_options = (
            args.family,
            args.point,
            args.tau,
            args.output,
        )
        if any(value is not None for value in fresh_options):
            parser.error("--redraw takes only the saved report path.")
        report = json.loads(args.redraw.read_text())
        spectra_path = args.redraw.with_name(f"{args.redraw.name}.npz")
        if ".json" == args.redraw.suffix:
            spectra_path = args.redraw.with_suffix(".npz")
        status = report_status(report)
        if 0 != status:
            return status
        plot_spectrum_residuals(report=report, spectra_path=spectra_path)
        return status

    import camb
    import torch

    # the sampler's tau prior is [0.04, 0.10]
    if args.tau is not None and not 0.04 <= args.tau <= 0.10:
        parser.error(
            f"--tau {args.tau} is outside the sampler prior [0.04, 0.10]")
    output = None
    if args.output is not None:
        output = args.output.resolve()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.chdir(ROOT)
    camb_settings = {
        "version": camb.__version__,
        "nnu": NNU,
        "standard_neutrino_neff": NNU,
        "num_massive_neutrinos": 1,
        "mnu": MNU,
        "halofit_version": "mead2020",
        "dark_energy_model": "ppf",
        "spectra_lmax_requested": CAMB_SPECTRA_LMAX,
        "lens_potential_accuracy": 1,
        "lens_margin": 150,
        "k_eta_fac": 2.5,
        "lens_k_eta_reference": 18000.0,
    }
    camb_settings.update(CAMB_NUMERICS)
    report = {
        "camb": camb_settings,
        "plik": {
            "file": PLIK_FILE,
            "ell_min": PLIK_ELL_MIN,
            "ell_max": PLIK_ELL_MAX,
            "criterion": "gauss",
        },
        "emulator_ell_range": [2, EMULATOR_ELL_STOP - 1],
        "prediction_delta_chi2_target": VECTOR_ERROR_TARGET,
        "emul2": {},
        "families": {},
    }
    raw_spectra = {
        "ell": np.arange(PLIK_ELL_MAX + 1),
        "spectrum_order": np.asarray(SPECTRA),
    }
    families = args.family
    if families is None:
        families = list(FAMILY_POINTS)
    for family in families:
        # keep the family's points the user named with --point; without
        # --point, every point of the family
        points = {}
        for name, values in FAMILY_POINTS[family].items():
            if args.point is None or name in args.point:
                points[name] = values
        if not points:
            parser.error(f"No selected points belong to {family}")
        (
            model,
            nuisances,
            tau,
            source,
        ) = build_model(family, args.tau)
        with model:
            smica = Path(model.likelihood[PLIK].clik_file) / "clik/lkl_0"
            metadata = (smica / "_mdb").read_text().splitlines()
            required = {
                "criterion str gauss",
                f"lmin int {PLIK_ELL_MIN}",
                f"lmax int {PLIK_ELL_MAX}",
            }
            if not required.issubset(metadata):
                raise ValueError(
                    f"Load the fixed Gaussian Plik file for ell "
                    f"{PLIK_ELL_MIN}-{PLIK_ELL_MAX}: {smica}")
            report["plik"]["nuisance_parameters"] = nuisances
            providers = model.provider.requirement_providers
            report["emul2"][family] = {
                "sampler_yaml": str(source),
                "theories": list(model.theory),
                "H0_provider": str(providers["H0"]),
                "Cl_provider": str(providers["Cl"]),
                "tau": tau,
            }
            report["families"][family] = {}
            for name, values in points.items():
                (
                    result,
                    spectra,
                ) = compare_point(
                    model,
                    nuisances,
                    values,
                    tau,
                )
                report["families"][family][name] = result
                if output is not None:
                    for label, prediction in spectra.items():
                        stacked = []
                        for cl in SPECTRA:
                            stacked.append(prediction[cl][:PLIK_ELL_MAX + 1])
                        raw_spectra[f"{family}__{name}__{label}"] = np.stack(stacked)
                distance = result["prediction_delta_chi2"]
                print(f"{family}/{name}  Δχ²(EMUL2)={distance:.1e}", flush=True)
        # The with block has closed the model; deleting the name also
        # drops the object, so the next family's networks never share
        # memory with this family's.
        del model
    status = report_status(report)
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        spectra_file = output.with_name(f"{output.name}.npz")
        if ".json" == output.suffix:
            spectra_file = output.with_suffix(".npz")
        np.savez_compressed(spectra_file, **raw_spectra)
        output.write_text(json.dumps(report, indent=2) + "\n")
        plot_spectrum_residuals(report=report, spectra_path=spectra_file)
    return status


if "__main__" == __name__:
    raise SystemExit(main())
