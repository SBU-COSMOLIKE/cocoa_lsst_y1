"""Compare the full EMUL2 CMB prediction with CAMB in Plik.

Run in activated Cocoa:
    python projects/lsst_y1/tests/compare_cmb_emulators_camb.py \
      --output projects/lsst_y1/tests/data_vector/figures/cmb_emulator_accuracy.json

An optional --output path saves the JSON report and a same-stem NPZ of
raw C_ell in microkelvin squared. Set OMP_NUM_THREADS to change CAMB's
thread count. BLAS and Torch use one thread.

The comparison uses LSST Y1's LCDM EMUL2 sampler with Planck
(mcmc/EXAMPLE_EMUL2_MCMC2.yaml).

How one point is compared:
  - both families use their acoustic-scale emulator to compute H0 from
    100 θ* and the densities;
  - the spectrum emulator uses that H0 to predict TT, TE and EE;
  - CAMB supplies the reference spectra and the shared acoustic scale;
  - the prediction Δχ² uses the Plik covariance with fixed foreground
    and calibration parameters.

The optical depth uses the center of the sampler YAML's reference
distribution unless --tau sets another supported value.
"""

import argparse
from collections.abc import Mapping
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[3]
os.environ["ROOTDIR"] = str(ROOT)
# Set the thread counts before CAMB, NumPy or Torch loads: each library
# reads its count once, when it loads. OpenMP runs CAMB (1 thread unless
# the user sets OMP_NUM_THREADS: the comparison takes under a minute);
# BLAS stays serial. The script runs in one process, so Cobaya's MPI
# support stays off.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OPENBLAS_DEFAULT_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["COBAYA_NOMPI"] = "1"
sys.path.insert(0, str(ROOT / "cobaya"))
sys.path.insert(0, str(ROOT / "external_modules/code/CAMB"))

import camb
from cobaya.input import get_default_info
from cobaya.model import get_model
from cobaya.yaml import yaml_load_file
import numpy as np
import torch


# The Planck 2018 high-ell Plik TT, TE, EE likelihood and its clik file.
PLIK = "planck_2018_highl_plik.TTTEEE"
PLIK_FILE = "plc_3.0/hi_l/plik/plik_rd12_HM_v22b_TTTEEE_33_396.clik"
SPECTRA = (
    "tt",
    "te",
    "ee",
)
# The SMICA header in the file named 33_396 starts at ell=35.
# (SMICA is the clik likelihood format of this file; main reads its
# multipole range from clik/lkl_0/_mdb.)
PLIK_ELL_MIN = 35
PLIK_ELL_MAX = 396
# CAMB computes the lensed spectra to ell 1200 even though Plik reads
# only ell <= 396: lensing mixes multipoles, so a short CAMB range would
# bias the low-ell spectra.
CAMB_SPECTRA_LMAX = 1200
# The spectrum emulator covers 2 <= ell < 5000; the script checks that
# coverage is complete and finite.
EMULATOR_ELL_STOP = 5000
# The 0.2 chi2 rule of the Cocoa accuracy tests: a point passes when
# the prediction distance is below 0.2.
VECTOR_ERROR_TARGET = 0.2
# Effective number of relativistic species (3.046, as on the CAMB route) and the
# summed neutrino mass in eV, carried by one massive state; build_model
# checks the mass against the sampler YAML.
NNU = 3.046
MNU = 0.06
# Use the complete LSST Y1 MCMC CAMB settings for both spectra and
# acoustic scale. The YAML is the source of the pinned numerical controls.
CAMB_SOURCE = Path("projects/lsst_y1/mcmc/EXAMPLE_MCMC1.yaml")
CAMB_NUMERICS = yaml_load_file(str(ROOT / CAMB_SOURCE))["theory"]["camb"]["extra_args"]
if (
    CAMB_NUMERICS["halofit_version"] != "mead2020"
    or CAMB_NUMERICS["nnu"] != NNU
    or CAMB_NUMERICS["standard_neutrino_neff"] != NNU
    or CAMB_NUMERICS["num_massive_neutrinos"] != 1
):
    raise ValueError(f"Unexpected CAMB controls in {CAMB_SOURCE}")

# Supply H0 to CAMB first to define points within the physical cuts. Its
# numerical acoustic scale then becomes the shared input for both emulators.
# Columns are H0, omega_b h^2, omega_c h^2, 10^9 A_s, ns, w0, wa.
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
FAMILY_POINTS = {"lcdm": LCDM_POINTS}
# The numbered mcmc/EXAMPLE_EMUL2_MCMC<case>.yaml whose theory block each
# family loads.
FAMILY_CASE = {"lcdm": 2}


def build_model(
    family,  # cosmology family selecting the sampler configuration
    tau_override,  # optional override of the reionization optical depth
):
    """Load the CMB providers, prior, and Plik input from the sampler YAML.

    The candidate needs the acoustic-scale and spectrum emulators for
    Plik. The remaining sampler theories supply the DES likelihood.

    Returns:
      (model, nuisances, tau, source): the Cobaya model, the fixed Plik
      foreground and calibration values, the optical depth and the
      sampler YAML path.
    """
    case = FAMILY_CASE[family]
    source = Path(f"projects/lsst_y1/mcmc/EXAMPLE_EMUL2_MCMC{case}.yaml")
    example = yaml_load_file(str(ROOT / source))
    theory = {
        "emultheta": example["theory"]["emultheta"],
        "emulcmb": example["theory"]["emulcmb"],
    }
    likelihood = {
        "background_caps": example["likelihood"]["background_caps"],
        PLIK: example["likelihood"][PLIK],
    }
    if likelihood[PLIK]["clik_file"] != PLIK_FILE:
        raise ValueError(f"Unexpected Plik file in {source}.")

    # Fix each foreground and calibration parameter at its Plik reference.
    nuisances = {}
    for name, spec in get_default_info(PLIK, "likelihood")["params"].items():
        if isinstance(spec, Mapping) and "prior" in spec:
            ref = spec["ref"]
            nuisances[name] = ref["loc"] if isinstance(ref, Mapping) else ref
        else:
            nuisances[name] = spec["value"] if isinstance(spec, Mapping) else spec

    cosmology_names = (
        "logA",
        "ns",
        "thetastar",
        "cmb_theta_100",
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
    tau = params["tau"]["ref"]["loc"]
    if tau_override is not None:
        tau = tau_override
    params["tau"] = {"value": tau}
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
        raise RuntimeError(f"Expected emulator providers for H0 and spectra in {source}.")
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
    """Set the reference CAMB cosmology at the tabulated Hubble constant."""
    return camb.set_params(
        H0=h0,
        ombh2=cosmology["omegabh2"],
        omch2=cosmology["omegach2"],
        As=1e-9 * cosmology["As_1e9"],
        ns=cosmology["ns"],
        tau=cosmology["tau"],
        w=cosmology["w"],
        wa=cosmology["wa"],
        mnu=MNU,
        lmax=CAMB_SPECTRA_LMAX,
        **CAMB_NUMERICS,
    )


def camb_spectra(
    params,  # configured CAMB parameters
    lmax,  # largest CMB multipole requested
):
    """Compute lensed CAMB spectra up to lmax.

    Returns:
      ({"tt", "ee", "te": raw C_ell in microkelvin squared}, 100 θ*,
      Omega_m = Omega_b + Omega_cdm + Omega_nu).
    """
    # Include lensing out to high enough multipoles that truncating the
    # theory at the Plik likelihood's small lmax does not bias low-ell Cl.
    params.set_for_lmax(lmax=max(lmax, CAMB_SPECTRA_LMAX), lens_potential_accuracy=1)
    results = camb.get_results(params)
    total = results.get_total_cls(
        lmax=lmax,
        CMB_unit="muK",
        raw_cl=True,
    )
    # get_total_cls columns are TT, EE, BB, TE; BB (column 2) is unused.
    return (
        {
            "tt": total[:, 0],
            "ee": total[:, 1],
            "te": total[:, 3],
        },
        results.get_derived_params()["thetastar"],
        results.get_Omega("baryon") + results.get_Omega("cdm") + results.get_Omega("nu"),
    )


def spectral_errors(
    reference,  # reference CMB spectra
    candidate,  # candidate CMB spectra
    lmax,  # upper multipole of the comparison band
):
    """Summarize the fractional spectrum residuals over the Plik band.

    Returns:
      for each spectrum, the root-mean-square and largest fractional
      residual and the largest residual in D_ell = ell (ell + 1) C_ell / 2 pi.
    """
    errors = {}
    for cl, limit in lmax.items():
        band = slice(PLIK_ELL_MIN, limit + 1)
        delta = candidate[cl][band] - reference[cl][band]
        # TE crosses zero. Normalize its residual to sqrt(TT EE) at
        # each ell to keep it finite while retaining a local scale.
        scale = (
            np.sqrt(reference["tt"][band] * reference["ee"][band])
            if "te" == cl else reference[cl][band]
        )
        fraction = delta / scale
        ell = np.arange(PLIK_ELL_MIN, limit + 1)
        delta_dl = delta * ell * (ell + 1) / (2 * np.pi)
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

    At fixed foregrounds and calibration, the differences in Plik bandpowers
    are linear in the input spectra. Reflecting the residual about CAMB
    cancels the linear observed-data term and leaves the prediction distance
    Δχ² = delta_d.T @ C_inverse @ delta_d on those bandpowers.

    Worked form: let r be the CAMB spectra and delta the candidate minus
    CAMB. For a Gaussian likelihood, χ²(r + t delta) = χ²(r) - 2 t b + t² Δχ²,
    where b is the term against the data. The mean at t = ±1 cancels the
    linear terms. The same mean at t = ±1/2 gives one quarter the
    distance. The test checks this factor to confirm the quadratic form.

    Raises:
      ValueError when a shifted spectrum is nonpositive, a χ² is not
      finite, or the result is negative beyond roundoff.
    """
    # The emulated spectra cover more multipoles than the computed CAMB
    # reference; truncate each candidate spectrum to the reference length
    # before subtracting.
    delta = {cl: candidate[cl][:len(reference[cl])] - reference[cl] for cl in SPECTRA}
    scores = {1.0: chi2_candidate}
    for offset in (
        -1.0,
        0.5,
        -0.5,
    ):
        spectra = {cl: reference[cl] + offset * delta[cl] for cl in SPECTRA}
        for cl in ("tt", "ee"):
            if np.any(0 >= spectra[cl][PLIK_ELL_MIN:]):
                raise ValueError(
                    f"Nonpositive {cl.upper()} at residual "
                    f"amplitude {offset}",
                )
        scores[offset] = float(-2 * plik.log_likelihood(spectra, **nuisances))
        if not np.isfinite(scores[offset]):
            raise ValueError(f"Nonfinite Plik chi2 at residual amplitude {offset}")
    error = (scores[1.0] + scores[-1.0]) / 2 - chi2_camb
    half_error = (scores[0.5] + scores[-0.5]) / 2 - chi2_camb
    np.testing.assert_allclose(
        error,
        4 * half_error,
        rtol=1e-7,
        atol=1e-9,
    )
    if -1e-10 > error:
        raise ValueError(
            f"Negative Δχ² between the predicted Plik "
            f"bandpowers: {error}",
        )
    return error


def compare_point(
    model,  # the Cobaya model of build_model (emulators and Plik)
    nuisances,  # the fixed Plik foreground and calibration values
    values,  # one row of LCDM_POINTS
    tau,  # the optical depth of this family
):
    """Compare CAMB and the joint sampler's emulated spectra at one point.

    Arguments:
      model = the Cobaya model of build_model (emulators and Plik).
      nuisances = the fixed Plik foreground and calibration values.
      values = one row of LCDM_POINTS.
      tau = the optical depth of this family.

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
    if not (58 <= h0 <= 80 and 0.2 < omega_m < 0.475 and 0.035 > ombh2):
        raise ValueError(f"Reference point outside the sampler background cuts: {values}")

    # Both predictions use the same acoustic scale. The EMUL2 sampler
    # receives only that scale and the sampled coordinates needed by Plik.
    point = cosmology | {
        "thetastar": float(target_theta),
        "w0pwa": w + wa,
        "logA": math.log(10 * as_1e9),
    }
    sample = {}
    for name in model.parameterization.sampled_params():
        sample[name] = point[name]
    posterior = model.logposterior(sample, cached=False)
    if not np.isfinite(posterior.logpost):
        raise ValueError(f"Point outside the sampler support or invalid: {sample}")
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
            raise RuntimeError(f"EMUL2 has nonpositive {cl.upper()} in the Plik band.")

    chi2_camb = float(-2 * plik.log_likelihood(reference, **nuisances))
    chi2_emul2 = float(-2 * posterior.loglikes[list(model.likelihood).index(PLIK)])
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
    result = {
        "input": cosmology | {
            "H0": h0,
            "thetastar": float(target_theta),
            "mnu": MNU,
        },
        "H0_emulated": float(outputs["H0"]),
        "prediction_delta_chi2": distance,
        "spectral_errors": spectral_errors(
            reference,
            candidate,
            lmax,
        ),
    }
    return result, {"camb": reference, "emul2": candidate}


def main():
    """Run the comparison at the selected families and points and print it."""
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
        help="Override optical depth at every selected point",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.tau is not None and not 0.04 <= args.tau <= 0.10:
        parser.error(f"--tau {args.tau} is outside the working interval [0.04, 0.10]")
    output = args.output.resolve() if args.output is not None else None
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    os.chdir(ROOT)
    report = {
        "camb": {
            "version": camb.__version__,
            "nnu": NNU,
            "num_massive_neutrinos": 1,
            "spectra_lmax_requested": CAMB_SPECTRA_LMAX,
            "lens_potential_accuracy": 1,
        } | CAMB_NUMERICS,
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
    distances = []
    for family in args.family or FAMILY_POINTS:
        # keep the family's points the user named with --point; without
        # --point, every point of the family
        points = {
            name: point for name, point in FAMILY_POINTS[family].items()
            if args.point is None or name in args.point
        }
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
                    f"35–396: {smica}",
                )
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
            for name, point in points.items():
                result, spectra = compare_point(
                    model,
                    nuisances,
                    point,
                    tau,
                )
                report["families"][family][name] = result
                if output is not None:
                    for label, prediction in spectra.items():
                        raw_spectra[f"{family}__{name}__{label}"] = np.stack(
                            [prediction[cl][:PLIK_ELL_MAX + 1] for cl in SPECTRA],
                        )
                distance = result["prediction_delta_chi2"]
                distances.append(distance)
                print(f"{family}/{name}  Δχ²(EMUL2)={distance:.1e}", flush=True)
        # The with block has closed the model; deleting the name also drops
        # the object, so the next family's networks never share memory
        # with this family's.
        del model
    # summing the boolean comparisons counts them (True counts as 1): the
    # number of points whose prediction distance is below the target
    within_target = sum(distance < VECTOR_ERROR_TARGET for distance in distances)
    report["points_below_target"] = within_target
    report["number_of_points"] = len(distances)
    print(
        f"{within_target}/{len(distances)} points at Δχ² < {VECTOR_ERROR_TARGET:g}",
        flush=True,
    )
    if output is not None:
        output.parent.mkdir(parents=True, exist_ok=True)
        spectra_file = output.with_name(f"{output.name}.npz")
        if ".json" == output.suffix:
            spectra_file = output.with_suffix(".npz")
        np.savez_compressed(spectra_file, **raw_spectra)
        output.write_text(json.dumps(report, indent=2) + "\n")


if "__main__" == __name__:
    main()
