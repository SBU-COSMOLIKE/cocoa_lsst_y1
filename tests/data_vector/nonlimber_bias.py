"""Compare FKEM and SVD galaxy clustering with independently varied quadratic bias.

The study sets both multipole limits to 250 and disables both early exits.
The production LSST likelihood uses 225. Five raw quadratic biases have
uniform priors from −3 to 3. Linear bias, intrinsic alignments, all other
nuisance priors and the ΛCDM cosmology come from the 3×2pt example.

Run steps → fisher → points → contours → compare in one output directory.
The step check tests the local bias derivatives before the shared Fisher code
builds the 32-dimensional precision. Compare evaluates 25 joint prior draws
and 25 draws inside its joint 95% ellipsoid, subject to the same priors.
Contours marginalizes the prior-bounded Fisher distribution in each plane.
The distances measure agreement between projection methods on the survey
data vector. Both methods can share numerical or physical approximations.

Radial repeats the largest discrepancy in each group at two resolutions.
Windows splits the fiducial clustering spectrum and angular correlation at
each supplied wavenumber cut. Both redraw commands read only saved results.
"""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from cobaya.parameterization import Parameterization
from cobaya.prior import Prior
from cobaya.yaml import yaml_dump
from scipy.linalg import solve_triangular
from scipy.stats import chi2

from shared_test_units.fisher import compute_matter_emulator_fisher
from shared_test_units.freeze import configure_nmodels_threads
from shared_test_units.projection_suites import _check_native_threads
from shared_test_units.suites import nmodels_current_info


B2 = tuple(f"LSST_B2_{i}" for i in range(1, 6))
LIKE = "lsst_y1.combo_3x2pt"


def configuration(
    u,  # LSST test configuration and model constructor
    mode,  # fkem, svd5, svd16 or the refined fisher configuration
):
    """Expand the live 3×2pt ΛCDM model, then change only declared study controls.

    Return Cobaya settings, the named fiducial and the per-bin amplitude cuts.
    """
    info, center = nmodels_current_info(u=u, example="example2")
    likelihood = info["likelihood"][LIKE]
    if (
        likelihood["bias_model"] != [
            0,
            0,
            0,
            1,
            0,
            0,
        ]
        or 0 != likelihood["IA_model"]
        or -1. != info["params"]["w"]["value"]
        or -1. != info["params"]["w0pwa"]["value"]
    ):
        raise ValueError("The source NLA, bias or ΛCDM model has changed.")
    likelihood.update(
        lmax_nonlimber=250,
        nonlimber_lowrank_lmax=250,
        nonlimber_tolerance_gg=0.,
        nonlimber_tolerance_gs=0.,
        nonlimber_lowrank_gg=int(mode in ("svd5", "svd16")),
        nonlimber_lowrank_rank=16 if "svd16" == mode else 5,
    )
    if "fisher" == mode:
        likelihood.update(accuracyboost=2., integration_accuracy=4)
    # Rewrite the one max-over-five amplitude prior as five equivalent
    # inequalities. The shared Fisher accepts each declared hard cut in
    # the form (amplitude / A) * (bias / B)**2 <= limit.
    prior = info["prior"]
    if set(prior) != {"emulator_omegabh2_cap", "amplitude_cut"}:
        raise ValueError("Review the live extra priors before using this study.")
    from cobaya.yaml import yaml_load_file

    benchmark = Path(u.TESTS_DIR) / "fisher_reference/3x2pt/benchmark.yaml"
    split = yaml_load_file(str(benchmark))["prior"]
    cuts = {"emulator_omegabh2_cap": (
        "omegab",
        "H0",
        1.,
        100.,
        .035,
    )}
    ratios = []
    for i, quadratic in enumerate(B2, 1):
        linear = f"LSST_B1_{i}"
        b = center[linear]
        ratio = f"({linear}/{b})**2"
        ratios.append(ratio)
        label = "amplitude_cut_" + linear
        expected = (f"lambda As_1e9, {linear}: "
                    f"0.0 if (As_1e9/2.1)*{ratio} <= 8 else -np.inf")
        if ast.dump(ast.parse(split[label])) != ast.dump(ast.parse(expected)):
            raise ValueError(f"Review the per-bin amplitude cut for {linear}.")
        cuts[label] = (
            "As_1e9",
            linear,
            2.1,
            b,
            8.,
        )
        # Lazeyras et al. Eq. 5.2 (https://arxiv.org/abs/1511.01096) gives
        # nonzero centers only. Each quadratic bias is sampled independently.
        center[quadratic] = .412 - 2.143*b + .929*b**2 + .008*b**3
        spec = info["params"][quadratic]
        if 0. != spec.pop("value"):
            raise ValueError(f"Changed production fiducial for {quadratic}.")
        spec["prior"] = {"min": -3., "max": 3.}
    if split["emulator_omegabh2_cap"] != prior["emulator_omegabh2_cap"]:
        raise ValueError("The physical baryon-density support changed.")
    linear_names = ", ".join(f"LSST_B1_{i}" for i in range(1,6))
    expected = (f"lambda As_1e9, {linear_names}: 0.0 if "
                f"(As_1e9/2.1)*max({', '.join(ratios)}) <= 8 else -np.inf")
    if ast.dump(ast.parse(prior["amplitude_cut"])) != ast.dump(ast.parse(expected)):
        raise ValueError("The source max-over-bins amplitude prior changed.")
    info["prior"] = {name: split[name] for name in cuts}
    if 32 != len(center) or not all(0 < abs(center[n]) < 3 for n in B2):
        raise ValueError("Expected five nonzero quadratic-bias centers in 32 dimensions.")
    return (
        info,
        center,
        cuts,
    )


def describe(
    info,  # resolved Cobaya model with the study controls
    center,  # named fiducial cosmology and nuisance coordinates
):
    """Serialize the resolved physics and numerical controls for each stage.

    Return YAML with the expanded model and ordered fiducial coordinates.
    """
    from cobaya.input import update_info

    # Cobaya resolves the sampled coordinates here without constructing CAMB.
    prior = Prior(Parameterization(info["params"]), info_prior=info["prior"])
    values = np.array([center[n] for n in prior.params])
    if set(center) != set(prior.params) or not np.isfinite(prior.logps(x=values)).all():
        raise ValueError("The complete fiducial is outside the run's prior.")
    update_info(info)
    return yaml_dump({"center": center, "model": info})


def prediction(
    model,  # active Cobaya model owning the native project state
    ci,  # loaded LSST native interface for this process
    point,  # one complete named cosmology and nuisance vector
):
    """Read the native full-precision mean and confirm its evaluated likelihood.

    Return one survey mean including zero entries for discarded angles.
    """
    result = model.logposterior(params_values=point, cached=True)
    vector = np.array(ci.compute_data_vector_masked())
    native = model.likelihood[LIKE].compute_logp(datavector=vector)
    if not np.isfinite(result.logpost) or not np.isfinite(vector).all():
        raise ValueError(f"Invalid survey prediction at {point}")
    np.testing.assert_allclose(
        result.loglike,
        native,
        rtol=1.e-12,
        atol=1.e-8,
    )
    return vector


def model_at_center(
    u,  # LSST test configuration and model constructor
    ci,  # loaded LSST native interface for this process
    info,  # resolved Cobaya model with the study controls
    center,  # named fiducial cosmology and nuisance coordinates
):
    """Initialize one native model per process and verify its actual thread maximum.

    Return the open model, native mean and masked survey precision.
    """
    model = u.make_model(info)
    model.likelihood[LIKE].set_cache_size(0)
    vector = prediction(
        model=model,
        ci=ci,
        point=center,
    )
    _check_native_threads(ci=ci, expected=int(os.environ["COCOA_TEST_OMP_THREADS"]))
    np.testing.assert_array_equal(ci.get_nonlimber_tolerance(), [0., 0.])
    # cosmo2D.h exposes the SVD settings. structs.h defines the initial
    # fields of the single native limits object containing the FKEM cap.
    import ctypes

    class LimitsPrefix(ctypes.Structure):
        """Leading fields of structs.h’s native limits object, through the FKEM cap."""

        _fields_ = [
            ("a_min", ctypes.c_double),
            ("a_min_hm", ctypes.c_double),
            ("k_cH0", ctypes.c_double * 2),
            ("LMIN_tab", ctypes.c_int),
            ("LMAX_NOLIMBER", ctypes.c_int),
        ]

    library = ctypes.CDLL(ci.__file__)
    controls = (
        LimitsPrefix.in_dll(library, "limits").LMAX_NOLIMBER,
        library.get_lowrank_DD_GG_lmax(),
        library.get_use_lowrank_DD_GG(),
        library.get_lowrank_DD_GG_nrank(),
    )
    like = info["likelihood"][LIKE]
    expected = (
        250,
        250,
        like["nonlimber_lowrank_gg"],
        like["nonlimber_lowrank_rank"],
    )
    if controls != expected:
        raise ValueError(f"Compiled FKEM/SVD controls {controls} differ from {expected}.")
    print(
        f"Native FKEM/SVD caps, SVD switch and rank: {controls}; "
        f"OpenMP maximum {os.environ['COCOA_TEST_OMP_THREADS']}; BLAS 1",
        flush=True,
    )
    return (
        model,
        vector,
        np.array(ci.get_inv_cov_masked()),
    )


def fisher_stage(
    u,  # LSST test configuration and model constructor
    ci,  # loaded LSST native interface for this process
    output,  # directory holding this study’s models, predictions and plots
    comm,  # MPI communicator, or None for a single process
):
    """Verify the saved bias step checks, then build the local 32D Fisher.

    The step record must match the resolved high-accuracy configuration.
    The shared five-point derivative code adds the stated Gaussian prior precision.
    """
    (
        info,
        center,
        cuts,
    ) = configuration(u, "fisher")
    checks = json.loads((output / "quadratic_stencils.json").read_text())
    model_hash = hashlib.sha256(describe(info, center).encode()).hexdigest()
    if checks.get("config_sha256") != model_hash:
        raise ValueError("The quadratic-bias step check used a different configuration.")
    if not all(.01 > checks[n]["relative_derivative_difference"] for n in B2):
        raise ValueError(
            "A quadratic-bias derivative changed by at least 1% from h to 2h.",
        )
    (
        model,
        _,
        metric,
    ) = model_at_center(
        u=u,
        ci=ci,
        info=info,
        center=center,
    )
    with model:
        compute_matter_emulator_fisher(
            model=model,
            likelihood=model.likelihood[LIKE],
            center=center,
            precision=metric,
            params=info["params"],
            output=output,
            amplitude_bias_cuts=cuts,
            single_step=True,
            sample=False,
            mpi_comm=comm,
        )

def step_stage(
    u,  # LSST test configuration and model constructor
    ci,  # loaded LSST native interface for this process
    output,  # directory holding this study’s models, predictions and plots
):
    """Test five-point derivatives at h and 2h; isolate the zero-bias switch.

    Save the six centered offsets needed for each pair of five-point derivatives.
    Also save the symmetric jump across the native b₂ = 0 branch in lens bin 1.
    """
    (
        info,
        center,
        _,
    ) = configuration(u, "fisher")
    (
        model,
        vector,
        metric,
    ) = model_at_center(
        u=u,
        ci=ci,
        info=info,
        center=center,
    )
    with model:
        model_hash = hashlib.sha256(describe(info, center).encode()).hexdigest()
        checked = {"config_sha256": model_hash}
        raw = {}
        for name in B2:
            h = .025 * abs(center[name])
            shifted = {}
            for j in (
                -4,
                -2,
                -1,
                1,
                2,
                4,
            ):
                trial = dict(center)
                trial[name] += j*h
                shifted[j] = prediction(
                    model=model,
                    ci=ci,
                    point=trial,
                ) - vector
            derivatives = []
            for j in (1, 2):
                slope = (shifted[-2*j] - 8*shifted[-j] + 8*shifted[j] - shifted[2*j])
                derivatives.append(slope/(12*j*h))
            base, double = derivatives
            change = double-base
            norm = base @ metric @ base
            if not np.isfinite(norm) or 0. >= norm:
                raise ValueError(f"The local {name} response is unresolved.")
            change_fraction = float(np.sqrt((change @ metric @ change) / norm))
            checked[name] = {
                "center": center[name],
                "h": h,
                "relative_derivative_difference": change_fraction,
            }
            raw[name] = np.array([shifted[j] for j in (
                -4,
                -2,
                -1,
                1,
                2,
                4,
            )])
        zero = []
        epsilon = 1.e-5
        for sign in (
            -2,
            -1,
            0,
            1,
            2,
        ):
            trial = dict(center)
            trial[B2[0]] = sign*epsilon
            zero.append(prediction(
                model=model,
                ci=ci,
                point=trial,
            ))
        jump = .5*(zero[1]+zero[3]) - zero[2]
        checked["zero_switch"] = {
            "name": B2[0],
            "epsilon": epsilon,
            "even_jump_delta_chi2_at_zero": float(jump @ metric @ jump),
        }
        np.testing.assert_array_equal(
            vector,
            prediction(
                model=model,
                ci=ci,
                point=center,
            ),
        )
        np.savez_compressed(
            output / "quadratic_stencils.npz",
            shifted_multipliers=[
                -4,
                -2,
                -1,
                1,
                2,
                4,
            ],
            fiducial=vector,
            precision=metric,
            zero_multipliers=[
                -2,
                -1,
                0,
                1,
                2,
            ],
            zero_vectors=zero,
            **raw,
        )
        (output / "quadratic_stencils.json").write_text(
            json.dumps(checked, indent=2)+"\n",
        )
        print(json.dumps(checked, indent=2), flush=True)


def point_stage(
    u,  # LSST test configuration and model constructor
    output,  # directory holding this study’s models, predictions and plots
):
    """Keep exactly 25 joint prior draws and 25 bounded full-dimensional Fisher draws.

    The focused proposal uses the Cholesky factor of the full Fisher precision.
    Both groups obey the Cobaya priors, including the amplitude–bias cuts.
    """
    (
        info,
        center,
        _,
    ) = configuration(u, "fisher")
    definition = describe(info, center)
    if definition != (output / "fisher_config.yaml").read_text():
        raise ValueError(
            "Fisher configuration changed before selecting the model points.",
        )
    prior = Prior(Parameterization(info["params"]), info_prior=info["prior"])
    with np.load(output / "fisher.npz") as saved:
        names = saved["names"].tolist()
        fisher = saved["fisher"]
        mu = saved["center"]
        np.testing.assert_array_equal(mu, [center[n] for n in names])
    factor = np.linalg.cholesky(fisher)
    selected = []
    trials = []
    threshold = chi2.ppf(.95, len(names))
    for group, seed in (("prior", 25025), ("focused", 25026)):
        rng = np.random.default_rng(seed)
        rows = []
        ids = []
        for i in range(1000000):
            if "prior" == group:
                proposal = prior.sample(ignore_external=True, random_state=rng)[0]
                values = dict(zip(
                    prior.params,
                    proposal,
                    strict=True,
                ))
                row = [values[n] for n in names]
            else:
                normal = rng.normal(size=len(names))
                if normal @ normal > threshold:
                    continue
                row = mu + solve_triangular(
                    factor.T,
                    normal,
                    lower=False,
                )
                values = dict(zip(
                    names,
                    row,
                    strict=True,
                ))
            parameters = np.array([values[n] for n in prior.params])
            if not np.isfinite(prior.logps(x=parameters)).all():
                continue
            if not all(-3. < values[n] < 3. for n in B2):
                continue
            ids.append(i)
            rows.append(row)
            if 25 == len(rows):
                break
        if 25 != len(rows) or not np.all(0 < np.ptp(rows, axis=0)):
            raise ValueError(f"Insufficient joint {group} draws: {len(rows)}")
        selected.extend(rows)
        trials.extend(ids)
    deviations = np.array(selected) - mu
    distances = np.einsum(
        "ij,ij->i",
        deviations @ fisher,
        deviations,
    )
    if np.any(distances[25:] > threshold):
        raise ValueError("A focused draw falls outside the joint 95% region.")
    np.savez_compressed(
        output / "bias_points.npz",
        names=names,
        values=selected,
        group=["prior"]*25+["focused"]*25,
        proposal_indices=trials,
        group_seeds=[25025, 25026],
        mahalanobis2=distances,
        cutoff=threshold,
        fisher_sha256=hashlib.sha256((output / "fisher.npz").read_bytes()).hexdigest(),
    )


def contour_stage(output):
    """Marginalize the prior-bounded 32D Fisher over the other 30 coordinates."""
    from shared_test_units.fisher import (
        _matter_emulator_contours,
        sample_matter_emulator_fisher,
    )

    sample_matter_emulator_fisher(output=output)
    panels = {}
    with np.load(output / "bounded_samples.npz") as record:
        for bias in B2:
            contours = _matter_emulator_contours(record=record, names=[bias, "omegam"])
            panels[bias] = contours["panels"]["omegam"]
    saved = {"panels": panels, "levels": [.95, .68]}
    (output / "bias_contours.json").write_text(json.dumps(saved) + "\n")


def compare_stage(
    u,  # LSST test configuration and model constructor
    ci,  # loaded LSST native interface for this process
    output,  # directory holding this study’s models, predictions and plots
    comm,  # MPI communicator, or None for a single process
):
    """Compare common cosmologies with FKEM, SVD rank 5, and SVD rank 16.

    Evaluate both engines at the three configurations, then restore FKEM at the
    fiducial. Save the vectors and precision before checking focused distances.
    """
    rank = 0 if comm is None else comm.rank
    size = 1 if comm is None else comm.size
    with np.load(output / "bias_points.npz") as table:
        names = table["names"].tolist()
        values = table["values"]
        groups = table["group"]
        fisher_hash = hashlib.sha256((output / "fisher.npz").read_bytes()).hexdigest()
        if table["fisher_sha256"].item() != fisher_hash:
            raise ValueError("The saved points and Fisher calculation do not match.")
    indices = list(range(
        rank,
        len(values),
        size,
    ))
    point_hash = hashlib.sha256((output / "bias_points.npz").read_bytes()).hexdigest()
    predictions = {}
    precision = None
    for mode in (
        "fkem",
        "svd5",
        "svd16",
        "restore",
    ):
        (
            info,
            center,
            _,
        ) = configuration(u, "fkem" if "restore" == mode else mode)
        (
            model,
            fiducial,
            metric,
        ) = model_at_center(
            u=u,
            ci=ci,
            info=info,
            center=center,
        )
        with model:
            if "restore" == mode:
                np.testing.assert_array_equal(fiducial, first_center)
                sizes = ci.compute_data_vector_3x2pt_real_sizes()
                break
            if precision is None:
                first_center = fiducial
                precision = metric
            np.testing.assert_array_equal(metric, precision)
            rows = []
            for i in indices:
                group = "broad" if 25 > i else "focused"
                print(f"[rank {rank}] {mode} point {i} ({group})", flush=True)
                point = dict(zip(
                    names,
                    values[i],
                    strict=True,
                ))
                rows.append(prediction(
                    model=model,
                    ci=ci,
                    point=point,
                ))
            np.savez_compressed(
                output / f"{mode}_rank{rank}.npz",
                point_indices=indices,
                predictions=rows,
                fiducial=fiducial,
                source_sha256=point_hash,
            )
            np.testing.assert_array_equal(
                fiducial,
                prediction(
                    model=model,
                    ci=ci,
                    point=center,
                ),
            )
            predictions[mode] = np.array(rows)
    batch = (indices, predictions)
    if comm is None:
        gathered = [batch]
    else:
        gathered = comm.gather(batch, root=0)
    if rank:
        return
    ids = np.concatenate([batch[0] for batch in gathered])
    order = np.argsort(ids)
    np.testing.assert_array_equal(ids[order], np.arange(50))
    full = {}
    for mode in predictions:
        full[mode] = np.concatenate([batch[1][mode] for batch in gathered])[order]
    if 3 != len(sizes) or sum(sizes) != full["fkem"].shape[1]:
        raise ValueError(f"Unexpected 3×2pt layout: {sizes}")
    clustering_offset = sum(sizes[:2])
    records = {}
    scores = []
    for a, b in (
        ("fkem", "svd16"),
        ("fkem", "svd5"),
        ("svd5", "svd16"),
    ):
        delta = full[a] - full[b]
        # Only clustering switches engine; read its actual offset from the library.
        np.testing.assert_array_equal(delta[:, :clustering_offset], 0.)
        distance = np.einsum(
            "ij,ij->i",
            delta @ precision,
            delta,
        )
        if not np.isfinite(distance).all() or 0 > min(distance):
            raise ValueError("The survey prediction distance is invalid.")
        scores.append(distance)
        records[a+"_"+b] = {
            "broad_max": float(max(distance[:25])),
            "focused_max": float(max(distance[25:])),
            "broad_below_0p2": int(sum(.2 > distance[:25])),
            "focused_below_0p2": int(sum(.2 > distance[25:])),
        }
    np.savez_compressed(
        output / "bias_comparison.npz",
        precision=precision,
        scores=scores,
        **full,
    )
    (output / "bias_comparison.json").write_text(json.dumps(records, indent=2)+"\n")
    print(json.dumps(records, indent=2), flush=True)
    plot_comparison(output)
    # This compares two numerical models. The broad prior is diagnostic;
    # every focused pair must meet the stated survey-distance tolerance.
    for distance in scores:
        check_focused_agreement(
            distances=distance,
            groups=groups,
            limit=u.CHI2_TOLERANCE,
        )


def check_focused_agreement(
    distances,  # full-vector squared distances for one pair of projections
    groups,  # prior or focused label of each saved row
    limit,  # strict upper bound for focused squared distances
):
    """Require every focused prediction to pass, retaining broad-tail diagnostics."""
    focused = distances["focused" == np.asarray(groups)]
    if 25 != focused.size or not np.all(focused < limit):
        raise ValueError(
            "Expected 25 focused FKEM–SVD distances strictly below the limit.",
        )


def radial_stage(
    u,  # LSST test configuration and model constructor
    ci,  # loaded LSST native interface for this process
    output,  # directory holding this study’s models, predictions and plots
):
    """Double radial resolution at the largest discrepancy in each group."""
    with np.load(output / "bias_comparison.npz") as previous:
        distance = previous["scores"][0]
        precision = previous["precision"]
        old = {name: previous[name] for name in ("fkem", "svd16")}
    indices = [int(np.argmax(distance[:25])), 25+int(np.argmax(distance[25:]))]
    with np.load(output / "bias_points.npz") as points:
        names = points["names"].tolist()
        coords = points["values"][indices]
    predictions = {}
    for boost in (1,2):
        for mode in ("fkem", "svd16"):
            label = mode+f"_radial{boost}"
            print(f"BEGIN {label} fiducial", flush=True)
            (
                info,
                center,
                _,
            ) = configuration(u, mode)
            info["likelihood"][LIKE]["nonlimber_accuracyboost"] = float(boost)
            (
                model,
                fiducial,
                metric,
            ) = model_at_center(
                u=u,
                ci=ci,
                info=info,
                center=center,
            )
            with model:
                np.testing.assert_array_equal(precision, metric)
                rows = []
                for index, values in zip(
                    indices,
                    coords,
                    strict=True,
                ):
                    print(f"BEGIN {label} point {index}", flush=True)
                    point = dict(zip(
                        names,
                        values,
                        strict=True,
                    ))
                    rows.append(prediction(
                        model=model,
                        ci=ci,
                        point=point,
                    ))
                    print(f"END {label} point {index}", flush=True)
                print(f"BEGIN {label} fiducial restoration", flush=True)
                np.testing.assert_array_equal(
                    prediction(
                        model=model,
                        ci=ci,
                        point=center,
                    ),
                    fiducial,
                )
            predictions[label] = np.asarray(rows)
            if 1 == boost:
                # Replaying with a different OpenMP team may change rounding.
                difference = predictions[label] - old[mode][indices]
                if 1.e-12 < np.max(np.einsum(
                    "ij,ij->i",
                    difference @ metric,
                    difference,
                )):
                    raise ValueError(f"{label} does not reproduce the saved predictions.")
    scores = {}
    for a,b in (
        ("fkem_radial1","svd16_radial1"),
        ("fkem_radial2","svd16_radial2"),
        ("fkem_radial1","fkem_radial2"),
        ("svd16_radial1","svd16_radial2"),
    ):
        diff = predictions[a]-predictions[b]
        scores[a+"__"+b] = np.einsum(
            "ij,ij->i",
            diff @ precision,
            diff,
        ).tolist()
    np.savez_compressed(
        output / "radial_comparison.npz",
        point_indices=indices,
        names=names,
        coordinates=coords,
        precision=precision,
        **predictions,
    )
    (output / "radial_comparison.json").write_text(
        json.dumps(
            {"point_indices":indices, "delta_chi2":scores},
            indent=2,
        )+"\n",
    )
    print(json.dumps(scores, indent=2), flush=True)


def windows_stage(
    u,  # LSST test configuration and model constructor
    ci,  # loaded LSST native interface for this process
    output,  # directory holding this study’s models, predictions and plots
    samples,  # number of logarithmically spaced wavenumber cuts
):
    """Split both clustering observables at k_cut/D(z); save every lens bin.

    A negative cut gives the full result. Each positive cut splits that same
    observable into infrared and ultraviolet contributions. The output axes
    are cutoff, lens bin and either angular bin or multipole.
    """
    from shared_test_units.projection_suites import (
        W_GG_SCALE_CUT_NONLIMBER_RTOL,
        W_GG_SCALE_CUT_PARTITION_RTOL,
    )

    cut = np.geomspace(
        .015,
        4.,
        samples,
    )
    ells = np.array([
        10.,
        100.,
        249.,
        250.,
        500.,
    ])
    tables = {"kcut_h_Mpc": cut, "ells": ells}
    for mode in ("fkem", "svd16"):
        (
            info,
            center,
            _,
        ) = configuration(u, mode)
        (
            model,
            original,
            _,
        ) = model_at_center(
            u=u,
            ci=ci,
            info=info,
            center=center,
        )
        like = model.likelihood[LIKE]
        tables["theta_arcmin"] = np.asarray(ci.get_binning_real_space()).ravel()
        if tables["theta_arcmin"].shape != (like.ntheta,):
            raise ValueError("Native angular-bin centers have the wrong shape.")
        direct = np.array(ci.w_gg_tomo()).diagonal(axis1=1, axis2=2).T
        for observable in ("w", "Cl"):
            def window(
                kcut,  # present-day wavenumber cut in h/Mpc, negative to disable
                ir,  # 1 for the infrared part, 0 for the ultraviolet part
            ):
                """Read all lens-bin autos for one side of the physical wavenumber cut."""
                if "w" == observable:
                    return np.array(ci.w_gg_kwindow_tomo(kmax=kcut, keep_ir=ir))
                autos, _ = ci.C_gg_kwindow_tomo_ells(
                    kmax=kcut,
                    keep_ir=ir,
                    ells=ells,
                )
                autos = np.array(autos)
                if autos.shape != (len(B2), len(ells)):
                    raise ValueError(
                        "Clustering spectra must have one row per lens auto.",
                    )
                return autos
            prefix = mode+"_"+observable
            full = window(-1., 1)
            if "w" == observable:
                relative = np.max(abs(direct-full), axis=1) / np.max(abs(direct), axis=1)
                if not np.all(relative <= W_GG_SCALE_CUT_NONLIMBER_RTOL):
                    raise ValueError(
                        f"The {mode} window-off correlation differs: {relative}",
                    )
            # A C-library error terminates the interpreter. Preserve completed
            # nodes for long comparisons and verify their physics before reuse.
            snapshot = output / (prefix + "_partial.npz")
            digest = hashlib.sha256(describe(info, center).encode()).hexdigest()
            ir, uv = [], []
            if snapshot.exists():
                with np.load(snapshot) as saved:
                    np.testing.assert_array_equal(saved["cut"], cut)
                    np.testing.assert_array_equal(saved["full"], full)
                    if saved["config_sha256"].item() != digest:
                        raise ValueError(f"Stale window inputs in {snapshot}.")
                    ir = list(saved["ir"])
                    uv = list(saved["uv"])
            for index in range(len(ir), len(cut)):
                progress = f"{prefix}: {index+1}/{len(cut)}, kcut={cut[index]:.17g}"
                print(progress + " IR", flush=True)
                ir.append(window(cut[index], 1))
                print(progress + " UV", flush=True)
                uv.append(window(cut[index], 0))
                temporary = snapshot.with_suffix(".tmp.npz")
                np.savez(
                    temporary,
                    cut=cut,
                    full=full,
                    ir=ir,
                    uv=uv,
                    config_sha256=digest,
                )
                temporary.replace(snapshot)
            ir = np.array(ir)
            uv = np.array(uv)
            scale = np.abs(ir) + np.abs(uv)
            if not np.all(np.abs(ir+uv-full) <= W_GG_SCALE_CUT_PARTITION_RTOL*scale):
                raise ValueError(f"Window partition failed for {prefix}.")
            tables[prefix+"_full"] = full
            tables[prefix+"_ir"] = ir
            tables[prefix+"_uv"] = uv
        np.testing.assert_array_equal(
            original,
            prediction(
                model=model,
                ci=ci,
                point=center,
            ),
        )
        model.close()
    np.savez_compressed(output / "clustering_windows.npz", **tables)
    plot_windows(output)


def set_figure_style():
    """Use the shared LSST typeface and line conventions inside an rc_context."""
    import matplotlib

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


def plot_windows(output):
    """Show the fraction above each scale in the middle lens bin, for both engines."""
    import matplotlib
    import matplotlib.pyplot as plt

    with matplotlib.rc_context(), np.load(output / "clustering_windows.npz") as tables:
        set_figure_style()
        fig, axes = plt.subplots(
            2,
            2,
            figsize=(11., 7.5),
            sharex=True,
            sharey=True,
            layout="constrained",
        )
        theta = tables["theta_arcmin"]
        angles = [int(np.argmin(abs(np.log(theta/t)))) for t in (
            5.,
            30.,
            100.,
        )]
        modes = (("fkem", "FKEM"), ("svd16", "SVD, rank 16"))
        for row, (mode, title) in enumerate(modes):
            for col, observable in enumerate(("Cl", "w")):
                ax = axes[row, col]
                ir = abs(tables[mode+"_"+observable+"_ir"][:, 2, :])
                uv = abs(tables[mode+"_"+observable+"_uv"][:, 2, :])
                fraction = np.divide(
                    uv,
                    ir+uv,
                    out=np.full_like(uv, np.nan),
                    where=0 < ir+uv,
                )
                indices = [
                    0,
                    1,
                    2,
                ] if 0 == col else angles
                for (
                    index,
                    color,
                    line,
                ) in zip(
                    indices,
                    (
                        "#0072B2",
                        "#E69F00",
                        "#CC79A7",
                    ),
                    (
                        "-",
                        "--",
                        ":",
                    ),
                    strict=True,
                ):
                    label = (rf"$\ell={tables['ells'][index]:.0f}$" if 0 == col
                             else rf"$\theta={theta[index]:.0f}^\prime$")
                    ax.semilogx(
                        tables["kcut_h_Mpc"],
                        fraction[:, index],
                        color=color,
                        linestyle=line,
                        linewidth=2.5,
                        label=label,
                    )
                ax.set_ylim(-.03, 1.03)
                ax.tick_params(labelsize=15)
                if 0 == row:
                    ax.set_title(
                        ("Clustering power", "Angular correlation")[col],
                        fontsize=21,
                    )
                    ax.legend(
                        loc="upper center",
                        bbox_to_anchor=(.5,1.24),
                        ncol=3,
                        frameon=False,
                        fontsize=14,
                    )
                if 0 == col:
                    ax.set_ylabel(title+"\nAbsolute UV fraction", fontsize=17)
                if 1 == row:
                    ax.set_xlabel(r"$k_{\rm cut}(z=0)\ [h\,{\rm Mpc}^{-1}]$", fontsize=19)
        fig.savefig(output / "clustering_windows.png", dpi=180)
        fig.savefig(output / "clustering_windows.pdf")
        plt.close(fig)


def plot_comparison(output):
    """Show saved FKEM–SVD distances on bounded Fisher marginals in five bias planes."""
    import matplotlib
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm

    with np.load(output / "bias_points.npz") as table:
        labels = table["names"].tolist()
        x = table["values"][:, labels.index("omegam")]
        biases = table["values"][:, [labels.index(name) for name in B2]]
        groups = table["group"]
    with np.load(output / "bias_comparison.npz") as table:
        score = table["scores"][0]
    curves = json.loads((output / "bias_contours.json").read_text())
    if curves["levels"] != [.95, .68]:
        raise ValueError("Expected the 95% and 68% bounded Fisher contours in order.")
    with matplotlib.rc_context():
        set_figure_style()
        fig, axes = plt.subplots(
            2,
            3,
            figsize=(13.5, 7.8),
            layout="constrained",
        )
        positive = score[0. < score]
        lower = .1
        if positive.size:
            lower = min(lower, 10. ** np.floor(np.log10(positive.min())))
        norm = LogNorm(
            vmin=lower,
            vmax=1.,
            clip=True,
        )
        for index, bias in enumerate(B2):
            ax = axes.flat[index]
            for level, segments in zip(
                curves["levels"],
                curves["panels"][bias],
                strict=True,
            ):
                for number, segment in enumerate(segments):
                    vertices = np.asarray(segment)
                    ax.plot(
                        vertices[:, 0],
                        vertices[:, 1],
                        color="0.25",
                        linestyle="--" if .95 == level else "-",
                        linewidth=1.4 if .95 == level else 1.8,
                        zorder=1,
                        label=f"{level:.0%} Fisher contour" if 0 == number else None,
                    )
            for (
                kind,
                marker,
                label,
            ) in (
                (
                    "prior",
                    "o",
                    "Broad prior",
                ),
                (
                    "focused",
                    "D",
                    "Fisher-focused",
                ),
            ):
                keep = groups == kind
                dots = ax.scatter(
                    x[keep],
                    biases[keep, index],
                    c=np.maximum(score[keep], lower),
                    marker=marker,
                    edgecolors="black",
                    s=48,
                    linewidths=.65,
                    cmap="viridis",
                    norm=norm,
                    label=label,
                )
            ax.set_xlabel(r"$\Omega_{\rm m}$", fontsize=18)
            ax.set_ylabel(rf"$b_2^{{({index+1})}}$", fontsize=18)
            ax.set_ylim(-3.15, 3.15)
            ax.tick_params(labelsize=14)
        legend_ax = axes.flat[-1]
        legend_ax.set_axis_off()
        handles, names = ax.get_legend_handles_labels()
        legend_ax.legend(
            handles,
            names,
            loc="upper left",
            frameon=False,
            fontsize=16,
            title="Marginalized parameter planes",
            title_fontsize=16,
        )
        color_ax = legend_ax.inset_axes([
            .07,
            .15,
            .86,
            .08,
        ])
        bar = fig.colorbar(
            dots,
            cax=color_ax,
            orientation="horizontal",
            extend="max" if 1. < score.max() else "neither",
        )
        bar.set_label(r"FKEM–SVD rank 16 $\Delta\chi^2$", fontsize=16)
        fig.savefig(output / "bias_comparison.png", dpi=180)
        fig.savefig(output / "bias_comparison.pdf")
        plt.close(fig)


def main(
    u,  # LSST test configuration and model constructor
    ci,  # loaded LSST native interface for this process
    argv,  # arguments following the data-vector test module name
):
    """Inspect, calibrate, draw or compare the free-quadratic-bias projection study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bias-study",
        choices=(
            "preflight",
            "steps",
            "fisher",
            "points",
            "contours",
            "compare",
            "radial",
            "windows",
            "redraw-windows",
            "redraw-comparison",
        ),
        required=True,
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=513,
        help="Logarithmic cutoff nodes for windows (default 513, minimum 129).",
    )
    parser.add_argument("--mpi", action="store_true")
    args = parser.parse_args(argv)
    comm = None
    if args.mpi:
        from mpi4py import MPI
        comm = MPI.COMM_WORLD
    output = args.output
    if args.bias_study in ("redraw-windows", "redraw-comparison"):
        if comm is not None:
            raise ValueError("Redraw the saved figures in one process.")
        if "redraw-windows" == args.bias_study:
            plot_windows(output)
        else:
            plot_comparison(output)
        return
    if comm is not None and args.bias_study in (
        "steps",
        "radial",
        "windows",
    ):
        raise ValueError("Use one process for step, radial and window comparisons.")
    if "windows" == args.bias_study and 129 > args.samples:
        raise ValueError("The cutoff scan requires at least 129 logarithmic samples.")
    rank = 0 if comm is None else comm.rank
    if 0 == rank:
        output.mkdir(parents=True, exist_ok=True)
    if comm is not None:
        comm.Barrier()
    for mode in (
        "fisher",
        "fkem",
        "svd5",
        "svd16",
    ):
        (
            info,
            center,
            _,
        ) = configuration(u, mode)
        digest = describe(info, center)
        path = output / (mode + "_config.yaml")
        if not rank:
            if path.exists() and path.read_text() != digest:
                raise ValueError(f"The supplied model definition has changed: {path}")
            path.write_text(digest)
    if "preflight" == args.bias_study:
        if not rank:
            print("Validated four configurations and 32 named coordinates.")
            print({n: center[n] for n in B2})
        return
    if args.bias_study in ("points", "contours"):
        if 0 == rank:
            if "points" == args.bias_study:
                point_stage(u, output)
            else:
                contour_stage(output)
        return
    configure_nmodels_threads(u=u)
    if "steps" == args.bias_study:
        step_stage(
            u=u,
            ci=ci,
            output=output,
        )
    elif "radial" == args.bias_study:
        radial_stage(
            u=u,
            ci=ci,
            output=output,
        )
    elif "windows" == args.bias_study:
        windows_stage(
            u=u,
            ci=ci,
            output=output,
            samples=args.samples,
        )
    elif "fisher" == args.bias_study:
        fisher_stage(
            u=u,
            ci=ci,
            output=output,
            comm=comm,
        )
    else:
        compare_stage(
            u=u,
            ci=ci,
            output=output,
            comm=comm,
        )
