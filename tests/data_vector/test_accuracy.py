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

AX99 compares ordinary predictions with the saved pushed calculation on its
historical bank of 50 named points. It reports distances throughout that bank.
The native stress study retains ten named extreme points from the bank and
compares level seven to a set of local and global quadrature settings.
These broad-prior results give postprocessing guidance.

The ordinary accuracy check uses 25 complete Fisher-focused draws per probe.
Test the cost of a refinement separately with eight OpenMP threads and
single-threaded BLAS, from the Cocoa directory:

    COCOA_TEST_OMP_THREADS=8 COCOA_NATIVE_COST_SEARCH=1 python -m pytest -s \\
        projects/lsst_y1/tests/data_vector/test_accuracy.py -k native_cost_search

The cost search uses 25 focused and 25 broad joint cosmology and nuisance
rows. If level zero and unit local factors cover both groups, it stops.
Otherwise it measures the relevant shear, galaxy–shear and clustering
factors separately, then tries combined local factors and a global
refinement as needed. Each stage ranks passing choices by their measured
mean native time on ten changing points. The focused rows set the ordinary
accuracy requirement. Results for the broader prior are saved separately
under chains/native_integration.

A high-accuracy evaluation takes minutes, not seconds: the whole file
is far slower than the rest of the suite. To run only this file (from
the Cocoa/ folder, cocoa environment active, start_cocoa.sh sourced):

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_accuracy.py

and to run the rest of the suite without it:

    python -m pytest ./projects/lsst_y1/tests --ignore \\
        ./projects/lsst_y1/tests/data_vector/test_accuracy.py
"""

import os
import sys

if "--native-mpi" in sys.argv:
    os.environ["COBAYA_NOMPI"] = "1"
    os.environ["COCOA_NATIVE_MPI"] = "1"
if sys.argv[1:2] == ["diagnose"]:
    os.environ["COBAYA_NOMPI"] = "1"
if "__main__" == __name__:
    launched_ranks = 1
    for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_SIZE", "MV2_COMM_WORLD_SIZE"):
        launched_ranks = max(launched_ranks, int(os.environ.get(key, "1")))
    if 1 < launched_ranks:
        native_mpi = sys.argv[1:2] == ["--native-mpi"]
        diagnostic_mpi = sys.argv[1:2] == ["diagnose"] and "--mpi" in sys.argv
        if not native_mpi and not diagnostic_mpi:
            raise SystemExit("MPI launch requires --native-mpi or diagnose --mpi.")

# OpenMP reads OMP_NUM_THREADS when the compiled libraries load, so
# this must run before any cobaya/cosmolike import in the process.
os.environ["OMP_NUM_THREADS"] = os.environ.get("COCOA_TEST_OMP_THREADS", "4")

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
import pytest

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
                    print(f"  PASS integration_accuracy={level}: accepted", flush=True)
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn(
                        "must be in [-126, 126]",
                        result.stdout + result.stderr,
                    )
                    print(f"  PASS integration_accuracy={level}: rejected; "
                          "message confirms the allowed interval [-126, 126]",
                          flush=True)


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
        n_candidates=None,
        tolerance=u.CHI2_TOLERANCE,
    )


TestNativeIntegrationAccuracy = projection_suites.native_integration_suite(
    u=u,
    survey="LSST Y1",
    families=NATIVE_FAMILIES,
    select_points=_native_points,
    candidates=projection_suites.NATIVE_EXTENDED_CANDIDATES,
    reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
    finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
)


def _native_reference(
    example,  # example key selecting the probe's Fisher reference
):
    """Return the directory and checksum of the probe's 25 saved joint draws.

    The checksum keeps every quadrature candidate at the same cosmologies
    and nuisance parameters. The returned directory holds the full draws
    and the bounded Fisher calibration that supplied them.
    """
    directory = os.path.join(u.TESTS_DIR, "fisher_reference")
    if "example2" == example:
        return (
            os.path.join(directory, "3x2pt"),
            "4691d4bfa595256b261f7dc5da576a0561799aac2a245819d4fb39954dd373c8",
        )
    assert "example1" == example
    return (
        directory,
        "e553d2784f61460fc1e675794ab086726d296b711a910126b12e9adeb6211b32",
    )


@pytest.mark.parametrize(
    "family",
    [
        "shear_nla",
        "shear_tatt",
        "3x2pt_nla",
        "3x2pt_tatt",
    ],
)
def test_focused_native_accuracy(
    family,  # survey probe and intrinsic-alignment prescription
):
    """Require ordinary quadrature to agree with level seven on the 25 full draws.

    Each probe uses its own CPL Fisher calibration. NLA and TATT compare the
    same cosmologies and nuisances, with the extra TATT coefficients fixed at
    the project's test values.
    """
    directory, table_hash = _native_reference(NATIVE_FAMILIES[family]["example"])
    projection_suites.check_focused_native_accuracy(
        u=u,
        family=family,
        config=NATIVE_FAMILIES[family],
        directory=directory,
        table_hash=table_hash,
        reference_setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
        finer_setting=projection_suites.NATIVE_EXTENDED_FINER,
    )


def _draw_borrowed_2x2_broad(frozen):
    """Save 25 unique full-coordinate prior draws and their proposal history."""
    from pathlib import Path
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    parameterization = Parameterization(info_params=frozen["params"])
    prior = Prior(parameterization=parameterization, info_prior=frozen["prior"])
    names = tuple(prior.params)
    baryon_cut = eval(frozen["prior"]["emulator_omegabh2_cap"], {"np": np})
    amplitude_cut = eval(frozen["prior"]["amplitude_cut"], {"np": np})
    values = []
    accepted_indices = []
    baryon_rejections = []
    amplitude_rejections = []
    other_rejections = []
    for row_id in range(25):
        rng = np.random.default_rng(5137 + row_id)
        rejected_baryon = rejected_amplitude = rejected_other = 0
        for proposal_id in range(100000):
            row = prior.sample(ignore_external=True, random_state=rng)[0]
            point = dict(zip(names, row, strict=True))
            bias = [point[f"LSST_B1_{index}"] for index in range(1, 6)]
            baryon_ok = np.isfinite(baryon_cut(point["omegab"], point["H0"]))
            amplitude_ok = np.isfinite(amplitude_cut(point["As_1e9"], *bias))
            rejected_baryon += not baryon_ok
            rejected_amplitude += not amplitude_ok
            log_priors = prior.logps(x=row)
            accepted = np.isfinite(log_priors).all()
            if accepted:
                assert np.all(np.asarray(log_priors[1:]) == 0.0), (
                    "2x2pt broad draw needs hard external prior cuts")
            if accepted and any(np.array_equal(row, old) for old in values):
                accepted = False
            if accepted:
                values.append(row)
                accepted_indices.append(proposal_id)
                baryon_rejections.append(rejected_baryon)
                amplitude_rejections.append(rejected_amplitude)
                other_rejections.append(rejected_other)
                break
            if baryon_ok and amplitude_ok:
                rejected_other += 1
        else:
            raise ValueError(f"2x2pt broad seed {5137 + row_id} found no valid unique draw")
    values = np.asarray(values)
    assert values.shape == (25, len(names))
    for column in range(len(names)):
        assert np.ptp(values[:, column]) > 0, names[column]
    archive = Path(__file__).resolve().parent / "borrowed_2x2_broad_seed5137.npz"
    record = {
        "names": np.asarray(names),
        "values": values,
        "seeds": np.arange(5137, 5162),
        "proposal_indices": np.asarray(accepted_indices),
        "rejected_baryon": np.asarray(baryon_rejections),
        "rejected_amplitude": np.asarray(amplitude_rejections),
        "rejected_other": np.asarray(other_rejections),
        "frozen_sha256": np.asarray(u.sha256_of(Path(u.FROZEN_DIR) / "frozen_config_example2_2x2pt.py")),
        "source_sha256": np.asarray(u.sha256_of(Path(u.TESTS_DIR).parent / "EXAMPLE_EVALUATE2.yaml")),
        "class_sha256": np.asarray(u.sha256_of(Path(u.TESTS_DIR).parent / "likelihood" / "combo_2x2pt.yaml")),
    }
    if archive.exists():
        with np.load(archive, allow_pickle=False) as saved:
            assert set(saved.files) == set(record)
            for key, expected in record.items():
                np.testing.assert_array_equal(saved[key], expected)
    else:
        np.savez_compressed(archive, **record)
    return names, values, np.arange(5137, 5162), u.sha256_of(archive)


def _borrowed_2x2_points():
    """Check and return the 3x2pt ΛCDM rows used by the frozen 2x2pt model."""
    import json
    from pathlib import Path
    from cobaya.yaml import yaml_load_file

    case = u.EXAMPLES["example2_2x2pt"]
    project = Path(u.TESTS_DIR).parent
    source = yaml_load_file(str(project / case["provenance"]))
    defaults = yaml_load_file(str(project / "likelihood" / "combo_2x2pt.yaml"))
    source_block = source["likelihood"][case["source_likelihood"]] or {}
    live = defaults | source_block
    frozen = u.load_frozen_info(example="example2_2x2pt", tatt=False)
    frozen_block = frozen["likelihood"][case["likelihood"]]
    assert frozen["params"]["w"]["value"] == -1.0
    assert frozen["params"]["w0pwa"]["value"] == -1.0
    for key, value in live.items():
        if key in ("path", "params"):
            continue
        assert frozen_block[key] == value, f"2x2pt frozen {key} differs from the source"
    assert live["lmax"] == 65000
    for name, parameter in source["params"].items():
        for field in ("prior", "value"):
            if field in parameter:
                assert parameter[field] == frozen["params"][name][field], (
                    f"2x2pt frozen {name}.{field} differs from the source")
    assert source["prior"] == frozen["prior"]
    assert source["theory"]["camb"]["extra_args"] == frozen["theory"]["camb"]["extra_args"]
    for key in ("halofit_version", "nnu", "standard_neutrino_neff"):
        assert source["theory"]["camb"]["extra_args"][key] == (
            "mead2020" if key == "halofit_version" else 3.046)
    assert (source["theory"]["camb"]["extra_args"]["AccuracyBoost"],
            source["theory"]["camb"]["extra_args"]["k_per_logint"],
            source["theory"]["camb"]["extra_args"]["kmax"]) == (1.05, 10, 10)
    frozen_descriptor = Path(frozen_block["path"]) / frozen_block["data_file"]
    source_descriptor = project.parent.parent / live["path"] / live["data_file"]
    assert u.sha256_of(frozen_descriptor) == u.sha256_of(source_descriptor)
    for key in ("mask_file", "cov_file"):
        filenames = []
        for descriptor in (frozen_descriptor, source_descriptor):
            for line in descriptor.read_text().splitlines():
                if line.strip().startswith(key + " ="):
                    filenames.append(line.split("=", 1)[1].strip())
        assert len(filenames) == 2 and filenames[0] == filenames[1], key
        assert u.sha256_of(frozen_descriptor.parent / filenames[0]) == u.sha256_of(
            source_descriptor.parent / filenames[1]), key
    tatt_model = u.load_frozen_info(example="example2_2x2pt", tatt=True)
    tatt_block = tatt_model["likelihood"][case["likelihood"]]
    assert tatt_block["IA_model"] == 1 and tatt_block["data_file"] == u.TATT_DATASET
    assert tatt_model["theory"]["camb"]["extra_args"] == frozen["theory"]["camb"]["extra_args"]
    for key, value in frozen_block.items():
        if key not in ("IA_model", "data_file"):
            assert tatt_block[key] == value, f"2x2pt TATT {key} differs from NLA"
    for name, value in u.TATT_POINT.items():
        assert tatt_model["params"][name]["value"] == value, name
    tatt_descriptor = Path(tatt_block["path"]) / tatt_block["data_file"]
    manifest = json.loads(Path(u.MANIFEST_FILE).read_text())["files"]
    for filename in (tatt_descriptor.name, "tatt_lsst_y1.modelvector"):
        path = tatt_descriptor.parent / filename
        assert u.sha256_of(path) == manifest[f"frozen/data/{filename}"], filename
    for key in ("mask_file", "cov_file"):
        names = []
        for descriptor in (frozen_descriptor, tatt_descriptor):
            for line in descriptor.read_text().splitlines():
                if line.strip().startswith(key + " ="):
                    names.append(line.split("=", 1)[1].strip())
        assert len(names) == 2 and names[0] == names[1], key
        path = tatt_descriptor.parent / names[1]
        assert u.sha256_of(path) == manifest[f"frozen/data/{names[1]}"], key

    archive_info = (
        ("nmodels_focused_example2.npz", u.NMODELS_FOCUSED_POINT_TABLES["example2"][1]),
    )
    sampled = {name for name, spec in frozen["params"].items() if "prior" in spec}
    joint_prior = frozen["prior"]
    baryon_cut = eval(joint_prior["emulator_omegabh2_cap"], {"np": np})
    amplitude_cut = eval(joint_prior["amplitude_cut"], {"np": np})
    points = []
    groups = []
    row_ids = []
    for group, (filename, digest) in enumerate(archive_info):
        path = Path(u.TESTS_DIR) / filename
        assert u.sha256_of(path) == digest, filename
        with np.load(path, allow_pickle=False) as bank:
            names = bank["names"].tolist()
            values = bank["values"]
            assert bank["fixed_names"].tolist() == ["w", "w0pwa"]
            np.testing.assert_array_equal(bank["fixed_values"], [-1.0, -1.0])
            selected = np.arange(25)
            ids = bank["proposal_indices"][selected]
            assert len(selected) == 25 and len(names) == 27 and set(names) == sampled
            assert np.isfinite(values[selected]).all()
            for row_id, row in zip(ids, values[selected], strict=True):
                point = dict(zip(names, row, strict=True))
                for name in sampled:
                    prior = frozen["params"][name]["prior"]
                    if "min" in prior:
                        assert prior["min"] <= point[name], (filename, row_id, name)
                    if "max" in prior:
                        assert point[name] <= prior["max"], (filename, row_id, name)
                biases = [point[f"LSST_B1_{index}"] for index in range(1, 6)]
                assert np.isfinite(baryon_cut(point["omegab"], point["H0"])), (filename, row_id)
                assert np.isfinite(amplitude_cut(point["As_1e9"], *biases)), (filename, row_id)
                points.append((int(row_id), point))
                groups.append(group)
                row_ids.append(int(row_id))
    broad_names, broad_values, broad_seeds, broad_hash = _draw_borrowed_2x2_broad(frozen)
    assert len(broad_names) == 27 and set(broad_names) == sampled
    for seed, row in zip(broad_seeds, broad_values, strict=True):
        point = dict(zip(broad_names, row, strict=True))
        biases = [point[f"LSST_B1_{index}"] for index in range(1, 6)]
        assert np.isfinite(baryon_cut(point["omegab"], point["H0"])), seed
        assert np.isfinite(amplitude_cut(point["As_1e9"], *biases)), seed
        points.append((int(seed), point))
        groups.append(1)
        row_ids.append(int(seed))
    ordinary = tuple(live[key] for key in projection_suites.NATIVE_KEYS)
    assert ordinary == (0, 1.0, 1.0, 1.0)
    return points, groups, row_ids, ordinary, source["theory"]["camb"]["extra_args"], broad_hash


def preflight_borrowed_2x2_accuracy():
    """Check two rows and precision readback before the full borrowed-bank run."""
    import json
    from pathlib import Path

    u.require_cocoa_environment()
    points, _, _, ordinary, camb, broad_hash = _borrowed_2x2_points()
    selected = [points[0], points[25]]
    records = {}
    for tatt in (False, True):
        family = "2x2pt_tatt" if tatt else "2x2pt_nla"
        config = {"example": "example2_2x2pt", "tatt": tatt}
        frozen = u.load_frozen_info(example="example2_2x2pt", tatt=tatt)
        like_name = u.EXAMPLES["example2_2x2pt"]["likelihood"]
        with u.make_model(frozen) as model:
            like = model.likelihood[like_name]
            effective = model.info()
            effective_camb = effective["theory"]["camb"]["extra_args"]
            assert effective_camb == camb, family
            keys = (*projection_suites.NATIVE_KEYS,
                    *projection_suites.NATIVE_NONLIMBER_KEYS,
                    "lmax", "kmax_boltzmann", "nonlimber_zmax", "pk_z_refinement")
            native = {key: getattr(like, key) for key in keys}
            for key, value in native.items():
                assert value == frozen["likelihood"][like_name][key], (family, key)
            assert tuple(native[key] for key in projection_suites.NATIVE_KEYS) == ordinary
            assert like.IA_model == int(tatt) and like.lmax == 65000
            ci = projection_suites._interface(u)
            frozen_precision = np.asarray(ci.get_inv_cov_masked(), dtype="float64").copy()
            for row_id, point in selected:
                result = model.logposterior(point, cached=False)
                assert np.isfinite(result.logpost), (family, row_id)
            frozen_broad_vector = np.asarray(ci.compute_data_vector_masked(), dtype="float64").copy()
        common = {
            "u": u,
            "config": config,
            "expected_camb": camb,
            "family": family,
            "points": selected,
            "stored_grids": {},
            "expected_threads": int(u.REQUIRED_OMP_THREADS),
        }
        trials = {}
        for label, setting in (
            ("ordinary", ordinary),
            ("reference", projection_suites.NATIVE_EXTENDED_REFERENCE),
            ("finer", projection_suites.NATIVE_EXTENDED_FINER),
            ("post", (0, 8.0, 2.0, 2.0)),
        ):
            readback = {}
            vectors, _, precision = projection_suites._native_trial(
                setting=setting,
                expected_precision=frozen_precision,
                settings_readback=readback,
                **common,
            )
            assert np.isfinite(vectors).all()
            assert readback["camb_extra_args"] == camb
            assert tuple(readback["native_settings"][key]
                         for key in projection_suites.NATIVE_KEYS) == setting
            assert readback["lmax"] == 65000 and readback["IA_model"] == int(tatt)
            if label == "ordinary":
                assert np.array_equal(vectors[1], frozen_broad_vector), family
            trials[label] = readback
        records[family] = {
            "focused_row": selected[0][0],
            "broad_seed": selected[1][0],
            "camb_extra_args": effective_camb,
            "native_settings": native,
            "IA_model": int(like.IA_model),
            "precision_shape": list(frozen_precision.shape),
            "trials": trials,
        }
    output = Path(__file__).resolve().parent / "figures" / "borrowed_2x2pt_preflight.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps({"broad_sha256": broad_hash,
                                  "focused_sha256": u.NMODELS_FOCUSED_POINT_TABLES["example2"][1],
                                  "numerical_settings": records}, indent=2) + "\n")
    print(f"borrowed 2x2pt preflight: NLA and TATT passed; {output}", flush=True)


@pytest.mark.parametrize("tatt", [False, True], ids=["nla", "tatt"])
def test_borrowed_2x2_accuracy(tatt):
    """Score 25 focused and 25 broad 2x2pt rows at borrowed 3x2pt controls."""
    import hashlib
    import json
    from pathlib import Path

    points, groups, row_ids, ordinary, camb, broad_hash = _borrowed_2x2_points()
    family = "2x2pt_tatt" if tatt else "2x2pt_nla"
    preflight_path = Path(__file__).resolve().parent / "figures" / "borrowed_2x2pt_preflight.json"
    assert preflight_path.is_file(), "Run --borrowed-2x2-preflight before full scoring"
    preflight = json.loads(preflight_path.read_text())
    assert preflight["broad_sha256"] == broad_hash
    assert preflight["focused_sha256"] == u.NMODELS_FOCUSED_POINT_TABLES["example2"][1]
    trials = preflight["numerical_settings"][family]["trials"]
    expected_trials = {
        "ordinary": ordinary,
        "reference": projection_suites.NATIVE_EXTENDED_REFERENCE,
        "finer": projection_suites.NATIVE_EXTENDED_FINER,
        "post": (0, 8.0, 2.0, 2.0),
    }
    for label, setting in expected_trials.items():
        assert trials[label]["camb_extra_args"] == camb
        assert tuple(trials[label]["native_settings"][key]
                     for key in projection_suites.NATIVE_KEYS) == setting
        assert trials[label]["lmax"] == 65000 and trials[label]["IA_model"] == int(tatt)
    common = {
        "u": u,
        "config": {"example": "example2_2x2pt", "tatt": tatt},
        "expected_camb": camb,
        "family": family,
        "points": points,
        "stored_grids": {},
        "expected_threads": int(u.REQUIRED_OMP_THREADS),
    }
    reference, _, precision = projection_suites._native_trial(
        setting=projection_suites.NATIVE_EXTENDED_REFERENCE,
        expected_precision=None,
        **common,
    )
    assert hashlib.sha256(precision.tobytes()).hexdigest() == (
        trials["reference"]["precision_sha256"])
    ordinary_vectors, _, _ = projection_suites._native_trial(
        setting=ordinary,
        expected_precision=precision,
        **common,
    )
    finer, _, _ = projection_suites._native_trial(
        setting=projection_suites.NATIVE_EXTENDED_FINER,
        expected_precision=precision,
        **common,
    )
    post, _, _ = projection_suites._native_trial(
        setting=(0, 8.0, 2.0, 2.0),
        expected_precision=precision,
        **common,
    )
    distances = []
    for left, right in ((ordinary_vectors, reference),
                        (ordinary_vectors, finer), (reference, finer), (post, finer)):
        difference = left - right
        distances.append(np.sum((difference @ precision) * difference, axis=1))
    assert all(np.isfinite(column).all() and np.all(column >= 0) for column in distances)
    output = Path(__file__).resolve().parent / "figures"
    output.mkdir(parents=True, exist_ok=True)
    np.savetxt(
        output / f"borrowed_{family}.txt",
        np.column_stack((groups, row_ids, *distances)),
        fmt=("%d", "%d", "%.17g", "%.17g", "%.17g", "%.17g"),
        header=(f"borrowed 3x2pt ΛCDM focused SHA-256 "
                f"{u.NMODELS_FOCUSED_POINT_TABLES['example2'][1]}; "
                f"2x2pt broad SHA-256 {broad_hash}; ordinary (0,1,1,1); "
                "reference (7,2,2,2); finer (7,4,4,4); postprocessing (0,8,2,2)\n"
                "group(0=focused,1=broad) source_row ordinary_to_reference "
                "ordinary_to_finer reference_to_finer post_to_finer"),
    )
    for label, column in (("reference→finer", distances[2]),
                          ("ordinary→reference", distances[0]),
                          ("ordinary→finer", distances[1])):
        assert np.max(column[:25]) < u.CHI2_TOLERANCE, (
            f"{family} {label}: focused maximum {np.max(column[:25]):.6g}")
        failures = int(np.count_nonzero(column[25:] >= u.CHI2_TOLERANCE))
        print(f"{family} {label}: focused max {np.max(column[:25]):.6g}; "
              f"broad max {np.max(column[25:]):.6g}, {failures}/25 broad failures", flush=True)
    post_failures = int(np.count_nonzero(distances[3][25:] >= u.CHI2_TOLERANCE))
    print(f"{family} post→finer: broad max {np.max(distances[3][25:]):.6g}, "
          f"{post_failures}/25 broad failures", flush=True)


def plot_borrowed_2x2_accuracy(family, output=None):
    """Redraw the saved borrowed-bank scores with the 3x2pt ΛCDM contours."""
    from pathlib import Path
    import matplotlib
    from shared_test_units import figures

    assert family in ("2x2pt_nla", "2x2pt_tatt")
    if output is None:
        output = str(Path(__file__).resolve().parent / "figures" / f"borrowed_{family}.png")
    points, groups, row_ids, _, _, broad_hash = _borrowed_2x2_points()
    path = Path(__file__).resolve().parent / "figures" / f"borrowed_{family}.txt"
    heading = path.read_text().splitlines()[0]
    assert broad_hash in heading
    assert u.NMODELS_FOCUSED_POINT_TABLES["example2"][1] in heading
    scores = np.loadtxt(path)
    assert (50, 6) == scores.shape and np.isfinite(scores).all()
    np.testing.assert_array_equal(scores[:, 0], groups)
    np.testing.assert_array_equal(scores[:, 1], row_ids)
    assert np.all(scores[:, 2:] >= 0)
    contour_path = Path(u.TESTS_DIR) / u.EXAMPLES["example2"]["nmodels_focused_fisher"]
    contours = figures.saved_nmodels_fisher_panel(contour_path)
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
        figures.random_models_triangle(
            points=[point for _, point in points[25:] + points[:25]],
            deltas=np.r_[scores[25:, 2], scores[:25, 2]],
            fiducial=u.load_frozen_point("example2_2x2pt"),
            path=output,
            limit=u.CHI2_TOLERANCE,
            colorbarlabel=r"$\Delta\chi^2$",
            color_ceiling=1.0,
            color_floor=1.e-4,
            label=f"LSST Y1 2×2pt {family.rsplit('_', 1)[1].upper()}; borrowed 3×2pt ΛCDM Fisher contours",
            fisher_panel=contours,
            focused=np.r_[np.zeros(25, dtype=bool), np.ones(25, dtype=bool)],
        )


@pytest.mark.skipif(
    "1" != os.environ.get("COCOA_NATIVE_COST_SEARCH"),
    reason="set COCOA_NATIVE_COST_SEARCH=1 to time quadrature refinements",
)
@pytest.mark.parametrize("probe", ["shear", "3x2pt"])
def test_native_cost_search(
    probe,  # survey data vector, evaluated under NLA and TATT
):
    """Measure only settings required to find ordinary and broad-prior accuracy."""
    families = {}
    for ia in ("nla", "tatt"):
        family = f"{probe}_{ia}"
        families[family] = NATIVE_FAMILIES[family]
    directory, table_hash = _native_reference(families[f"{probe}_nla"]["example"])
    active = ("integration_accuracy_ss",)
    if "3x2pt" == probe:
        active = projection_suites.NATIVE_KEYS[1:]
    projection_suites.search_native_integration_cost(
        u=u,
        families=families,
        active_keys=active,
        directory=directory,
        table_hash=table_hash,
    )


def test_native_cost_ranking():
    """A faster local refinement can beat the first passing setting."""
    unit = (0, 1, 1, 1)
    shear = (0, 2, 1, 1)
    clustering = (0, 1, 1, 2)
    # Each record gives max focused, max broad, and summed mean times in seconds.
    measured = {unit: (0.05, 0.3, 1.5)}
    assert unit == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=False,
    )
    assert None is projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=True,
    )
    measured[shear] = (0.05, 0.1, 1.2)
    measured[clustering] = (0.05, 0.2, 0.8)
    assert clustering == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=False,
    )
    assert shear == projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.2,
        include_broad=True,
    )
    assert None is projection_suites._cheapest_native_setting(
        measured=measured,
        tolerance=0.04,
        include_broad=False,
    )
    for seconds in (0.0, float("nan")):
        with pytest.raises(ValueError, match="invalid measured likelihood time"):
            projection_suites._cheapest_native_setting(
                measured={unit: (0.05, 0.05, seconds)},
                tolerance=0.2,
                include_broad=False,
            )


# __name__ is "__main__" only when this file runs directly as a
# script; pytest imports the module instead, so this block stays
# idle under pytest
if "__main__" == __name__:
    if sys.argv[1:2] == ["--native-mpi"]:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--native-mpi", action="store_true", required=True)
        parser.add_argument("--native-output", required=True, metavar="FRESH_DIRECTORY")
        args = parser.parse_args()
        test = TestNativeIntegrationAccuracy("test_native_integration_accuracy")
        test.native_output = args.native_output
        suite = unittest.TestSuite()
        suite.addTest(test)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        raise SystemExit(0 if result.wasSuccessful() and not result.skipped else 1)
    elif sys.argv[1:2] == ["diagnose"]:
        from shared_test_units.accuracy_diagnostic import main

        main(u=u, argv=sys.argv[2:], extended=True)
    elif sys.argv[1:2] == ["--redraw-native"]:
        import argparse
        from shared_test_units.figures import plot_native_integration

        parser = argparse.ArgumentParser(description="Redraw the native integration comparison.")
        parser.add_argument("--redraw-native", required=True, metavar="TABLE_DIRECTORY")
        args = parser.parse_args()
        plot_native_integration(
            directory=args.redraw_native,
            families=NATIVE_FAMILIES,
            n_candidates=None,
            tolerance=0.2,
        )
    elif sys.argv[1:2] == ["--plot-borrowed-2x2"]:
        import argparse

        parser = argparse.ArgumentParser()
        parser.add_argument("--plot-borrowed-2x2", choices=("2x2pt_nla", "2x2pt_tatt"), required=True)
        parser.add_argument("--output")
        args = parser.parse_args()
        plot_borrowed_2x2_accuracy(family=args.plot_borrowed_2x2, output=args.output)
    elif sys.argv[1:2] == ["--borrowed-2x2-preflight"]:
        preflight_borrowed_2x2_accuracy()
    else:
        unittest.main(verbosity=2)
