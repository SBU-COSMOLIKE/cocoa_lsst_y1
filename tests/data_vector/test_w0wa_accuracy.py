"""Select the numerical settings of the lsst_y1 w0wa MCMC examples by golden rule 1.

What the script decides. The w0wa examples (mcmc/EXAMPLE_MCMC3.yaml for
cosmic shear, mcmc/EXAMPLE_MCMC4.yaml for 3x2pt) compute the theory with
CAMB and CosmoLike. Both codes have accuracy controls: stricter values give
a more accurate data vector and cost more time. The script chooses the
values the MCMC examples ship, and the values a postprocessing run (the
chains evaluated again, for example with Cobaya's post) should use.

Terms.
  - Focused points: 25 parameter points drawn inside the joint 95% region
    of the Fisher forecast of the example, where the chains spend their
    time (focused_25_joint.txt in the Fisher reference folder).
  - Broad points: 25 parameter points drawn from the MCMC prior, far from
    the fiducial cosmology included (prior_25.txt in the same folder).
  - Candidate ladder: a fixed order of numerical settings, each stricter
    than the one before it (candidates()). The first candidate is the
    setting of the LCDM examples. The last candidate ("high") and one
    stricter setting after it ("finer") are the references.
  - Prediction distance: at one point, with d the data vector of a
    candidate and d_ref the data vector of the reference,

        delta chi2 = (d - d_ref)^T C^-1 (d - d_ref),

    where C^-1 is the inverse of the full covariance of the data points
    the scale cuts retain, so the correlations between data points count.
    It is the chi2 that a model computed with the candidate scores against
    data computed with the reference.
  - Base: the first candidate of the ladder whose delta chi2 is below
    LIMIT at every focused point.

The selection rule (golden rule 1).
  1. The MCMC setting is the base, unless a later candidate passes at
     every focused point too and has both properties below:
       - small cost: its added time over the base is under 10% of the
         base time or under 0.01 s per evaluation, for CosmoLike and for
         CAMB each, from the committed times in timing.json;
       - large gain: the base median delta chi2 minus its own median, over
         the focused or over the broad points (the larger of the two), is
         at least GAIN_LIMIT.
     When several candidates qualify, the last in ladder order is chosen.
  2. The postprocessing setting is the first candidate, from the selected
     one toward stricter ones, whose delta chi2 is below LIMIT at every
     broad point. When no candidate passes, it is the candidate with the
     smallest median broad delta chi2, and a warning lists the broad
     points still at or above LIMIT.
Step 1 reads committed times, never a new measurement, so a rerun selects
the same settings.

Stages, each from Cocoa/ after `source start_cocoa.sh`, with the same
OMP_NUM_THREADS=T in every stage (T enters the timing provenance):

  1. --preflight: determinism checks of every candidate (MPI allowed).
  2. --retime: committed CosmoLike and CAMB times, in one process.
     Commit timing.json and preflight/runtime_preflight.json.
  3. --run: focused and broad prediction distances and the selection
     (MPI allowed). Commit results.json and reference_stability.txt.

MPI launch (N ranks with T threads each; mpi4py aborts every rank when one
fails). macOS:
  OMP_NUM_THREADS=T mpirun -n N --bind-to none python -m mpi4py \
      projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe P --run --mpi
Linux (each rank and its worker processes keep their own T cores):
  OMP_NUM_THREADS=T "${CONDA_PREFIX}"/bin/mpirun -n N --oversubscribe \
      --mca pml ob1 --mca btl vader,tcp,self \
      --bind-to core:overload-allowed --map-by numa:pe=T python -m mpi4py \
      projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe P --run --mpi

Other modes: --dry-run prints the configuration and the ladder and
evaluates nothing; --points rebuilds the point banks from a certified Fisher
reference (--fisher-input); --plot draws the LCDM and w0wa 3x2pt records;
--validate-production checks that the example yaml still holds the
committed selection. Output files go to w0wa_accuracy/<probe>/.
"""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
import sys

# Only this driver uses MPI (--mpi). Cobaya in the driver and in every worker
# process it starts must not initialize MPI again; the workers inherit this.
os.environ['COBAYA_NOMPI'] = '1'

# Under `python -m mpi4py` __file__ is the path as typed; resolve it once.
SCRIPT = Path(__file__).resolve()
# PROJECT = projects/lsst_y1 (three folders above this file); TESTS = its
# tests/ folder; COCOA = the Cocoa/ folder, where every worker process runs
# and against which provenance paths are written.
PROJECT = SCRIPT.parents[2]
TESTS = PROJECT / 'tests'
COCOA = PROJECT.parents[1]
# Certified Fisher reference of each probe (subfolder shear/ or 3x2pt/):
# Fisher matrix, bounded covariance, the focused and broad point banks, and
# reference.json with the hashes that bank() checks.
REFERENCE = TESTS / 'fisher_reference' / 'mcmc_w0wa'
# Default --output folder, next to this script; one subfolder per probe.
OUTPUT = SCRIPT.with_name('w0wa_accuracy')
# Probe name -> number n of its w0wa example, mcmc/EXAMPLE_MCMC<n>.yaml.
PROBES = {'shear': 3, '3x2pt': 4}
# MCMC accuracy limit: a setting passes at a point when its delta chi2
# against the reference is below 0.2, small against the chi2 differences
# that move a posterior.
LIMIT = 0.2
# The "high" and "finer" references must agree to delta chi2 < 0.02 (one
# tenth of LIMIT) at every focused point, so the error of the reference
# itself is negligible in every candidate's score.
STABILITY_LIMIT = 0.02
# Golden rule 1: a stricter candidate must lower the median prediction
# distance (base median minus candidate median) by at least this much,
# over the focused or over the broad rows.
GAIN_LIMIT = 0.1
# Build products and caches change with every compile; the timing record
# hashes only the sources that set the numbers.
BUILD_SUFFIXES = ('.so', '.o', '.a', '.dylib', '.pyc', '.mod')

# Every CosmoLike numerical control of the likelihood; --validate-production
# requires each to equal the committed selection.
NATIVE_NUMERICAL = (
    'accuracyboost', 'internal_accuracyboost', 'integration_accuracy',
    'integration_accuracy_ss', 'integration_accuracy_gs', 'integration_accuracy_gg',
    'nonlimber_accuracyboost', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
    'lmax_nonlimber', 'lmax', 'kmax_boltzmann', 'pk_z_refinement', 'nonlimber_zmax',
)
# CosmoLike controls of the LCDM examples (EXAMPLE_MCMC1/2), the first
# candidate of the ladder. lmax is set per probe (50000 shear, 65000
# 3x2pt). verify_lcdm_start() fails when the LCDM yamls no longer hold them.
LCDM_START = {
    'accuracyboost': 1.0,
    'internal_accuracyboost': 1.0,
    'integration_accuracy': 0,
    'integration_accuracy_ss': 1.0,
    'integration_accuracy_gs': 1.0,
    'integration_accuracy_gg': 1.0,
    'nonlimber_accuracyboost': 1.0,
    'nonlimber_tolerance_gg': 0.0001,
    'nonlimber_tolerance_gs': 0.0001,
    'lmax_nonlimber': 225,
    'kmax_boltzmann': 5.0,
    'pk_z_refinement': 1,
    'nonlimber_zmax': 4.5,
}
# CAMB controls of the same LCDM examples (theory.camb.extra_args), the CAMB
# part of the first candidate; also checked by verify_lcdm_start().
LCDM_CAMB = {'AccuracyBoost': 1.05, 'k_per_logint': 10, 'kmax': 10}


def digest(path):
    """Return the SHA-256 digest of the bytes of one file.

    Provenance and certification checks compare these digests, so one
    changed byte in a source or reference file is detected.

    Arguments:
      path = file to read (str or Path).

    Returns:
      the digest as a 64-character hexadecimal string.
    """
    return sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    """Return the SHA-256 digest of a value written as JSON with sorted keys.

    sort_keys=True writes dictionary keys in sorted order, so two dicts with
    the same entries give the same text and the same digest, whatever their
    insertion order. default=str writes values that JSON cannot store (for
    example a Path) as their string form. The records use the digest to
    identify a setting, a list of rows or a mask.

    Arguments:
      value = dict, list or scalar to identify.

    Returns:
      the digest as a 64-character hexadecimal string.
    """
    return sha256(json.dumps(value, sort_keys=True, default=str).encode()).hexdigest()


def dependencies():
    """Import the test helpers, numpy and the Cobaya pieces of this script.

    The project's interface folder (or COCOA_TEST_INTERFACE_DIR when set)
    and tests/ must be on sys.path before cocoa_test_utils and the test
    modules can be imported, so the imports run here and not at the top.

    Returns:
      (u, np, update_info, yaml_load_file, Parameterization, Prior), in
      this order:
        u = the project's cocoa_test_utils module;
        np = numpy;
        update_info = Cobaya function that fills the defaults of an input;
        yaml_load_file = Cobaya yaml reader;
        Parameterization, Prior = Cobaya classes that rebuild the MCMC prior.

    Side effects: puts the interface folder and tests/ at the front of
    sys.path (once per call).
    """
    interface = Path(os.environ.get('COCOA_TEST_INTERFACE_DIR', PROJECT / 'interface'))
    sys.path.insert(0, str(interface))
    sys.path.insert(0, str(TESTS))
    import cocoa_test_utils as u
    import numpy as np
    from cobaya.input import update_info
    from cobaya.yaml import yaml_load_file
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior
    return u, np, update_info, yaml_load_file, Parameterization, Prior


def configuration(probe):
    """Read the w0wa example of one probe and check its physics choices.

    Reads mcmc/EXAMPLE_MCMC<n>.yaml (n from PROBES), removes the sampler and
    output blocks, turns on Cobaya's timers (the workers read per-component
    times from them) and fills the defaults with update_info. The physics
    must be the one the selection is made for: one survey likelihood, CAMB
    with HMCode2020 (mead2020) and N_eff = 3.046, no emulator, NLA.

    Arguments:
      probe = 'shear' or '3x2pt'.

    Returns:
      (info, name): the full Cobaya input dict and the likelihood name.

    Raises:
      ValueError when the example has more than one likelihood, no CAMB, or
      a different nonlinear model, N_eff, emulator or IA choice; KeyError
      when a checked CAMB key is missing.
    """
    (
        u,
        np,
        update_info,
        load,
        parameterization,
        prior,
    ) = dependencies()
    source = PROJECT / 'mcmc' / f'EXAMPLE_MCMC{PROBES[probe]}.yaml'
    info = load(str(source))
    info.pop('sampler', None)
    info.pop('output', None)
    info['timing'] = True
    info = update_info(info)
    if 1 != len(info['likelihood']) or 'camb' not in info['theory']:
        raise ValueError('Require one survey likelihood and CAMB')
    name = next(iter(info['likelihood']))
    extra = info['theory']['camb']['extra_args']
    for key, expected in {'halofit_version': 'mead2020', 'nnu': 3.046,
                          'standard_neutrino_neff': 3.046}.items():
        if expected != extra[key]:
            raise ValueError(f'{source}: {key} must equal {expected}')
    like = info['likelihood'][name]
    if (0 != like['use_emulator'] or 2 != like['non_linear_emul'] or
        0 != like['IA_model']):
        raise ValueError('Require CAMB with HMCode2020 and NLA')
    return info, name


def candidates(info, like, probe):
    """Build the candidate ladder and the finer reference setting.

    Each candidate is a pair of dicts: the likelihood options and the CAMB
    extra_args. The ladder starts at the LCDM example setting and raises
    the controls cumulatively, so every candidate is at least as strict as
    the one before it:
      base            LCDM_START, LCDM_CAMB, lmax by probe;
      zero_early_exit (3x2pt only) non-Limber early exit off;
      cap400          (3x2pt only) non-Limber multipole cap 400;
      kmax10          CosmoLike kmax_boltzmann 10;
      camb2           CAMB AccuracyBoost 2, k_per_logint 50, kmax 50;
      high            CosmoLike boosts, integration level, lmax, kmax raised.
    "high" is the last candidate and the stability reference. "finer"
    raises kmax, the per-probe integration accuracy and CAMB once more; every
    candidate is scored against it.

    Arguments:
      info = Cobaya input from configuration().
      like = likelihood name from configuration().
      probe = 'shear' or '3x2pt'.

    Returns:
      (ladder, finer): ladder = list of (name, setting) pairs in the order
      above, setting = {'likelihood': dict, 'camb': dict}; finer = the
      reference setting.
    """
    base = {'likelihood': deepcopy(info['likelihood'][like]),
            'camb': deepcopy(info['theory']['camb']['extra_args'])}
    base['likelihood'].update(LCDM_START)
    base['likelihood']['lmax'] = 50000 if 'shear' == probe else 65000
    base['camb'].update(LCDM_CAMB)
    ladder = [('base', deepcopy(base))]
    if '3x2pt' == probe:
        base['likelihood']['nonlimber_tolerance_gg'] = 0.0
        base['likelihood']['nonlimber_tolerance_gs'] = 0.0
        ladder.append(('zero_early_exit', deepcopy(base)))
        base['likelihood']['lmax_nonlimber'] = 400
        ladder.append(('cap400', deepcopy(base)))
    base['likelihood']['kmax_boltzmann'] = 10.0
    ladder.append(('kmax10', deepcopy(base)))
    base['camb'].update(AccuracyBoost=2, k_per_logint=50, kmax=50)
    ladder.append(('camb2', deepcopy(base)))
    base['likelihood'].update(accuracyboost=3, internal_accuracyboost=2,
                              integration_accuracy=10, lmax=200000,
                              kmax_boltzmann=40)
    for key in ('ss', 'gs', 'gg'):
        base['likelihood']['integration_accuracy_' + key] = 1.0
    ladder.append(('high', deepcopy(base)))
    finer = deepcopy(base)
    finer['likelihood']['kmax_boltzmann'] = 60.0
    for key in ('ss', 'gs', 'gg'):
        finer['likelihood']['integration_accuracy_' + key] = 2.0
    finer['camb'].update(AccuracyBoost=3, k_per_logint=70, kmax=70)
    return ladder, finer


def verify_lcdm_start(probe):
    """Check that the LCDM example still holds the first candidate's controls.

    The ladder starts at LCDM_START and LCDM_CAMB, written in this file. When
    the LCDM example (EXAMPLE_MCMC1 shear, EXAMPLE_MCMC2 3x2pt) changes its
    settings, the ladder no longer starts where the LCDM examples run, so
    the script stops.

    Arguments:
      probe = 'shear' or '3x2pt'.

    Returns:
      {'source': yaml path, 'native': CosmoLike controls with lmax,
      'CAMB': LCDM_CAMB}, printed by --dry-run.

    Raises:
      ValueError naming the first control that differs.
    """
    (
        u,
        np,
        update_info,
        load,
        parameterization,
        prior,
    ) = dependencies()
    number = 1 if 'shear' == probe else 2
    source = PROJECT / 'mcmc' / f'EXAMPLE_MCMC{number}.yaml'
    current = load(str(source))
    current.pop('sampler', None)
    current.pop('output', None)
    current = update_info(current)
    like = next(iter(current['likelihood'].values()))
    expected = deepcopy(LCDM_START)
    expected['lmax'] = 50000 if 'shear' == probe else 65000
    for key, value in expected.items():
        if like[key] != value:
            raise ValueError(f'{source}: LCDM {key} differs from its frozen starting control')
    for key, value in LCDM_CAMB.items():
        if current['theory']['camb']['extra_args'][key] != value:
            raise ValueError(f'{source}: LCDM CAMB {key} differs from its frozen control')
    return {'source': str(source), 'native': expected, 'CAMB': LCDM_CAMB}


def bank(probe, info):
    """Load the focused and broad points and prove they are the certified ones.

    The points are read from the Fisher reference folder, never drawn here.
    Before they are used, every input they depend on is checked: the
    certification of the Fisher reference, the hashes of the MCMC prior and
    physics, of the benchmark, Fisher matrix, covariance and convergence
    record, the Fisher center, the prior of every row, and the 95% radius
    of every focused row. Both banks are then drawn again from their fixed
    seeds and must come out identical, rejection counts included, so the
    stored files cannot differ from the documented procedure.

    Arguments:
      probe = 'shear' or '3x2pt'.
      info = Cobaya input from configuration(); its params and prior blocks
             rebuild the MCMC prior.

    Returns:
      {'focused': 25 dicts {name: value}, 'broad': 25 dicts,
       'metadata': the reference.json contents}.

    Raises:
      ValueError naming the failed check; AssertionError when a redrawn
      bank differs from the stored rows.
    """
    (
        u,
        np,
        update_info,
        load,
        Parameterization,
        Prior,
    ) = dependencies()
    root = REFERENCE / probe
    metadata = json.loads((root / 'reference.json').read_text())
    from mcmc_w0wa_fisher import check_certification
    check_certification(reference=root, metadata=metadata)
    if 'converged' != metadata['quality']:
        raise ValueError(f'{root}: Fisher reference must be converged')
    source = PROJECT / 'mcmc' / f'EXAMPLE_MCMC{PROBES[probe]}.yaml'
    from mcmc_w0wa_fisher import mcmc_support_hash
    if mcmc_support_hash(probe) != metadata['mcmc_support_sha256']:
        raise ValueError('Matched MCMC priors or physics changed; rebuild Fisher reference')
    if digest(root / 'benchmark.yaml') != metadata['benchmark_sha256']:
        raise ValueError('Matched Fisher benchmark hash changed')
    prior = Prior(parameterization=Parameterization(info_params=info['params']),
                  info_prior=info.get('prior'))
    names = metadata['names']
    prior_names = list(prior.params)
    if set(names) != set(prior_names) or len(names) != len(prior_names):
        raise ValueError('Fisher names must contain every sampled MCMC name exactly once')
    prior_order = []
    for name in prior_names:
        prior_order.append(names.index(name))
    if not metadata['sampling_valid']:
        raise ValueError('Fisher sampling has not been certified')
    for filename, key in [('fisher.txt', 'fisher_sha256'),
                          ('bounded_covariance.txt', 'covariance_sha256')]:
        if digest(root / filename) != metadata[key]:
            raise ValueError(f'Matched reference bytes changed: {filename}')
    gate = root / 'fisher' / 'fom_accuracy.tsv'
    if digest(gate) != metadata['convergence_sha256']:
        raise ValueError('Fisher convergence record differs from its certification')
    bank_metadata = metadata['bank_metadata']
    if (25 != len(bank_metadata['proposal_indices']) or
        len(set(bank_metadata['proposal_indices'])) != 25):
        raise ValueError('Require 25 distinct accepted proposal indices')
    for key, value in {'omegam': 0.3, 'As_1e9': 2.1, 'w': -1.,
                       'w0pwa': -1., 'omegab': 0.04}.items():
        if value != metadata['center'][names.index(key)]:
            raise ValueError(f'Fisher center {key} must equal {value}')
    result = {}
    for label, filename, count in [('focused', 'focused_25_joint.txt', 25),
                                    ('broad', 'prior_25.txt', 25)]:
        path = root / filename
        table = np.loadtxt(path, ndmin=2, dtype=np.float64)
        header = path.read_text().splitlines()[0].lstrip('# ').split()
        if header != names or (count, len(names)) != table.shape:
            raise ValueError(f'{path}: require complete ordered names and {count} rows')
        if not np.isfinite(table).all() or count != len(np.unique(table, axis=0)):
            raise ValueError(f'{path}: rows must be finite and unique')
        for index, row in enumerate(table):
            if not np.isfinite(prior.logps(x=row[prior_order])).all():
                raise ValueError(f'{path}: row {index} violates the actual MCMC prior')
        if 'focused' == label:
            # Joint 95% test: with C = L L^T (Cholesky), z = L^-1 (x - center)
            # has unit covariance, so z^T z is the squared Fisher distance of
            # the row; it must not exceed the chi2 quantile of the 95% region.
            covariance = np.loadtxt(root / 'bounded_covariance.txt', ndmin=2)
            root_matrix = np.linalg.cholesky(covariance)
            offsets = table - np.asarray(metadata['center'])
            normalized = np.linalg.solve(root_matrix, offsets.T).T
            radii = np.sum(normalized * normalized, axis=1)
            if np.any(radii > bank_metadata['joint_95_limit'] * (1 + 1.e-12)):
                raise ValueError('Focused bank contains a row outside joint Fisher 95%')
            # 13 rows inside the joint 68% region, 12 between 68% and 95%
            inner_rows = int(np.sum(radii <= bank_metadata['inner_limit'] * (1 + 1.e-12)))
            if (bank_metadata['inner_count'], bank_metadata['shell_count']) != (13, 12) \
                    or 13 != inner_rows:
                raise ValueError('Focused sample needs 13 inner and 12 shell rows')
            np.testing.assert_array_equal(table, bank_metadata['focused_rows'])
        result[label] = []
        for row in table:
            # dict(zip(...)) pairs the i-th name with the i-th value:
            # {name: value} for one point, the form Cobaya evaluates
            result[label].append(dict(zip(names, row.tolist())))
    # Fixed seeds per probe; the broad bank uses seed + 10000.
    seed = 314159 if 'shear' == probe else 271828
    if seed != bank_metadata['seed'] or seed + 10000 != bank_metadata['broad_seed']:
        raise ValueError('Point-bank seeds differ from the fixed probe seeds')
    # Broad bank replay: draw 25 prior points with the N-models generator and
    # compare them, in the Fisher name order, with the stored rows.
    from shared_test_units.common import draw_nmodels_prior_rows
    drawn_names, drawn = draw_nmodels_prior_rows(
        info=info, n_models=25, seed=seed + 10000)
    draw_order = []
    for name in names:
        draw_order.append(list(drawn_names).index(name))
    expected_broad = []
    for point in result['broad']:
        # the values of one point, listed in the Fisher name order
        expected_broad.append([point[name] for name in names])
    np.testing.assert_array_equal(drawn[:, draw_order], expected_broad)
    # Focused bank replay: redraw the focused points with the same function
    # and seed that wrote them (mcmc_w0wa_fisher.draw_focused_rows: 13 inside
    # the joint 68% Fisher region, 12 between 68% and 95%). The rows, their
    # proposal indices and the rejection counts must all match.
    from mcmc_w0wa_fisher import draw_focused_rows
    covariance = np.loadtxt(root / 'bounded_covariance.txt', ndmin=2)
    root_matrix = np.linalg.cholesky(covariance)

    def prior_values(row):
        # prior log densities of a row given in the Fisher name order
        return prior.logps(x=row[prior_order])

    drawn = draw_focused_rows(metadata['center'], root_matrix, prior_values, seed)
    np.testing.assert_array_equal(drawn['rows'], bank_metadata['focused_rows'])
    if (drawn['proposal_indices'] != bank_metadata['proposal_indices']
            or drawn['rejected'] != bank_metadata['rejected']):
        raise ValueError('Fisher proposal indices or rejection accounting differs')
    result['metadata'] = metadata
    return result


def provenance(probe, info, ladder, finer):
    """Fingerprint every file and setting that can change the numbers.

    The record lists the SHA-256 digest of every source file of the
    project, CosmoLike, Cobaya, CAMB and the lsst_y1 data, build products
    and caches excluded (BUILD_SUFFIXES, .git, build/, __pycache__). The
    project yamls go to a separate 'raw_sources' entry: computation_identity()
    drops it, so editing a yaml comment does not void the committed times,
    while 'prior_physics_sha256' still catches a change of priors or
    physics. The candidate hashes and the thread counts complete the record.

    Arguments:
      probe = 'shear' or '3x2pt'.
      info = Cobaya input (not read; kept for the call signature).
      ladder = (name, setting) pairs from candidates().
      finer = the finer reference setting.

    Returns:
      {'raw_sources': {path: digest}, 'files': {path: digest},
       'prior_physics_sha256', 'candidates', 'finer', 'omp_threads',
       'blas_threads'}, paths relative to COCOA.

    Raises:
      ValueError when a source folder is missing or holds no files.
    """
    from mcmc_w0wa_fisher import mcmc_support_hash
    paths = [SCRIPT, TESTS / 'cocoa_test_utils.py',
             TESTS / 'mcmc_w0wa_fisher.py']
    for root in [PROJECT / 'likelihood', PROJECT / 'interface', PROJECT / 'mcmc',
                 REFERENCE / probe,
                 COCOA / 'external_modules/code/cosmolike_core/shared_test_units',
                 COCOA / 'external_modules/code/cosmolike_core/cosmolike_notebook_utils',
                 COCOA / 'external_modules/code/cosmolike_core/cosmolike',
                 COCOA / 'external_modules/code/cosmolike_core/cfastpt',
                 COCOA / 'external_modules/code/cosmolike_core/theory',
                 COCOA / 'cobaya/cobaya',
                 COCOA / 'external_modules/code/CAMB',
                 COCOA / 'external_modules/data/lsst_y1']:
        if not root.exists():
            raise ValueError(f'Required provenance source missing: {root}')
        count = 0
        for path in sorted(root.rglob('*')):
            # Test the parts below the root, so the checkout's own folder
            # names (for example /scratch/build/cocoa) never matter.
            parts = path.relative_to(root).parts
            skip = ('.git' in parts or '__pycache__' in parts or 'build' in parts
                    or 'Releaselib' in parts or path.suffix in BUILD_SUFFIXES)
            for part in parts:
                if part.endswith('.egg-info'):
                    skip = True
            if path.is_file() and not skip:
                paths.append(path)
                count += 1
        if 0 == count:
            raise ValueError(f'Provenance source has no files: {root}')
    files = {}
    raw_sources = {}
    for path in paths:
        relative = str(path.relative_to(COCOA))
        if path.suffix in ('.yaml', '.yml') and PROJECT in path.parents:
            raw_sources[relative] = digest(path)
        else:
            files[relative] = digest(path)
    return {'raw_sources': raw_sources, 'files': files,
            'prior_physics_sha256': mcmc_support_hash(probe),
            'candidates': canonical(ladder), 'finer': canonical(finer),
            'omp_threads': int(os.environ['OMP_NUM_THREADS']), 'blas_threads': 1}


# Sources of the computation itself, relative to Cocoa: the compiled
# CosmoLike code and interface, the likelihood, Cobaya, CAMB and the data.
# A race condition or a cost lives here; the test scripts and their comments
# change neither, so editing them keeps the preflight and the timings valid.
COMPUTATION_ROOTS = ('projects/lsst_y1/likelihood/',
                     'projects/lsst_y1/interface/',
                     'external_modules/code/cosmolike_core/cosmolike/',
                     'external_modules/code/cosmolike_core/cfastpt/',
                     'external_modules/code/cosmolike_core/theory/',
                     'cobaya/cobaya/',
                     'external_modules/code/CAMB/',
                     'external_modules/data/lsst_y1/')


def computation_identity(record):
    """Return the part of a provenance record the computation depends on.

    Arguments:
      record = a provenance() record.

    Returns:
      a new dict with the digests of the files under COMPUTATION_ROOTS, the
      prior and physics hash, the candidate and finer settings and the
      thread counts. The test scripts, shared_test_units, the point samples
      and the project yaml text are left out: the preflight and the
      committed times are checked against this part only.
    """
    files = {}
    for path in sorted(record['files']):
        if path.startswith(COMPUTATION_ROOTS):
            files[path] = record['files'][path]
    return {'files': files,
            'prior_physics_sha256': record['prior_physics_sha256'],
            'candidates': record['candidates'],
            'finer': record['finer'],
            'omp_threads': record['omp_threads'],
            'blas_threads': record['blas_threads']}


def worker(request, output):
    """Evaluate one setting at a list of points in this process and save it.

    Runs in a fresh process started by evaluate(), so every setting starts
    with empty CosmoLike and CAMB caches. Builds the Cobaya model with the
    setting, runs one warm-up evaluation (first-time allocations stay out of
    the timings), and checks the OpenMP thread count, the mask and the
    precision matrix, and that the likelihood and CAMB really run with the
    requested controls (readback). Then evaluates every row with
    cached=False and records the data vector and the pair (CosmoLike
    seconds, CAMB seconds) from Cobaya's timers.

    Arguments:
      request = {'probe', 'setting', 'rows', 'warmup'} read from the JSON
                request file; rows = list of {name: value} points.
      output = .npz file to write.

    Returns:
      nothing. Writes output with vectors (rows x N), precision (N x N),
      costs (rows x 2, seconds), mask (N) and readback (JSON text).

    Raises:
      ValueError when a check fails (nonfinite prediction, readback or shape
      differs, wrong nonlinear model or N_eff); AssertionError when the mask
      changes between rows.
    """
    # dependencies() returns (u, np, update_info, yaml_load_file,
    # Parameterization, Prior); the worker needs only the first two.
    loaded = dependencies()
    u = loaded[0]
    np = loaded[1]
    from shared_test_units.projection_suites import (
        _interface, _masked_vector_fn, _check_native_threads)
    ci = _interface(u)
    read = _masked_vector_fn(u, ci)
    info, like_name = configuration(request['probe'])
    setting = request['setting']
    info['likelihood'][like_name].update(setting['likelihood'])
    info['theory']['camb']['extra_args'].update(setting['camb'])
    vectors = []
    costs = []
    with u.make_model(info) as model:
        like = model.likelihood[like_name]
        camb_parts = []
        for name, component in model.theory.items():
            if 'camb' == name or name.startswith('camb.'):
                camb_parts.append(component)
        if not camb_parts:
            raise ValueError('CAMB timers missing')
        warm = model.logposterior(request['warmup'], cached=False)
        if not np.isfinite(warm.logpost):
            raise ValueError('Nonfinite warm-up prediction')
        _check_native_threads(ci=ci, expected=int(os.environ['OMP_NUM_THREADS']))
        precision = np.asarray(ci.get_inv_cov_masked())
        mask = np.asarray(ci.get_mask())
        if (mask.ndim != 1 or not np.isin(mask, [0, 1]).all()
                or precision.shape != (len(mask), len(mask))
                or not np.isfinite(precision).all()):
            raise ValueError('Runtime mask and retained precision shape disagree')
        controls = ('accuracyboost', 'internal_accuracyboost', 'integration_accuracy',
                    'integration_accuracy_ss', 'integration_accuracy_gs',
                    'integration_accuracy_gg', 'lmax', 'kmax_boltzmann',
                    'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
                    'lmax_nonlimber', 'use_emulator', 'non_linear_emul', 'IA_model',
                    'data_file', 'path')
        for key in controls:
            value = setting['likelihood'][key]
            if getattr(like, key) != value:
                raise ValueError(f'Likelihood readback differs: {key}')
        _, transfer = model.theory['camb.transfers'].get_CAMB_transfers()
        params = transfer.Params
        if (params.Accuracy.AccuracyBoost != setting['camb']['AccuracyBoost'] or
            params.Transfer.k_per_logint != setting['camb']['k_per_logint'] or
            params.Transfer.kmax < setting['camb']['kmax']):
            raise ValueError('CAMB numerical readback differs')
        for index, point in enumerate(request['rows']):
            # Cobaya timers accumulate (time_sum); the time of this row is the
            # difference of the sums before and after it. CAMB time adds every
            # CAMB component (sum over a generator of the parts' sums).
            native_before = like.timer.time_sum
            camb_before = sum(part.timer.time_sum for part in camb_parts)
            result = model.logposterior(point, cached=False)
            pair = [like.timer.time_sum - native_before,
                    sum(part.timer.time_sum for part in camb_parts) - camb_before]
            vector = np.asarray(read(), dtype=np.float64)
            if not np.isfinite(result.logpost) or not np.isfinite(vector).all():
                raise ValueError(f'Nonfinite prediction at exact row {index}: {point}')
            if not np.array_equal(precision, np.asarray(ci.get_inv_cov_masked())):
                raise ValueError('Survey precision changed across rows')
            if vector.shape != (len(mask),):
                raise ValueError('Runtime full vector shape differs from the mask')
            np.testing.assert_array_equal(mask, np.asarray(ci.get_mask()))
            vectors.append(vector.copy())
            costs.append(pair)
    readback = {'native': {}, 'CAMB': {
        'AccuracyBoost': params.Accuracy.AccuracyBoost,
        'k_per_logint': params.Transfer.k_per_logint,
        'effective_kmax': params.Transfer.kmax,
        'nnu': params.N_eff,
        'nonlinear_model': str(type(params.NonLinearModel)),
        'halofit_version': params.NonLinearModel.halofit_version},
        'omp_threads': int(os.environ['OMP_NUM_THREADS'])}
    if not np.isclose(params.N_eff, setting['camb']['nnu'], rtol=0, atol=1.e-12):
        raise ValueError('Runtime CAMB neutrino convention differs')
    if params.NonLinearModel.halofit_version != 'mead2020':
        raise ValueError('Runtime CAMB nonlinear route differs from HMCode2020')
    for key in controls:
        readback['native'][key] = getattr(like, key)
    np.savez_compressed(output, vectors=vectors, precision=precision, costs=costs,
                        mask=mask, readback=json.dumps(readback))


def evaluate(probe, setting, rows, target, warmup=None, threads=None):
    """Evaluate one setting at a list of points in a new Python process.

    Writes the request next to target (same name, .json), runs this script
    with --worker from COCOA, waits for it, and reads its .npz output. A new
    process per setting means no cache or static state of one setting can
    reach the next one.

    Arguments:
      probe = 'shear' or '3x2pt'.
      setting = {'likelihood': dict, 'camb': dict} from candidates().
      rows = list of {name: value} points.
      target = .npz path the worker writes.
      warmup = point of the untimed warm-up evaluation; None = last row.
      threads = OMP_NUM_THREADS of the worker; None = inherit.

    Returns:
      {'vectors', 'precision', 'costs', 'mask', 'readback'} as numpy arrays
      (see worker()).

    Raises:
      subprocess.CalledProcessError when the worker fails.
    """
    request = target.with_suffix('.json')
    if warmup is None:
        warmup = rows[-1]
    request.write_text(json.dumps({'probe': probe, 'setting': setting,
                                   'rows': rows, 'warmup': warmup}))
    environment = os.environ.copy()
    if threads is not None:
        environment['OMP_NUM_THREADS'] = str(threads)
    subprocess.run([sys.executable, str(SCRIPT), '--worker', str(request),
                    '--output', str(target)], cwd=COCOA, check=True, env=environment)
    import numpy as np
    with np.load(target, allow_pickle=False) as saved:
        # one entry per array in the file; .copy() keeps the data readable
        # after the with block closes the file
        return {key: saved[key].copy() for key in saved.files}


def evaluate_all(jobs, mpi_comm=None):
    """Run evaluate() for every job, split over MPI ranks, and read all results.

    Arguments:
      jobs = keyword arguments of evaluate(), one dict per evaluation; each
             names its own output file.
      mpi_comm = MPI communicator, or None for serial execution.

    Rank r runs jobs r, r + size, r + 2 size, ... in order. After every rank
    finishes, each rank reads every output file, so all ranks continue with
    the same results. A rank whose job fails skips its remaining jobs; the
    other ranks finish theirs, and the failure then stops every rank at the
    exchange of the error messages.
    """
    import numpy as np
    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    error = None
    for index, job in enumerate(jobs):
        if rank != index % size:
            continue
        try:
            # ** passes the dict entries as keyword arguments:
            # evaluate(probe=..., setting=..., rows=..., target=..., ...)
            evaluate(**job)
        except Exception as failure:
            error = f'{job["target"].name}: {failure}'
            break
    errors = [error]
    if mpi_comm is not None:
        errors = mpi_comm.allgather(error)
    # keep only the ranks that reported a failure
    errors = [message for message in errors if message is not None]
    if errors:
        raise RuntimeError('; '.join(errors))
    results = []
    for job in jobs:
        with np.load(job['target'], allow_pickle=False) as saved:
            # one entry per array in the file, copied out before it closes
            results.append({key: saved[key].copy() for key in saved.files})
    return results


def distances(candidate, reference):
    """Return the prediction distance delta chi2 of a candidate at every row.

    delta chi2_i = r_i^T C^-1 r_i with r_i = candidate vector minus reference
    vector at row i and C^-1 the retained precision matrix (the full matrix,
    not its diagonal). Both evaluations must use the same mask and
    precision, or the comparison would mix different data sets.

    Arguments:
      candidate = evaluate() result of the candidate.
      reference = evaluate() result of the reference, same rows.

    Returns:
      1-D float array, one delta chi2 per row.

    Raises:
      ValueError when masks, precisions or shapes differ, or a distance is
      nonfinite or negative.
    """
    import numpy as np
    if not np.array_equal(candidate['mask'], reference['mask']):
        raise ValueError('Candidate and reference retained masks differ')
    if not np.array_equal(candidate['precision'], reference['precision']):
        raise ValueError('Candidate and reference precision differ')
    if candidate['vectors'].shape != reference['vectors'].shape:
        raise ValueError('Candidate and reference vector shapes differ')
    residual = candidate['vectors'] - reference['vectors']
    precision = reference['precision']
    if residual.ndim != 2 or precision.shape != (residual.shape[1],)*2:
        raise ValueError('Prediction vector or precision shape differs')
    # einsum computes, for every row i, sum_jk residual[i,j] P[j,k] residual[i,k]
    scores = np.einsum('ij,jk,ik->i', residual, precision, residual)
    if not np.isfinite(scores).all() or (scores < 0).any():
        raise ValueError('Prediction distances must be finite and nonnegative')
    return scores


def runtime_preflight(probe, ladder, finer, points, output, mpi_comm=None):
    """Check that every candidate gives bitwise reproducible predictions.

    Arguments:
      probe = 'shear' or '3x2pt'.
      ladder = (name, setting) pairs in the fixed order of the script.
      finer = setting of the finer reference.
      points = {'focused': rows, 'broad': rows} from bank().
      output = folder for the preflight vectors.
      mpi_comm = MPI communicator, or None for serial execution.

    Returns:
      {name: record} for every ladder candidate and the finer reference.

    Two checks per setting, both bitwise:
      1. Cache: one process at the run's thread count evaluates focused rows
         0, 0, 1, 0. The repeat (0 after 0) and the revisit (0 after 1) must
         equal the first evaluation.
      2. Threads: a second process at another thread count (1, or 2 when
         the run itself uses 1) evaluates focused row 0 only. A race
         condition in the OpenMP code changes this vector.
    """
    import numpy as np
    output.mkdir(parents=True, exist_ok=True)
    first = points['focused'][0]
    sequence = [first, first, points['focused'][1], first]
    other_threads = 1
    if 1 == int(os.environ['OMP_NUM_THREADS']):
        other_threads = 2
    settings = ladder + [('finer', finer)]
    # Two jobs per setting. evaluate_all gives job j to rank j % size, so
    # the order inside each pair alternates with the setting index: every
    # rank then receives about the same number of slow single-thread jobs.
    jobs = []
    for index in range(len(settings)):
        name = settings[index][0]
        setting = settings[index][1]
        cache_job = {'probe': probe, 'setting': setting, 'rows': sequence,
                     'target': output / (name + '.npz')}
        thread_job = {'probe': probe, 'setting': setting, 'rows': [first],
                      'target': output / (name + '_other_threads.npz'),
                      'threads': other_threads}
        if 0 == index % 2:
            jobs.append(cache_job)
            jobs.append(thread_job)
        else:
            jobs.append(thread_job)
            jobs.append(cache_job)
    measured = evaluate_all(jobs, mpi_comm)
    # file name -> result, so each check finds its job whatever the order
    results = {}
    for index in range(len(jobs)):
        results[jobs[index]['target'].name] = measured[index]
    baseline = None
    records = {}
    for name, setting in settings:
        result = results[name + '.npz']
        other = results[name + '_other_threads.npz']
        # check 1: the repeat (row 1) and the revisit (row 3) equal row 0
        for row in (1, 3):
            np.testing.assert_array_equal(result['vectors'][0], result['vectors'][row])
        # check 2: the other thread count gives the same first vector
        np.testing.assert_array_equal(result['vectors'][:1], other['vectors'])
        np.testing.assert_array_equal(result['precision'], other['precision'])
        np.testing.assert_array_equal(result['mask'], other['mask'])
        # every setting shares the data mask and the precision matrix
        if baseline is not None:
            np.testing.assert_array_equal(result['precision'], baseline['precision'])
            np.testing.assert_array_equal(result['mask'], baseline['mask'])
        baseline = result
        records[name] = {'settings_sha256': canonical(setting),
                         'readback': json.loads(str(result['readback'])),
                         'mask_sha256': canonical(result['mask'].tolist()),
                         'vector_shape': list(result['vectors'].shape),
                         'repeat_change_revisit_bitwise': True,
                         'cross_thread_bitwise': True,
                         'other_threads': other_threads}
    return records


def validate_production(probe, info, like, record):
    """Check that the shipped example still runs the committed selection.

    Compares every CosmoLike control of NATIVE_NUMERICAL and every CAMB key
    of LCDM_CAMB in the example yaml with 'selected_controls' of the record,
    and the prior and physics hash with the one the selection was scored on.

    Arguments:
      probe = 'shear' or '3x2pt'.
      info = Cobaya input of the example, from configuration().
      like = likelihood name, from configuration().
      record = the committed results.json contents.

    Returns:
      nothing when everything matches.

    Raises:
      ValueError naming the first control, or the prior/physics hash, that
      differs.
    """
    current = info['likelihood'][like]
    selected = record['selected_controls']
    for key in NATIVE_NUMERICAL:
        if current[key] != selected['likelihood'][key]:
            raise ValueError(f'Production native {key} differs from the saved selection')
    for key in LCDM_CAMB:
        if info['theory']['camb']['extra_args'][key] != selected['camb'][key]:
            raise ValueError(f'Production CAMB {key} differs from the saved selection')
    if record['provenance']['prior_physics_sha256'] != provenance_support(probe):
        raise ValueError('Production prior or physics differs from the scored model')


def provenance_support(probe):
    """Return the hash of the prior and physics of the probe's w0wa example.

    mcmc_support_hash() digests the example's params, prior, likelihood
    options and CAMB block with every numerical accuracy control removed, so
    the hash changes with the model and not with the settings scanned here.

    Arguments:
      probe = 'shear' or '3x2pt'.

    Returns:
      the digest as a 64-character hexadecimal string.
    """
    from mcmc_w0wa_fisher import mcmc_support_hash
    return mcmc_support_hash(probe)


def committed(path):
    """Check that a file on disk equals its version in the last commit.

    Timings and records are read only when they are committed, so a result
    always points to a fixed, reviewable file. git show HEAD:<path> prints
    the committed bytes, which must equal the bytes on disk.

    Arguments:
      path = file inside the git repository that holds PROJECT.

    Returns:
      nothing when the bytes match.

    Raises:
      ValueError when the bytes differ (or path is outside the repository);
      subprocess.CalledProcessError when git does not know the file at HEAD.
    """
    root = subprocess.check_output(['git', 'rev-parse', '--show-toplevel'],
                                   cwd=PROJECT, text=True).strip()
    relative = path.resolve().relative_to(Path(root))
    saved = subprocess.check_output(['git', 'show', 'HEAD:' + str(relative)], cwd=root)
    if saved != path.read_bytes():
        raise ValueError('Timing bytes must equal the committed HEAD record')


def affordable(scores, timing, ladder):
    """Return the base and the later candidates that pass and cost little.

    Arguments:
      scores = focused prediction distances of every candidate.
      timing = committed paired CosmoLike and CAMB seconds of every candidate.
      ladder = (name, setting) pairs in the fixed order of the script.

    The base is the first candidate that passes at every focused row. A later
    candidate qualifies when it also passes and adds, in CosmoLike time and in
    CAMB time each, under 10% of the base or under 0.01 s per evaluation. The
    ladder raises controls cumulatively, so each candidate is stricter than
    the base.

    Returns:
      (base, cheap): the base name and the qualifying later names, in ladder
      order.
    """
    import numpy as np
    passing = []
    for name, setting in ladder:
        if np.all(np.asarray(scores[name]) < LIMIT):
            passing.append(name)
    if not passing:
        failing = {}
        for name, setting in ladder:
            failing[name] = np.flatnonzero(np.asarray(scores[name]) >= LIMIT).tolist()
        raise ValueError(
            'No candidate passes every focused row (rows of focused_25_joint.txt); '
            f'failing rows per candidate: {failing}. Add a stricter candidate to '
            'candidates() or check the reference stability.')
    base = passing[0]
    baseline = np.mean(timing[base]['paired_seconds'], axis=0)
    cheap = []
    for name in passing[1:]:
        incremental = np.mean(timing[name]['paired_seconds'], axis=0) - baseline
        if np.all((incremental < .1 * baseline) | (incremental < .01)):
            cheap.append(name)
    return base, cheap


def median_gain(scores, broad_scores, base, name):
    """Larger of the focused and broad median gains of one candidate.

    Arguments:
      scores = focused prediction distances of every candidate.
      broad_scores = broad prediction distances of the base and the candidate.
      base = name of the base candidate.
      name = name of the candidate.

    Returns:
      The base's median prediction distance minus the candidate's, over the
      same rows, taking the larger of the focused and the broad value.
    """
    import numpy as np
    focused = np.median(scores[base]) - np.median(scores[name])
    broad = np.median(broad_scores[base]) - np.median(broad_scores[name])
    return float(max(focused, broad))


def select(scores, broad_scores, base, cheap):
    """Return the selected candidate by golden rule 1.

    Arguments:
      scores = focused prediction distances of every candidate.
      broad_scores = broad prediction distances of the base and of every
                     candidate in cheap.
      base = name of the base candidate (see affordable).
      cheap = affordable candidates, in ladder order (see affordable).

    Returns:
      The last candidate in cheap whose median gain reaches GAIN_LIMIT, or
      the base when none does. This script holds the example's only
      selection, and the ladder starts at the LCDM setting, so the base is
      the LCDM start whenever that setting passes; rule 1's shared budget
      equals the per-candidate cost test, and the selected setting already
      passed at every focused row.
    """
    selected = base
    for name in cheap:
        if GAIN_LIMIT <= median_gain(scores, broad_scores, base, name):
            selected = name
    return selected


def postprocessing(probe, ladder, selected, points, broad_reference, broad_scores,
                   broad_costs, out, mpi_comm=None):
    """Choose the postprocessing setting: the first in ladder order below LIMIT.

    Arguments:
      probe = 'shear' or '3x2pt'.
      ladder = (name, setting) pairs, cheapest first (candidates()).
      selected = the MCMC setting chosen by select(); the walk starts there,
                 so the postprocessing setting is never looser than it.
      points = the focused and broad rows (bank()).
      broad_reference = the finer setting evaluated on the broad rows.
      broad_scores = broad prediction distances already measured, by name;
                     filled in place for every candidate this walk evaluates.
      broad_costs = the matching measured seconds, filled in place.
      out = folder of the evaluation files.
      mpi_comm = MPI communicator, or None for serial execution.

    Returns:
      (name, warning). name is the first ladder candidate whose broad
      distance is below LIMIT at every broad row. When none is, name is the
      candidate with the smallest median broad distance (ties to the earlier
      candidate) and warning lists the rows still at or above LIMIT;
      otherwise warning is empty.

    The walk evaluates missing candidates in ladder order, as many at once
    as there are MPI ranks, and stops at the first that passes. The choice
    depends only on the distances, never on run times.
    """
    import numpy as np
    size = 1 if mpi_comm is None else mpi_comm.Get_size()
    settings = dict(ladder)
    # Only the selected setting and the stricter rungs after it are candidates;
    # the ladder raises controls cumulatively.
    order = []
    for pair in ladder:
        order.append(pair[0])
    order = order[order.index(selected):]
    for position in range(len(order)):
        name = order[position]
        if name not in broad_scores:
            # Evaluate the next missing candidates, one per rank.
            batch = []
            for later in order[position:]:
                if later not in broad_scores and len(batch) < size:
                    batch.append(later)
            jobs = []
            for later in batch:
                jobs.append({'probe': probe, 'setting': settings[later],
                             'rows': points['broad'],
                             'target': out / (later + '_broad.npz')})
            measured = evaluate_all(jobs, mpi_comm)
            for index in range(len(batch)):
                broad_scores[batch[index]] = distances(measured[index], broad_reference)
                broad_costs[batch[index]] = measured[index]['costs']
        if np.all(broad_scores[name] < LIMIT):
            return name, ''
    # No candidate passes: the smallest median broad distance does the best job.
    best = order[0]
    for name in order[1:]:
        if np.median(broad_scores[name]) < np.median(broad_scores[best]):
            best = name
    # list every failing broad row with its distance, as rule 1 asks
    failing = []
    for row in np.flatnonzero(broad_scores[best] >= LIMIT):
        failing.append(f'{int(row)}: {float(broad_scores[best][row]):.3g}')
    warning = (f'WARNING: no candidate brings every broad row below {LIMIT:g}; '
               f'postprocessing uses {best} (smallest median), which still fails at '
               f'broad rows (counted from 0, with delta chi2) {", ".join(failing)}')
    return best, warning


def lcdm_record():
    """Build a plot record of the saved LCDM 3x2pt accuracy scores.

    The LCDM scores come from an earlier N-models accuracy run: 75 rows,
    first the 50 broad/held points, then the 25 focused points; column 0 is
    Omega_m (checked against the point files) and column 2 the delta chi2.
    The record has the layout of results.json, so plot_records() draws the
    LCDM and w0wa rows the same way. Every input must be committed.

    Returns:
      dict with 'model_label', 'points', 'broad_label', 'selected',
      'focused_delta_chi2', 'broad' and 'omega_as_contours'.

    Raises:
      ValueError when an input is not committed, the score table is not
      75 x 4, or the scores and points are in a different order.
    """
    import numpy as np
    source = TESTS / 'data_vector/accuracy_nmodels75_example2_seed137.txt'
    broad_path = TESTS / 'nmodels_points_example2.npz'
    focused_path = TESTS / 'nmodels_focused_example2.npz'
    contour_path = TESTS / 'fisher_reference/3x2pt/lcdm_accuracy_contours.json'
    for path in (source, broad_path, focused_path, contour_path):
        committed(path)
    scores = np.loadtxt(source, ndmin=2)
    if (75, 4) != scores.shape:
        raise ValueError('LCDM saved scores require 75 rows and four columns')
    points = {}
    for label, path in [('broad', broad_path), ('focused', focused_path)]:
        with np.load(path, allow_pickle=False) as saved:
            names = saved['names'].tolist()
            points[label] = []
            for row in saved['values']:
                # {name: value} of one point (i-th name with i-th value)
                points[label].append(dict(zip(names, row.tolist())))
    for index, point in enumerate(points['broad'] + points['focused']):
        if point['omegam'] != scores[index, 0]:
            raise ValueError(f'LCDM score/point ordering differs at row {index}')
    contours = json.loads(contour_path.read_text())['panels']['omegam']
    return {'model_label': 'LCDM 3x2pt', 'points': points,
            'broad_label': 'broad / held mixture', 'selected': 'stored',
            'focused_delta_chi2': {'stored': scores[50:, 2].tolist()},
            'broad': {'selected': {'delta_chi2': scores[:50, 2].tolist()}},
            'omega_as_contours': {'95': contours[0][0], '68': contours[1][0]}}


def control_label(record, label):
    """Return a text label that lists the numerical controls of one setting.

    Arguments:
      record = a results.json record.
      label = 'selected' or 'post'; the controls are read from
              record[label + '_controls'].

    Returns:
      a three-line string: the label, the global CosmoLike and CAMB controls,
      then the per-probe integration levels, the non-Limber cap and the two
      early-exit tolerances. Records without controls (the saved LCDM
      record) give label + ' (saved ordinary LCDM)'.
    """
    if label + '_controls' not in record:
        return label + ' (saved ordinary LCDM)'
    setting = record[label + '_controls']
    native = setting['likelihood']
    camb = setting['camb']
    controls = (native['accuracyboost'], native['internal_accuracyboost'],
                native['integration_accuracy'], native['lmax'],
                native['kmax_boltzmann'], camb['AccuracyBoost'],
                camb['k_per_logint'], camb['kmax'])
    local = (native['integration_accuracy_ss'], native['integration_accuracy_gs'],
             native['integration_accuracy_gg'], native['lmax_nonlimber'],
             native['nonlimber_tolerance_gg'], native['nonlimber_tolerance_gs'])
    return (label + '\nboost/internal/level/lmax/kmax; CAMB boost/grid/kmax='
            + str(controls) + '\nss/gs/gg/cap/tol_gg/tol_gs=' + str(local))


def plot_records(paths, output):
    """Draw the delta chi2 of each record against Omega_m and in (Omega_m, A_s).

    One figure row per record. Left panel: delta chi2 of the broad points
    (circles, MCMC setting; squares, postprocessing setting) and of the
    focused points (triangles) against Omega_m, log scale, with LIMIT as a
    dashed line. Right panel: the same points in the (Omega_m, 10^9 A_s)
    plane, colored by delta chi2, with the 68% and 95% Fisher contours.
    The legend sits above the left panel; the script fails if it overlaps it.

    Arguments:
      paths = list of committed results.json paths; None = the saved LCDM
              record (lcdm_record()).
      output = figure file to write.

    Returns:
      nothing. Writes output.

    Raises:
      ValueError when a record is not committed, a score is nonfinite or
      negative, the point counts differ, or the legend covers the data.
    """
    import numpy as np
    import matplotlib
    matplotlib.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm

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
    records = []
    values = []
    for path in paths:
        if path is None:
            record = lcdm_record()
        else:
            committed(path)
            record = json.loads(path.read_text())
        records.append(record)
        for label in record['broad']:
            values.extend(record['broad'][label]['delta_chi2'])
        values.extend(record['focused_delta_chi2'][record['selected']])
    values = np.asarray(values)
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Plot scores must be finite and nonnegative')
    floor = max(min(float(values.min()), LIMIT) / 3, 1.e-12)
    ceiling = max(float(values.max()), LIMIT) * 3
    norm = LogNorm(vmin=1.e-4, vmax=1.)
    fig, axes = plt.subplots(len(records), 2, figsize=(11.25, 4.17 * len(records)),
                             squeeze=False, constrained_layout=True)
    for row, record in enumerate(records):
        points = record['points']
        focused = points['focused']
        broad = points['broad']
        focused_scores = record['focused_delta_chi2'][record['selected']]
        for label, marker in [('selected', 'o'), ('post', 's')]:
            if label not in record['broad']:
                continue
            scores = np.asarray(record['broad'][label]['delta_chi2'])
            if (len(broad),) != scores.shape or 25 != len(focused):
                raise ValueError('Score plot requires 25 focused rows and one score per broad row')
            # Omega_m of every broad point, in row order
            omega = [point['omegam'] for point in broad]
            axes[row, 0].scatter(omega, np.maximum(scores, floor), c=scores,
                                 norm=norm, cmap='viridis', marker=marker,
                                 label=(record.get('broad_label', 'Broad prior') +
                                        (' (MCMC)' if label == 'selected'
                                         else ' (postprocess)')))
        all_points = broad + focused
        # one 1-D array in the order of all_points: broad scores, then focused
        all_scores = np.concatenate([record['broad']['selected']['delta_chi2'],
                                     focused_scores])
        # the x values are the Omega_m of every focused point
        axes[row, 0].scatter([point['omegam'] for point in focused],
                             np.maximum(focused_scores, floor), c=focused_scores,
                             marker='^', norm=norm, cmap='viridis',
                             label='Fisher-focused (MCMC)')
        for start, stop, marker in [(0, len(broad), 'o'), (len(broad), len(all_points), '^')]:
            shown = all_points[start:stop]
            # x = Omega_m and y = 10^9 A_s of every shown point
            colored = axes[row, 1].scatter(
                [point['omegam'] for point in shown],
                [point['As_1e9'] for point in shown],
                c=all_scores[start:stop], norm=norm, cmap='viridis', marker=marker)
        contour = record['omega_as_contours']
        for probability, style in [('68', '-'), ('95', '--')]:
            line = np.asarray(contour[probability])
            axes[row, 1].plot(line[:, 0], line[:, 1], color='black',
                              linewidth=1.8, linestyle=style)
        axes[row, 0].axhline(LIMIT, color='black', linestyle='--')
        axes[row, 0].set_yscale('log')
        axes[row, 0].set_ylim(floor, ceiling)
        axes[row, 0].set_ylabel(r'$\Delta\chi^2$', fontsize=24)
        axes[row, 0].set_title(record['model_label'], fontsize=19)
        axes[row, 1].set_ylabel(r'$10^9 A_s$', fontsize=24)
        for axis in axes[row]:
            axis.set_xlabel(r'$\Omega_m$', fontsize=24)
            axis.tick_params(axis='both', labelsize=19)
        legend = axes[row, 0].legend(loc='lower center', bbox_to_anchor=(.5, 1.06),
                                     frameon=False, fontsize=12, ncol=3)
        fig.canvas.draw()
        if legend.get_window_extent().overlaps(axes[row, 0].get_window_extent()):
            raise ValueError('Legend overlaps the score panel')
    fig.colorbar(colored, ax=axes[:, 1], label=r'$\Delta\chi^2$', extend='both')
    fig.savefig(output, dpi=180)
    plt.close(fig)


def contours(probe, metadata):
    """Return the 68% and 95% Fisher ellipses in the (Omega_m, 10^9 A_s) plane.

    Takes the 2 x 2 block of the bounded Fisher covariance for omegam and
    As_1e9. With that block C = L L^T (Cholesky), the points center + r L u,
    u on the unit circle, form the ellipse of squared distance r^2; r^2 is
    the chi2 quantile with two degrees of freedom (2.28 at 68%, 5.99 at
    95%).

    Arguments:
      probe = 'shear' or '3x2pt'.
      metadata = reference.json contents (names and center).

    Returns:
      {'68': 257 [Omega_m, 10^9 A_s] pairs, '95': 257 pairs}; the first and
      last pair coincide, so the curve is closed.
    """
    import numpy as np
    from scipy.stats import chi2
    names = metadata['names']
    covariance = np.loadtxt(REFERENCE / probe / 'bounded_covariance.txt')
    indices = [names.index('omegam'), names.index('As_1e9')]
    covariance = covariance[np.ix_(indices, indices)]
    center = np.asarray(metadata['center'])[indices]
    angle = np.linspace(0, 2 * np.pi, 257)
    circle = np.array([np.cos(angle), np.sin(angle)])
    root = np.linalg.cholesky(covariance)
    result = {}
    for probability in ('68', '95'):
        radius2 = chi2.ppf(float(probability) / 100, df=2)
        ellipse = center[:, None] + np.sqrt(radius2) * root @ circle
        result[probability] = ellipse.T.tolist()
    return result


def main():
    """Parse the options and run one stage (see the module docstring).

    Order of the work: the worker mode returns at once; then the MPI and
    thread checks; --plot, --points and --validate-production return early;
    otherwise the configuration, the ladder, the LCDM start check, the point
    banks and the provenance are prepared, and --preflight, --retime or
    --run follows. --run requires the committed preflight receipt and
    timing.json of the same provenance.

    Returns:
      nothing. With MPI, only rank 0 writes files and prints.

    Raises:
      SystemExit (argparse) for an invalid option combination; ValueError
      when a thread variable, the preflight receipt, the committed timings
      or the reference stability fail their checks.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe', choices=tuple(PROBES), default='shear')
    modes = parser.add_mutually_exclusive_group(required=True)
    for option in ('dry-run', 'preflight', 'points', 'retime', 'run', 'plot', 'validate-production'):
        modes.add_argument('--' + option, action='store_true')
    modes.add_argument('--worker', type=Path)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--fisher-input', type=Path)
    parser.add_argument('--lcdm-record', type=Path)
    parser.add_argument('--mpi', action='store_true',
                        help='Split --preflight and --run evaluations over MPI ranks')
    args = parser.parse_args()
    # A worker process evaluates one request and never touches MPI; it can
    # inherit the launcher's variables, so it runs before the MPI checks.
    if args.worker:
        worker(json.loads(args.worker.read_text()), args.output)
        return
    mpi_comm = None
    if args.mpi:
        from mpi4py import MPI
        mpi_comm = MPI.COMM_WORLD
    root = mpi_comm is None or 0 == mpi_comm.Get_rank()
    launched = 1
    for key in ('OMPI_COMM_WORLD_SIZE', 'PMI_SIZE', 'PMIX_SIZE', 'MV2_COMM_WORLD_SIZE'):
        launched = max(launched, int(os.environ.get(key, '1')))
    if mpi_comm is None and 1 < launched:
        parser.error('Use --mpi when the script runs under mpirun')
    if args.mpi and not (args.preflight or args.run):
        parser.error('--mpi splits only --preflight and --run; --retime runs in one '
                     'process so no other rank shares the machine while committed '
                     'times are measured')
    if args.plot:
        if '3x2pt' != args.probe:
            parser.error('--plot currently compares tracked 3x2pt LCDM and w0wa records')
        plot_records([args.lcdm_record, args.output / args.probe / 'results.json'],
                     args.output / args.probe / 'lcdm_w0wa_accuracy.png')
        return
    for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
                'NUMEXPR_NUM_THREADS'):
        if '1' != os.environ.get(key):
            raise ValueError(f'Set {key}=1 before starting Python')
    if 1 > int(os.environ['OMP_NUM_THREADS']):
        raise ValueError('OMP_NUM_THREADS must be positive')
    if args.points:
        if args.fisher_input is None:
            parser.error('--points requires --fisher-input with a certified reference')
        dependencies()
        from mcmc_w0wa_fisher import bank as build_bank
        build_bank(probe=args.probe, reference=args.fisher_input,
                   output=REFERENCE / args.probe)
        return
    info, like = configuration(args.probe)
    ladder, finer = candidates(info, like, args.probe)
    if args.validate_production:
        record_path = args.output / args.probe / 'results.json'
        committed(record_path)
        validate_production(args.probe, info, like, json.loads(record_path.read_text()))
        print('Production numerical controls equal the committed selection')
        return
    lcdm_start = verify_lcdm_start(args.probe)
    if args.dry_run:
        print(json.dumps({'configuration': info, 'candidates': ladder, 'finer': finer,
                          'frozen_lcdm_start': lcdm_start},
                         indent=2, default=str))
        return
    points = bank(args.probe, info)
    source = provenance(args.probe, info, ladder, finer)
    if args.preflight:
        runtime = runtime_preflight(args.probe, ladder, finer, points,
                                    args.output / args.probe / 'preflight', mpi_comm)
        receipt = {'provenance': source, 'runtime': runtime}
        if root:
            path = args.output / args.probe / 'preflight' / 'runtime_preflight.json'
            path.write_text(json.dumps(receipt, indent=2) + '\n')
            print(json.dumps(receipt, indent=2))
        return
    out = args.output.resolve() / args.probe
    # --retime writes this file under the same --output folder
    timing_path = out / 'timing.json'
    receipt_path = args.output / args.probe / 'preflight' / 'runtime_preflight.json'
    receipt = json.loads(receipt_path.read_text())
    if computation_identity(receipt['provenance']) != computation_identity(source):
        raise ValueError('Runtime preflight provenance differs; repeat --preflight')
    for name, setting in ladder + [('finer', finer)]:
        checked = receipt['runtime'][name]
        if (checked['settings_sha256'] != canonical(setting)
                or not checked['repeat_change_revisit_bitwise']
                or not checked['cross_thread_bitwise']):
            raise ValueError(f'{name}: matching runtime and determinism preflight required')
    if args.run:
        committed(timing_path)
        timing = json.loads(timing_path.read_text())
        if computation_identity(timing['provenance']) != computation_identity(source):
            raise ValueError('Timing provenance differs; use explicit --retime stage')
        for name, setting in ladder:
            record = timing['candidates'][name]
            if canonical(setting) != record['settings_sha256']:
                raise ValueError(f'Timing settings hash differs: {name}')
            import numpy as np
            for component_key in ('paired_seconds', 'lcdm_paired_seconds'):
                costs = np.asarray(record[component_key])
                if ((10, 2) != costs.shape or not np.isfinite(costs).all()
                        or (costs <= 0).any()):
                    raise ValueError(f'{name}: require ten positive component pairs')
            if record['component_order'] != ['CosmoLike', 'CAMB']:
                raise ValueError(f'{name}: timing component order differs')
            # The record names the warm-up and timing rows it was measured on
            # (warmup_sha256, timing_rows_sha256). They are not checked: a
            # candidate's cost depends on the code and the settings, and every
            # candidate was timed on the same rows, so a new focused sample
            # does not require new timings.
    out.mkdir(parents=True, exist_ok=True)
    if args.retime:
        timing = {'provenance': source, 'candidates': {}}
        # The same ten rows at w0wa and at w0 = -1, wa = 0 (LCDM), each after
        # one warm-up; every setting gives two timing jobs.
        lcdm = deepcopy(points['focused'][1:11])
        for point in lcdm:
            point['w'] = -1.0
            point['w0pwa'] = -1.0
        lcdm_warmup = deepcopy(points['focused'][0])
        lcdm_warmup.update(w=-1.0, w0pwa=-1.0)
        jobs = []
        for name, setting in ladder:
            jobs.append({'probe': args.probe, 'setting': setting,
                         'rows': points['focused'][1:11],
                         'target': out / ('timing_' + name + '.npz'),
                         'warmup': points['focused'][0]})
            jobs.append({'probe': args.probe, 'setting': setting, 'rows': lcdm,
                         'target': out / ('timing_lcdm_' + name + '.npz'),
                         'warmup': lcdm_warmup})
        measured = evaluate_all(jobs, mpi_comm)
        import numpy as np
        for index, (name, setting) in enumerate(ladder):
            costs = measured[2 * index]['costs']
            lcdm_result = measured[2 * index + 1]
            if ((10, 2) != costs.shape or not np.isfinite(costs).all()
                    or (costs <= 0).any()):
                raise ValueError(f'{name}: require ten positive component pairs')
            timing['candidates'][name] = {
                'settings_sha256': canonical(setting),
                'timing_rows_sha256': canonical(points['focused'][1:11]),
                'warmup_sha256': canonical(points['focused'][0]),
                'component_order': ['CosmoLike', 'CAMB'],
                'paired_seconds': costs.tolist(),
                'lcdm_paired_seconds': lcdm_result['costs'].tolist(),
            }
        if root:
            (out / 'timing.json').write_text(json.dumps(timing, indent=2) + '\n')
        return
    # Focused rows: the high and finer references and every ladder candidate.
    jobs = [{'probe': args.probe, 'setting': ladder[-1][1], 'rows': points['focused'],
             'target': out / 'high.npz'},
            {'probe': args.probe, 'setting': finer, 'rows': points['focused'],
             'target': out / 'finer.npz'}]
    # The last ladder entry is the high reference itself, evaluated above.
    for name, setting in ladder[:-1]:
        jobs.append({'probe': args.probe, 'setting': setting, 'rows': points['focused'],
                     'target': out / (name + '.npz')})
    measured = evaluate_all(jobs, mpi_comm)
    reference, refined = measured[0], measured[1]
    stability = distances(reference, refined)
    import numpy as np
    if root:
        np.savetxt(out / 'reference_stability.txt', stability, fmt='%.17g')
    failures = np.flatnonzero(stability >= STABILITY_LIMIT).tolist()
    if failures:
        raise ValueError(f'Reference stability failed at exact focused rows {failures}')
    scores = {}
    for index, (name, setting) in enumerate(ladder[:-1]):
        scores[name] = distances(measured[2 + index], refined).tolist()
    scores[ladder[-1][0]] = stability.tolist()
    # Broad rows for the base and every affordable candidate decide the
    # median gain; postprocessing() then walks the ladder for the post setting.
    base, cheap = affordable(scores, timing['candidates'], ladder)
    # dict() of (name, setting) pairs gives the lookup table {name: setting}
    settings = dict(ladder)
    broad_names = [base] + cheap
    jobs = [{'probe': args.probe, 'setting': finer, 'rows': points['broad'],
             'target': out / 'broad_finer.npz'}]
    for name in broad_names:
        jobs.append({'probe': args.probe, 'setting': settings[name],
                     'rows': points['broad'], 'target': out / (name + '_broad.npz')})
    measured = evaluate_all(jobs, mpi_comm)
    broad_reference = measured[0]
    broad_scores = {}
    broad_costs = {}
    for index, name in enumerate(broad_names):
        broad_scores[name] = distances(measured[1 + index], broad_reference)
        broad_costs[name] = measured[1 + index]['costs']
    selected = select(scores, broad_scores, base, cheap)
    post, post_warning = postprocessing(
        args.probe, ladder, selected, points, broad_reference, broad_scores,
        broad_costs, out, mpi_comm)
    if root and post_warning:
        print(post_warning)
    gains = {}
    for name in cheap:
        gains[name] = median_gain(scores, broad_scores, base, name)
    broad = {}
    for label, name in [('base', base), ('selected', selected), ('post', post)]:
        distance = broad_scores[name]
        broad[label] = {'delta_chi2': distance.tolist(),
                        'failures': int(np.count_nonzero(distance >= LIMIT)),
                        'paired_seconds': broad_costs[name].tolist()}
    lcdm_base = np.mean(timing['candidates']['base']['lcdm_paired_seconds'], axis=0)
    lcdm_selected = np.mean(
        timing['candidates'][selected]['lcdm_paired_seconds'], axis=0)
    report = {'model_label': 'w0wa ' + args.probe,
              'points': {'focused': points['focused'], 'broad': points['broad']},
              'omega_as_contours': contours(args.probe, points['metadata']),
              'lcdm_selected_over_base_component_cost':
              (lcdm_selected / lcdm_base).tolist(),
              'provenance': source, 'base': base, 'selected': selected,
              'selected_controls': settings[selected], 'post': post,
              'post_controls': settings[post], 'post_warning': post_warning,
              'focused_delta_chi2': scores, 'broad': broad,
              'affordable': cheap, 'median_gain': gains, 'gain_limit': GAIN_LIMIT,
              'reference_stability': stability.tolist(), 'threshold': LIMIT}
    if root:
        (out / 'results.json').write_text(json.dumps(report, indent=2) + '\n')


if '__main__' == __name__:
    main()
