import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np


PROJECT = Path(__file__).resolve().parents[1]
BIAS_CENTER = (1.72716, 1.65168, 1.61423, 1.92886, 2.11633)



def certification_paths():
    paths = ['source.yaml', 'preflight.json', 'fisher.txt', 'bounded_covariance.txt']
    for filename in ('fom_accuracy.tsv', 'fisher.npz', 'numerical_settings.txt',
                     'noise_h.txt', 'noise_definition.txt', 'definition.txt',
                     'fiducial_likelihood.txt', 'evaluation_counts.txt'):
        paths.append('fisher/' + filename)
    for stage in ('refined_accuracy', 'confirmation_accuracy', 'top_accuracy'):
        for filename in ('numerical_settings.txt', 'selected_noise_h.txt',
                         'selected_noise_definition.txt', 'selected_stencils.npz',
                         'estimated_fom_shift.txt', 'estimated_fom_shift_targets.txt',
                         'evaluation_counts.txt', 'fiducial_likelihood.txt'):
            paths.append('fisher/' + stage + '/' + filename)
    for filename in ('fisher.npz', 'numerical_settings.txt', 'noise_h.txt', 'noise_half_h.txt',
                     'noise_definition.txt', 'definition.txt', 'fiducial_likelihood.txt',
                     'evaluation_counts.txt', 'sampling_convergence.txt', 'sampling_checks.txt',
                     'sampling_definition.txt', 'bounded_widths.txt', 'coarse_sampling_checks.txt',
                     'coarse_sampling_convergence.txt', 'full_step_checks.json'):
        paths.append('fisher/certified_accuracy/' + filename)
    return paths


def check_certification(reference, metadata=None):
    reference = Path(reference)
    if metadata is None:
        metadata = json.loads((reference / 'reference.json').read_text())
    artifacts = metadata.get('certification_artifacts', {})
    if set(artifacts) != set(certification_paths()):
        raise ValueError('The Fisher certification artifact list is incomplete')
    for relative, expected in artifacts.items():
        artifact = reference / relative
        if not artifact.is_file():
            raise ValueError(f'Missing Fisher certification artifact: {relative}')
        if hashlib.sha256(artifact.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Changed Fisher certification artifact: {relative}')
    if metadata['derivative_noise'] != 'fisher/certified_accuracy/noise_half_h.txt':
        raise ValueError('Derivative noise must use the portable relative reference path')
    checks = (reference / 'fisher/certified_accuracy/sampling_checks.txt').read_text()
    coarse_checks = (reference / 'fisher/certified_accuracy/coarse_sampling_checks.txt').read_text()
    if 'sampling_valid=True' not in checks or 'coarse_sampling_valid=True' not in coarse_checks:
        raise ValueError('The Fisher sampling diagnostics did not pass')
    if (metadata.get('certified_stage') != 'certified_accuracy' or
            metadata.get('sampled_matrix') != 'fisher/certified_accuracy/fisher.npz:fisher_fine'):
        raise ValueError('The sampled Fisher is not the full certified-stage matrix')
    step_checks = json.loads((reference / 'fisher/certified_accuracy/full_step_checks.json').read_text())
    with np.load(reference / 'fisher/certified_accuracy/fisher.npz') as full:
        computed_checks = full_step_checks(full)
        if (full['names'].tolist() != metadata['names'] or full['center'].tolist() != metadata['center']):
            raise ValueError('The certified full Fisher names or center differ')
        np.testing.assert_array_equal(np.loadtxt(reference / 'fisher.txt'), full['fisher_fine'])
    if step_checks != computed_checks or any(not np.isfinite(row['relative_step_change']) or abs(row['relative_step_change']) >= .01 for row in step_checks):
        raise ValueError('The full certified Fisher step checks did not pass')
    table = (reference / 'fisher/fom_accuracy.tsv').read_text()
    verdicts = [line.split('\t')[-2] for line in table.splitlines()
                if line.strip() and not line.startswith('#')]
    if 'passed' not in verdicts or 'failed' in verdicts:
        raise ValueError('The Fisher convergence diagnostics did not pass')
    return metadata

def configuration(probe):
    from cobaya.yaml import yaml_load_file
    from cobaya.parameterization import Parameterization
    from cobaya.prior import Prior

    directory = PROJECT / 'tests/fisher_reference/mcmc_w0wa' / probe
    info = yaml_load_file(str(directory / 'benchmark.yaml'))
    center = info.pop('sampler')['evaluate']['override']
    info.pop('output', None)
    prior = Prior(Parameterization(info['params']), info_prior=info.get('prior'))
    names = list(prior.params)
    if set(center) != set(names):
        raise ValueError(f'Incomplete fiducial coordinates: {set(center) ^ set(names)}')
    for name, value in {'omegam': .3, 'As_1e9': 2.1, 'omegab': .04,
                        'w': -1., 'w0pwa': -1.}.items():
        if center[name] != value:
            raise ValueError(f'Wrong matched fiducial {name}: {center[name]}')
    if not np.isfinite(prior.logps(np.array([center[n] for n in names]))).all():
        raise ValueError('The fiducial violates the matched prior')
    options = next(iter(info['likelihood'].values()))
    args = info['theory']['camb']['extra_args']
    if (options['use_emulator'] != 0 or options['non_linear_emul'] != 2
            or options['IA_model'] != 0 or args['halofit_version'] != 'mead2020'
            or args['nnu'] != 3.046 or args['standard_neutrino_neff'] != 3.046):
        raise ValueError('The matched route requires CAMB + HMCode2020, NLA, N_eff=3.046')
    number = 3 if probe == 'shear' else 4
    current = yaml_load_file(str(PROJECT / f'mcmc/EXAMPLE_MCMC{number}.yaml'))
    for name, spec in current['params'].items():
        if isinstance(spec, dict) and 'prior' in spec:
            if spec['prior'] != info['params'][name]['prior']:
                raise ValueError(f'MCMC prior differs from benchmark: {name}')
    prior = Prior(Parameterization(info["params"]), info_prior=current.get("prior"))
    return directory, info, center, prior




def full_step_checks(record):
    from shared_test_units.fisher import _fom_targets
    from cosmolike_notebook_utils.fisher import figure_of_merit

    names = record['names'].tolist()
    targets, note = _fom_targets(names, record['center'])
    checks = []
    for label, pair, keep in targets:
        kept_names = [names[index] for index in keep]
        coarse = record['fisher_coarse'][np.ix_(keep, keep)]
        fine = record['fisher_fine'][np.ix_(keep, keep)]
        ratio = figure_of_merit(fine, names=kept_names, pair=pair) / figure_of_merit(coarse, names=kept_names, pair=pair) - 1.
        checks.append({'target': label, 'relative_step_change': float(ratio)})
    return checks

def collective_call(operation, mpi_comm=None, root_only=False):
    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    result = None
    error = None
    if not root_only or rank == 0:
        try:
            result = operation()
        except Exception as caught:
            error = f'{type(caught).__name__}: {caught}'
    if mpi_comm is not None:
        errors = mpi_comm.allgather(error)
    else:
        errors = [error]
    if any(item is not None for item in errors):
        raise ValueError(f'Collective Fisher stage failed: {errors}')
    return result



def mcmc_support_hash(probe):
    from cobaya.yaml import yaml_load_file

    number = 3 if probe == 'shear' else 4
    current = yaml_load_file(str(PROJECT / f'mcmc/EXAMPLE_MCMC{number}.yaml'))
    key = next(iter(current['likelihood']))
    combo = key.split('.')[-1]
    options = yaml_load_file(str(PROJECT / f'likelihood/{combo}.yaml'))
    options.update(current['likelihood'][key])
    numerical = ('accuracyboost', 'internal_accuracyboost', 'integration_accuracy',
                 'integration_accuracy_ss', 'integration_accuracy_gs', 'integration_accuracy_gg',
                 'nonlimber_accuracyboost', 'nonlimber_tolerance_gg', 'nonlimber_tolerance_gs',
                 'lmax_nonlimber', 'lmax', 'kmax_boltzmann', 'pk_z_refinement',
                 'nonlimber_zmax', 'speed', 'debug', 'print_datavector', 'print_datavector_file')
    for name in numerical:
        options.pop(name, None)
    theory = copy.deepcopy(current['theory'])
    for name in ('AccuracyBoost', 'k_per_logint', 'kmax', 'lSampleBoost', 'lAccuracyBoost'):
        theory['camb']['extra_args'].pop(name, None)
    physics = {'params': current['params'], 'prior': current.get('prior'),
               'likelihood': {key: options}, 'theory': theory}
    return hashlib.sha256(json.dumps(physics, sort_keys=True).encode()).hexdigest()

def stage_configurations(info, ladder):
    derivative = copy.deepcopy(info)
    derivative['prior'].pop('emulator_omegabh2_cap')
    key = next(iter(info['likelihood']))
    stages = ['default_accuracy', 'refined_accuracy', 'confirmation_accuracy', 'top_accuracy']
    result = []
    for index, stage in enumerate(stages):
        settings = copy.deepcopy(derivative)
        if index:
            settings['likelihood'][key].update(ladder[index - 1][0])
            settings['theory']['camb']['extra_args'].update(ladder[index - 1][1])
        settings['likelihood'][key]['nonlimber_tolerance_gg'] = 0.
        settings['likelihood'][key]['nonlimber_tolerance_gs'] = 0.
        result.append((stage, settings))
    result.append(('certified_accuracy', copy.deepcopy(result[-1][1])))
    return result


def instantiate(settings, center, precision_reader, native):
    from ctypes import CDLL
    from cobaya.model import get_model
    from shared_test_units.projection_suites import _check_native_threads
    from threadpoolctl import threadpool_info

    model = get_model(settings)
    try:
        key = next(iter(settings['likelihood']))
        likelihood = model.likelihood[key]
        for name, value in settings['likelihood'][key].items():
            if name not in ('params', 'type', 'stop_at_error', 'version'):
                if getattr(likelihood, name) != value:
                    raise ValueError(f'Instantiated likelihood differs: {name}')
        posterior = model.logposterior(center, cached=False)
        if not np.isfinite(posterior.logpost):
            raise ValueError('The instantiated Fisher fiducial is nonfinite')
        expected_threads = int(os.environ['OMP_NUM_THREADS'])
        _check_native_threads(ci=native, expected=expected_threads)
        runtime = CDLL(native.__file__)
        threads = {'requested_openmp': expected_threads,
                   'native_openmp': runtime.omp_get_max_threads(),
                   'native_openmp_limit': runtime.omp_get_thread_limit(),
                   'native_openmp_dynamic': runtime.omp_get_dynamic(),
                   'blas_pools': [pool['num_threads'] for pool in threadpool_info()
                                  if pool['user_api'] == 'blas']}
        if tuple(native.get_nonlimber_tolerance()) != (0., 0.):
            raise ValueError('Runtime Fisher derivative early exits are not zero')
        if set(model.theory) - {'camb', 'camb.transfers'}:
            raise ValueError('The matched Fisher instantiated a non-CAMB theory')
        _, transfer = model.theory['camb.transfers'].get_CAMB_transfers()
        params = transfer.Params
        args = settings['theory']['camb']['extra_args']
        if (params.Accuracy.AccuracyBoost != args['AccuracyBoost']
                or params.Transfer.k_per_logint != args['k_per_logint']
                or params.Transfer.kmax < args['kmax']
                or not np.isclose(params.N_eff, args['nnu'], rtol=0, atol=1e-12)
                or params.NonLinearModel.halofit_version != args['halofit_version']):
            raise ValueError(f'Instantiated CAMB settings differ: boost={params.Accuracy.AccuracyBoost}, k_per_logint={params.Transfer.k_per_logint}, kmax={params.Transfer.kmax}, N_eff={params.N_eff}, halofit={params.NonLinearModel.halofit_version}; requested={args}')
        precision = np.asarray(precision_reader()).copy()
        mask = np.asarray(native.get_mask()).copy()
        vector = np.asarray(native.compute_data_vector_masked()).copy()
        if (precision.shape != (len(vector), len(vector)) or mask.shape != vector.shape
                or not np.isfinite(precision).all() or not np.isfinite(vector).all()):
            raise ValueError('Instantiated precision, mask or vector shape is invalid')
        readback = {'likelihood': {name: getattr(likelihood, name)
                     for name in settings['likelihood'][key] if name not in
                     ('params', 'type', 'stop_at_error', 'version')},
                    'camb': args, 'threads': threads,
                    'native_early_exit': list(native.get_nonlimber_tolerance()),
                    'precision_shape': list(precision.shape),
                    'precision_sha256': hashlib.sha256(precision.tobytes()).hexdigest(),
                    'mask_sha256': hashlib.sha256(mask.tobytes()).hexdigest(),
                    'native_control_readback': 'likelihood attributes; native getter for early exit only'}
        return model, likelihood, precision, mask, readback
    except Exception:
        model.close()
        raise


def preflight(probe, ladder, precision_reader, native, mpi_comm=None):
    directory, info, center, prior = configuration(probe)
    records = {}
    reference_precision = None
    reference_mask = None
    for stage, settings in stage_configurations(info, ladder):
        built = collective_call(lambda: instantiate(settings, center, precision_reader, native), mpi_comm)
        model, likelihood, precision, mask, readback = built
        try:
            if reference_precision is None:
                reference_precision, reference_mask = precision, mask
            else:
                def compare_layout():
                    np.testing.assert_array_equal(precision, reference_precision)
                    np.testing.assert_array_equal(mask, reference_mask)
                collective_call(compare_layout, mpi_comm)
            records[stage] = readback
        finally:
            model.close()
    return records


def run(probe, output, ladder, derivative_provider, precision_reader, native, mpi_comm=None):
    from cobaya.yaml import yaml_dump
    from shared_test_units.fisher import (
        compute_matter_emulator_fisher, _fom_accuracy_table, _read_fom_target_shifts,
        sample_matter_emulator_fisher,
    )

    directory, info, center, prior = configuration(probe)
    output = Path(output).resolve()
    if not output.is_relative_to(PROJECT / 'chains'):
        raise ValueError('Fisher output must stay below the project chains directory')
    rank = 0 if mpi_comm is None else mpi_comm.Get_rank()
    def setup():
        output.mkdir(parents=True, exist_ok=False)
        (output / 'source.yaml').write_text(yaml_dump(info))
    collective_call(setup, mpi_comm, root_only=True)
    readbacks = preflight(probe, ladder, precision_reader, native, mpi_comm)
    collective_call(lambda: (output / 'preflight.json').write_text(json.dumps(readbacks, indent=2) + '\n'),
                    mpi_comm, root_only=True)
    cuts = {}
    if probe == '3x2pt':
        for index, bias in enumerate(BIAS_CENTER, 1):
            cuts[f'amplitude_cut_LSST_B1_{index}'] = ('As_1e9', f'LSST_B1_{index}', 2.1, bias, 8.)
    key = next(iter(info['likelihood']))
    rows = []
    stage_settings = stage_configurations(info, ladder)
    for index, (stage, settings) in enumerate(stage_settings):
        certified = stage == 'certified_accuracy'
        if certified:
            def screen_gate():
                table, failed = _fom_accuracy_table(rows, dict((item[0], item[0]) for item in stage_settings), .01)
                (output / 'fisher/fom_accuracy.tsv').write_text(table)
                if failed:
                    raise ValueError('The selected-column Fisher convergence gate failed')
            collective_call(screen_gate, mpi_comm, root_only=True)
        model, likelihood, precision, mask, readback = collective_call(
            lambda: instantiate(settings, center, precision_reader, native), mpi_comm)
        def compare_readback():
            if readback['precision_sha256'] != readbacks[stage]['precision_sha256'] or readback['mask_sha256'] != readbacks[stage]['mask_sha256']:
                raise ValueError('The Fisher precision or mask changed after preflight')
        collective_call(compare_readback, mpi_comm)
        destination = output / 'fisher'
        if index:
            destination /= stage
        try:
            steps = {'LSST_DZ_S5': .0002}
            if certified and probe == 'shear':
                steps.update(H0=.15, omegam=.00075)
            compute_matter_emulator_fisher(
                model=model, likelihood=likelihood, center=center, precision=precision,
                params=model.info()['params'], output=destination, steps=steps,
                derivative_provider=derivative_provider, amplitude_bias_cuts=cuts, mpi_comm=mpi_comm,
                sample=False, noise_screen=True, single_step=not certified,
                noise_reference=output / 'fisher' if index and not certified else None,
            )
            def save_stage():
                if tuple(native.get_nonlimber_tolerance()) != (0., 0.):
                    raise ValueError('A derivative changed the zero early-exit tolerances')
                (destination / 'numerical_settings.txt').write_text(yaml_dump(model.info()))
                if not certified:
                    options = settings['likelihood'][key]
                    args = settings['theory']['camb']['extra_args']
                    shifts = _read_fom_target_shifts(destination) if index else None
                    rows.append((stage, (options['accuracyboost'], options['integration_accuracy'],
                                         options['nonlimber_accuracyboost'], args['AccuracyBoost'],
                                         args['k_per_logint']), shifts,
                                 str((destination / 'numerical_settings.txt').relative_to(output))))
            collective_call(save_stage, mpi_comm, root_only=True)
        finally:
            model.close()
    def finalize():
        destination = output / 'fisher/certified_accuracy'
        with np.load(destination / 'fisher.npz') as record:
            names = record['names'].tolist()
            checks = full_step_checks(record)
            if any(not np.isfinite(row['relative_step_change']) or abs(row['relative_step_change']) >= .01 for row in checks):
                (destination / 'full_step_checks.json').write_text(json.dumps(checks, indent=2) + '\n')
                raise ValueError('The certified full Fisher fails h/h2 stability')
            (destination / 'full_step_checks.json').write_text(json.dumps(checks, indent=2) + '\n')
            np.savetxt(output / 'fisher.txt', record['fisher_fine'], header=' '.join(names), fmt='%.17g')
            full_center = record['center'].tolist()
        samples = sample_matter_emulator_fisher(destination)
        np.savetxt(output / 'bounded_covariance.txt', samples['covariance'], header=' '.join(names), fmt='%.17g')
        metadata = {'quality': 'converged', 'quality_method': 'selected-column accuracy screen and full certified-stage h/h2 stability',
                    'certified_stage': 'certified_accuracy', 'sampled_matrix': 'fisher/certified_accuracy/fisher.npz:fisher_fine',
                    'names': names, 'center': full_center, 'sampling_valid': True,
                    'approximation': 'local Fisher forecast, not posterior',
                    'derivative_noise': 'fisher/certified_accuracy/noise_half_h.txt'}
        for key_name, path in [('benchmark', directory / 'benchmark.yaml'),
                               ('mcmc', PROJECT / f'mcmc/EXAMPLE_MCMC{3 if probe == "shear" else 4}.yaml'),
                               ('fisher', output / 'fisher.txt'), ('covariance', output / 'bounded_covariance.txt'),
                               ('convergence', output / 'fisher/fom_accuracy.tsv')]:
            metadata[key_name + '_sha256'] = hashlib.sha256(path.read_bytes()).hexdigest()
        metadata['mcmc_support_sha256'] = mcmc_support_hash(probe)
        metadata['prior_sha256'] = hashlib.sha256(json.dumps({'params': info['params'], 'prior': info['prior']}, sort_keys=True).encode()).hexdigest()
        metadata['settings_sha256'] = hashlib.sha256(yaml_dump(stage_settings[-1][1]).encode()).hexdigest()
        metadata['certification_artifacts'] = {}
        for relative in certification_paths():
            metadata['certification_artifacts'][relative] = hashlib.sha256((output / relative).read_bytes()).hexdigest()
        check_certification(output, metadata)
        (output / 'reference.json').write_text(json.dumps(metadata, indent=2) + '\n')
    collective_call(finalize, mpi_comm, root_only=True)

# The 25 focused points: FOCUSED_INNER inside the joint 68% Fisher region
# and FOCUSED_SHELL between the joint 68% and 95% regions. A plain draw
# inside 95% would put about 68/95 of the points, roughly 18, inside 68%.
FOCUSED_INNER = 13
FOCUSED_SHELL = 12
INNER_PROBABILITY = 0.68
OUTER_PROBABILITY = 0.95


def draw_focused_rows(center, root, prior_values, seed, max_proposals=1000000):
    """Draw the focused points around the Fisher center, inner and shell groups.

    Arguments:
      center = (n,) Fisher center, in the Fisher name order.
      root = (n, n) Cholesky factor L of the bounded Fisher covariance.
      prior_values = function(row) returning the prior log densities of a
                     row in the Fisher name order (nonfinite = outside).
      seed = seed of the numpy generator of the Gaussian proposals.
      max_proposals = largest number of proposals before giving up.

    Returns:
      dict with 'rows' (accepted rows, in acceptance order), 'proposal_indices',
      'proposals' (number of proposals used), 'rejected' (counts per reason),
      'inner_limit' and 'joint_95_limit' (chi2 radii of the two regions).

    Each proposal is row = center + L g, with g a standard normal vector, so
    r2 = g.g is its chi2 distance from the center. A proposal joins the
    inner group when r2 <= inner_limit and that group still has room, the
    shell group when inner_limit < r2 <= joint_95_limit and that group still
    has room; every other proposal is rejected with its reason counted.
    """
    from scipy.stats import chi2
    dimension = len(center)
    inner_limit = float(chi2.ppf(INNER_PROBABILITY, dimension))
    outer_limit = float(chi2.ppf(OUTER_PROBABILITY, dimension))
    generator = np.random.default_rng(seed)
    rows = []
    proposal_indices = []
    inner = 0
    shell = 0
    rejected = {'joint_95': 0, 'prior': 0, 'duplicate': 0, 'group_full': 0}
    for proposal in range(max_proposals):
        if FOCUSED_INNER == inner and FOCUSED_SHELL == shell:
            break
        gaussian = generator.normal(size=dimension)
        radius2 = float(gaussian @ gaussian)
        if radius2 > outer_limit:
            rejected['joint_95'] += 1
            continue
        is_inner = radius2 <= inner_limit
        if (is_inner and FOCUSED_INNER == inner) or (not is_inner and FOCUSED_SHELL == shell):
            rejected['group_full'] += 1
            continue
        row = np.asarray(center) + root @ gaussian
        if not np.isfinite(row).all() or not np.isfinite(prior_values(row)).all():
            rejected['prior'] += 1
            continue
        duplicate = False
        for previous in rows:
            if np.array_equal(row, previous):
                duplicate = True
        if duplicate:
            rejected['duplicate'] += 1
            continue
        rows.append(row)
        proposal_indices.append(proposal)
        if is_inner:
            inner += 1
        else:
            shell += 1
    if FOCUSED_INNER != inner or FOCUSED_SHELL != shell:
        raise ValueError('Could not draw the inner and shell focused points in the MCMC prior')
    # proposals used: up to and including the last accepted one
    return {'rows': rows, 'proposal_indices': proposal_indices,
            'proposals': proposal_indices[-1] + 1,
            'rejected': rejected, 'inner_limit': inner_limit, 'joint_95_limit': outer_limit}


def bank(probe, reference, output):
    from scipy.stats import chi2
    from shared_test_units.common import draw_nmodels_prior_rows
    from mpi4py import MPI

    if MPI.COMM_WORLD.Get_size() != 1:
        raise ValueError('Generate one certified Fisher bank in a single process')

    directory, info, center, prior = configuration(probe)
    reference = Path(reference)
    metadata = check_certification(reference)
    digest = hashlib.sha256((directory / 'benchmark.yaml').read_bytes()).hexdigest()
    if (metadata['quality'] != 'converged' or not metadata['sampling_valid']
            or metadata['benchmark_sha256'] != digest):
        raise ValueError('The bank requires a converged Fisher matching the exact benchmark')
    if metadata['mcmc_support_sha256'] != mcmc_support_hash(probe):
        raise ValueError('The matched Fisher used different MCMC priors or physical settings')
    for key, filename in [('fisher_sha256', 'fisher.txt'), ('covariance_sha256', 'bounded_covariance.txt')]:
        if metadata[key] != hashlib.sha256((reference / filename).read_bytes()).hexdigest():
            raise ValueError(f'The certified Fisher file changed: {filename}')
    gate = reference / 'fisher/fom_accuracy.tsv'
    if hashlib.sha256(gate.read_bytes()).hexdigest() != metadata['convergence_sha256']:
        raise ValueError('Fisher convergence record does not match certification')
    names = metadata['names']
    if set(names) != set(prior.params) or metadata['center'] != [center[n] for n in names]:
        raise ValueError('Fisher names or center differ from the full MCMC prior')
    covariance = np.loadtxt(reference / 'bounded_covariance.txt')
    if covariance.shape != (len(names), len(names)) or not np.isfinite(covariance).all():
        raise ValueError('Invalid covariance shape or nonfinite covariance')
    root = np.linalg.cholesky(covariance)
    seed = 314159 if probe == 'shear' else 271828
    indices = [names.index(n) for n in prior.params]

    def prior_values(row):
        # prior log densities of a row given in the Fisher name order
        return prior.logps(row[indices])

    drawn = draw_focused_rows(metadata['center'], root, prior_values, seed)
    accepted = drawn['rows']
    from cobaya.yaml import yaml_load_file
    current = yaml_load_file(str(PROJECT / f'mcmc/EXAMPLE_MCMC{3 if probe == "shear" else 4}.yaml'))
    actual = {'params': current['params'], 'prior': current.get('prior', {})}
    broad_names, broad = draw_nmodels_prior_rows(actual, n_models=25, seed=seed + 10000)
    broad = broad[:, [broad_names.index(n) for n in names]]
    if len(np.unique(broad, axis=0)) != 25:
        raise ValueError('Broad bank contains duplicate rows')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for filename, rows in [('focused_25_joint.txt', accepted), ('prior_25.txt', broad)]:
        np.savetxt(output / filename, rows, header=' '.join(names), fmt='%.17g')
    provenance = {'seed': seed, 'broad_seed': seed + 10000,
                  'proposal_indices': drawn['proposal_indices'],
                  'proposals': drawn['proposals'], 'rejected': drawn['rejected'],
                  'inner_limit': drawn['inner_limit'], 'inner_count': FOCUSED_INNER,
                  'shell_count': FOCUSED_SHELL, 'joint_95_limit': drawn['joint_95_limit'],
                  'benchmark_sha256': digest, 'focused_rows': np.asarray(accepted).tolist(),
                  'reference_sha256': hashlib.sha256((reference / 'reference.json').read_bytes()).hexdigest(),
                  'covariance_sha256': hashlib.sha256((reference / 'bounded_covariance.txt').read_bytes()).hexdigest()}
    metadata['bank_metadata'] = provenance
    (output / 'reference.json').write_text(json.dumps(metadata, indent=2) + '\n')
    for filename in certification_paths():
        target = output / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.resolve() != (reference / filename).resolve():
            target.write_bytes((reference / filename).read_bytes())
    check_certification(output)
    (output / 'bank_provenance.json').write_text(json.dumps(provenance, indent=2) + '\n')
