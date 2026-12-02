# Warning: the data-vector emulator was trained on CAMB takahashi halofit
# vectors; the project's CAMB and EMUL2 examples and synthetic data use
# mead2020, so chains are not comparable to them at accuracy-test precision.
import warnings
import os
from sklearn.exceptions import InconsistentVersionWarning
warnings.filterwarnings("ignore", category=InconsistentVersionWarning)
warnings.filterwarnings(
    "ignore",
    message=".*column is deprecated.*",
    module=r"sacc\.sacc"
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=r".*invalid value encountered*"
)
warnings.filterwarnings(
    "ignore",
    category=RuntimeWarning,
    message=r".*overflow encountered*"
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*Function not smooth or differentiabl*"
)
warnings.filterwarnings(
    "ignore",
    category=UserWarning,
    message=r".*Hartlap correction*"
)
import functools, iminuit, copy, argparse, random, time 
import emcee, itertools
import numpy as np
from cobaya.yaml import yaml_load
from cobaya.model import get_model
from getdist import IniFile
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
parser = argparse.ArgumentParser(prog='EXAMPLE_EMUL_SCAN1')
parser.add_argument("--nstw",
                    dest="nstw",
                    help="Number of likelihood evaluations per temperature per walker",
                    type=int,
                    nargs='?',
                    const=1,
                    default=200)
parser.add_argument("--root",
                    dest="root",
                    help="Name of the Output File",
                    nargs='?',
                    const=1,
                    default="./projects/example/")
parser.add_argument("--outroot",
                    dest="outroot",
                    help="Name of the Output File",
                    nargs='?',
                    const=1,
                    default="test.dat")
parser.add_argument(
    "--profile",
    metavar="NAME",
    default="ns",
    help="Name of the sampled parameter to scan (default: ns)",
)
args, unknown = parser.parse_known_args()
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
yaml_string=r"""
likelihood:
  lsst_y1.cosmic_shear:
    # path: the folder with this project's data (the .dataset file and the files it names)
    path: ./external_modules/data/lsst_y1
    # data_file: the .dataset file naming the data vector, covariance, n(z) files and mask
    # (705 non-masked elements; EE2 delta chi^2 ~ 11.8)
    data_file: lsst_y1_M1_GGL0.05.dataset

    # numerical accuracy
    # accuracyboost: the global CosmoLike accuracy knob. It multiplies the density of
    # CosmoLike's internal tables (redshift, wavenumber and multipole grids, and the
    # radial grid of the non-Limber C_ell) and the k_max asked of CAMB
    # (kmax_boltzmann x accuracyboost); above 1 it also tightens the non-Limber
    # early-exit tolerances. Larger = more accurate, slower. The quadrature node counts
    # are set separately (integration_accuracy)
    accuracyboost: 1.0
    # the options below are used only when use_emulator: 0 or 2
    # internal_accuracyboost: resolution of CFAST-PT, the C code that computes the
    # one-loop power spectra (TATT intrinsic alignments, nonlinear galaxy bias): it
    # multiplies the FFTLog k grid of its convolutions. accuracyboost sets the density
    # of the output table CosmoLike interpolates and multiplies this grid too.
    # Larger = finer convolutions, slower
    internal_accuracyboost: 1.0
    # nonlimber_accuracyboost: density of the radial (comoving-distance) grid on which
    # the exact (non-Limber) C_ell sample the galaxy kernels before the FFTLog
    # transform, on top of accuracyboost (which multiplies it too). Thin lens bins, or
    # an n(z) that ends between grid points, need a finer grid. It does not change the
    # Limber C_ell or the P(k, z) tables;
    # used only when adopt_limber_gg: 0 or adopt_limber_gs: 0
    nonlimber_accuracyboost: 1.0
    # nonlimber_zmax: upper redshift of that radial grid (core default and minimum 4.0).
    # Every lens and source kernel must end below it: a grid that stops inside a kernel
    # truncates its non-Limber C_ell
    # 4.5 in this project keeps the grid end above every kernel (4.0 -> 4.5 moves the
    # fiducial 3x2pt vector by delta chi2 = 5.7e-6);
    # used only when adopt_limber_gg: 0 or adopt_limber_gs: 0
    nonlimber_zmax: 4.5
    # pk_z_refinement: how finely CosmoLike samples P(k, z) in redshift. CAMB (or the
    # emulator) returns P(k, z) at a few redshifts (140 for CAMB), joined by a smooth
    # cubic spline. Once per cosmology, CosmoLike evaluates that spline on its own,
    # denser z grid; inside every integral it then interpolates linearly between those
    # grid points (fast, with an error that shrinks as the grid gets denser).
    # accuracyboost sets the grid density and pk_z_refinement multiplies it by an
    # integer; the CAMB or emulator run itself does not change. Fourier-space C_ell feel
    # the linear-interpolation error most: roman_fourier uses 2, real-space projects 1
    pk_z_refinement: 1
    # nonlimber_tolerance_gg: when galaxy clustering switches from the exact (non-Limber)
    # C_ell to the Limber approximation. The exact C_ell is costly, and at high ell it
    # approaches the cheap Limber one. For each lens bin, CosmoLike stops the exact
    # calculation at the first ell where the two differ by less than this fraction
    # (0.002 = 0.2%) and uses Limber above it. Smaller = more exact multipoles, slower;
    # accuracyboost above 1 tightens it (accuracyboost 2 gives a third). 0 = never switch,
    # the Fisher setting: a switch point that moves with the parameters would put a jump
    # in the derivatives
    # No early exit in this project: across the example priors the exit errs by up to
    # delta chi2 = 20, almost all in gamma_t (tests/data_vector/README.md);
    # used only when adopt_limber_gg: 0
    nonlimber_tolerance_gg: 0.0
    # nonlimber_tolerance_gs: the same switch for galaxy-galaxy lensing (0.01 = 1%)
    # No early exit in this project (see nonlimber_tolerance_gg);
    # used only when adopt_limber_gs: 0
    nonlimber_tolerance_gs: 0.0
    # lmax_nonlimber: the multipole where galaxy clustering and galaxy-galaxy lensing
    # switch from the exact (non-Limber, FKEM) C_ell to the Limber approximation (core
    # default 150): exact below it, Limber above, where Limber is accurate.
    # Larger = more exact multipoles, slower
    # This project caps at 200: across the example priors cap 150 errs by up to
    # delta chi2 = 2.4, mostly in gamma_t (tests/data_vector/README.md);
    # used only when adopt_limber_gg: 0 or adopt_limber_gs: 0
    lmax_nonlimber: 200
    # integration_accuracy: how many quadrature nodes the line-of-sight integrals use.
    # Each C_ell is an integral over comoving distance, computed as a weighted sum of the
    # integrand at fixed Gauss-Legendre nodes. This integer is a level on a ladder of
    # base node counts; every probe uses the same level, on its own ladder (cosmic
    # shear: 0 -> 96, 1 -> 128, 2 -> 256, 3 -> 512, ...; galaxy-galaxy lensing: 0 -> 64,
    # then the same). More nodes = more accurate, slower. accuracyboost, the global
    # knob for CosmoLike's tables, does not change these node counts
    integration_accuracy: 0

    # per-probe integration multipliers (used on every route)
    # A probe's node count is its ladder count times its own multiplier, rounded up:
    #   nodes = base(integration_accuracy) x integration_accuracy_<probe>
    # integration_accuracy refines every probe at once; a multiplier refines one probe
    # alone (integration_accuracy_gs: 2.0 at level 0 gives galaxy-galaxy lensing 128
    # nodes and leaves the other probes unchanged). 1.0 = the ladder count
    # integration_accuracy_ss: the multiplier for cosmic shear
    integration_accuracy_ss: 1.0
    # integration_accuracy_gs: the same multiplier for galaxy-galaxy lensing
    integration_accuracy_gs: 1.0
    # integration_accuracy_gg: the same multiplier for galaxy clustering
    integration_accuracy_gg: 1.0

    # Limber and non-Limber choices
    # the options below are used only when use_emulator: 0 or 2
    # adopt_limber_gs: galaxy-galaxy lensing: 1 = Limber at every multipole,
    # 0 = non-Limber below lmax_nonlimber
    adopt_limber_gs: 0
    # adopt_limber_gg: galaxy clustering: 0 = non-Limber below lmax_nonlimber,
    # 1 = Limber at every multipole
    adopt_limber_gg: 0
    # nonlimber_lowrank_gg: method of the non-Limber galaxy clustering: 0 = FKEM (default),
    # 1 = low-rank. FKEM computes the exact (non-Limber) C_ell with the linear P(k) only
    # and adds the nonlinear part in the Limber approximation. For a thin lens bin that
    # Limber part stays inaccurate up to high ell. The low-rank method keeps the full
    # nonlinear galaxy power in the exact calculation: an SVD writes sqrt(P_g(k, z)) as
    # a short sum of terms, each a function of k times a function of z, and FFTLog
    # projects each term. It matters only for thin bins (width dz << 0.2); for broader
    # bins FKEM is accurate and cheaper; used only when adopt_limber_gg: 0
    nonlimber_lowrank_gg: 0
    # nonlimber_lowrank_rank: number of SVD terms kept per lens bin (1-16; more = more
    # exact, slower)
    # Measured on the frozen 3x2pt fiducial (gg-block delta^T C^-1 delta against rank
    # 16): 1.2e-2 (rank 1), 1.6e-5 (2), 4.8e-10 (4), 4.1e-14 (8); five ranks keep the
    # truncation below 1e-10; used only when nonlimber_lowrank_gg: 1
    nonlimber_lowrank_rank: 5
    # nonlimber_lowrank_lmax: ell below which the low-rank method computes the exact C_ell
    # (Limber above it); used only when nonlimber_lowrank_gg: 1
    nonlimber_lowrank_lmax: 150

    # table limits
    # the options below are used only when use_emulator: 0 or 2
    # lmax: highest multipole of CosmoLike's C_l tables. The real-space correlation
    # functions are Legendre sums of the C_l up to this multipole; the smallest angles
    # need the largest lmax
    lmax: 50000
    # kmax_boltzmann: largest wavenumber [1/Mpc] of the P(k, z) asked of CAMB (or the
    # emulator), times accuracyboost; CosmoLike extrapolates P(k) above it. It raises
    # the camb block's kmax when larger
    kmax_boltzmann: 5.0
    # growth_k: wavenumber [1/Mpc] at which the growth factor is read, as
    # D(z)/D(0) = sqrt(P_lin(z, k)/P_lin(0, k)). With massive neutrinos and dark-energy
    # perturbations the growth depends slightly on k; 0.05/Mpc is a sub-horizon scale,
    # the one the users of D(z) (IA amplitudes, one-loop terms, halo model) describe
    growth_k: 0.05

    # theory route and run options
    # use_emulator: theory route: 0 = Boltzmann code, 1 = data-vector emulators,
    # 2 = hybrid (emulated background and P(k), CosmoLike projections)
    use_emulator: 1
    # debug: CosmoLike log level debug instead of info
    debug: False
    # the options below are used only when use_emulator: 0 or 2
    # non_linear_emul: nonlinear P(k) on the Boltzmann route: 1 = EuclidEmulator2,
    # 2 = halofit (the camb block's halofit_version)
    non_linear_emul: 2
    # external_nz_modeling: who holds the redshift distributions n(z). 0 = CosmoLike reads
    # the n(z) files once and keeps them fixed for the whole run. 1 = Python keeps them
    # and resends them to CosmoLike at every evaluation, so they can change with nuisance
    # parameters. This is what PCA (principal-component) n(z) models need: each bin's n(z)
    # is the mean shape plus a few modes, n_i(z) = nbar_i(z) + sum_j u_j U_ij(z), whose
    # amplitudes u_j are sampled with the cosmology, so the full n(z) shape varies, not
    # only its mean (de Souza et al. 2026, arXiv:2602.09230, for Roman). Costs a little time
    # per evaluation; leave 0 when the n(z) is fixed or moves only by shifts
    external_nz_modeling: 0

    # intrinsic alignments
    # the options below are used only when use_emulator: 0 or 2
    # IA_redshift_evolution: 0 = no IA (amplitudes zero), 1 = the luminosity-function NLA
    # amplitude (IA_NLA_LF), 2 = one amplitude per source bin, 3 = a power law in (1+z)
    IA_redshift_evolution: 3
    # IA_model: 0 = NLA, 1 = TATT
    IA_model: 0
    # IA_code: 0 = CFAST-PT (default), 1 = FAST-PT (accuracy tests only);
    # used only when IA_model: 1
    IA_code: 0

    # baryonic feedback
    # use_baryon_pca: marginalize baryonic feedback over the amplitudes of principal
    # components added to the data vector (read from the .dataset's baryon_pca_file);
    # used only when create_baryon_pca: False and external_baryon_suppression: False
    use_baryon_pca: False
    # the options below are used only when use_emulator: 0 or 2
    # add_baryons_on_dv: contaminate the matter power with the hydro simulation named
    # by which_bsims_add_on_dv;
    # used only when create_baryon_pca: False and external_baryon_suppression: False
    add_baryons_on_dv: False
    # which_bsims_add_on_dv: the hydro-simulation scenario add_baryons_on_dv applies;
    # used only when add_baryons_on_dv: True
    which_bsims_add_on_dv: "antilles-2"
    # create_baryon_pca: this run computes the baryon PCs from baryon_pca_select_sims
    # and writes them to filename_baryon_pca
    create_baryon_pca: False
    # baryon_pca_select_sims: the simulation scenarios the PCs are built from;
    # used only when create_baryon_pca: True
    baryon_pca_select_sims: "antilles-2-99/antilles-101-378/antilles-380-400"
    # filename_baryon_pca: where create_baryon_pca writes the PCs;
    # used only when create_baryon_pca: True
    filename_baryon_pca: "./projects/lsst_y1/chains/pca.txt"
    # external_baryon_suppression: the bfmt theory block supplies the suppression S(k, z)
    # of the nonlinear power (excludes use_baryon_pca and add_baryons_on_dv);
    # used only when create_baryon_pca: False
    external_baryon_suppression: False

    # diagnostics
    # print_datavector: write the theory data vector to print_datavector_file at
    # every evaluation
    print_datavector: False
    # print_datavector_file: where the data vector is written;
    # used only when print_datavector: True
    print_datavector_file: "./projects/lsst_y1/chains/example1_lsst_y1_theory_emul.modelvector"

params:
  As_1e9:
    prior:
      min: 0.5
      max: 5
    ref:
      dist: norm
      loc: 2.1
      scale: 0.65
    proposal: 0.4
    latex: 10^9 A_\mathrm{s}
    drop: true
    renames: A
  ns:
    prior:
      min: 0.87
      max: 1.07
    ref:
      dist: norm
      loc: 0.96605
      scale: 0.01
    proposal: 0.01
    latex: n_\mathrm{s}
  H0:
    prior:
      min: 55
      max: 91
    ref:
      dist: norm
      loc: 67.32
      scale: 5
    proposal: 3
    latex: H_0
  omegab:
    prior:
      min: 0.03
      max: 0.07
    ref:
      dist: norm
      loc: 0.0495
      scale: 0.004
    proposal: 0.004
    latex: \Omega_\mathrm{b}
    drop: true
  omegam:
    prior:
      min: 0.2
      max: 0.5
    ref:
      dist: norm
      loc: 0.316
      scale: 0.02
    proposal: 0.02
    latex: \Omega_\mathrm{m}
    drop: true
  mnu:
    value: 0.06
  omegabh2:
    value: 'lambda omegab, H0: omegab*(H0/100)**2'
    latex: \Omega_\mathrm{b} h^2
  omegach2:
    value: 'lambda omegam, omegab, mnu, H0: (omegam-omegab)*(H0/100)**2-(mnu*(3.046/3)**0.75)/94.0708'
    latex: \Omega_\mathrm{c} h^2
  logA:
    value: 'lambda As_1e9: np.log(10*As_1e9)'
  LSST_BARYON_Q1:
    value: 0.0
    latex: Q1_\mathrm{LSST}^1
  LSST_BARYON_Q2:
    value: 0.0
    latex: Q2_\mathrm{LSST}^2
  # WL photo-z errors
  LSST_DZ_S1:
    prior:
      dist: norm
      loc: 0.0414632
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0414632
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^1
  LSST_DZ_S2:
    prior:
      dist: norm
      loc: 0.00147332
      scale: 0.002
    ref:
      dist: norm
      loc: 0.00147332
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^2
  LSST_DZ_S3:
    prior:
      dist: norm
      loc: 0.0237035
      scale: 0.002
    ref:
      dist: norm
      loc: 0.0237035
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^3
  LSST_DZ_S4:
    prior:
      dist: norm
      loc: -0.0773436
      scale: 0.002
    ref:
      dist: norm
      loc: -0.0773436
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^4
  LSST_DZ_S5:
    prior:
      dist: norm
      loc: -8.67127e-05
      scale: 0.002
    ref:
      dist: norm
      loc: -8.67127e-05
      scale: 0.002
    proposal: 0.002
    latex: \Delta z_\mathrm{s,LSST}^5
  # Intrinsic alignment
  LSST_A1_1:
    prior:
      min: -5
      max:  5
    ref:
      dist: norm
      loc: 0.7
      scale: 0.5
    proposal: 0.5
    latex: A_\mathrm{1-IA,LSST}^1
  LSST_A1_2:
    prior:
      min: -5
      max:  5
    ref:
      dist: norm
      loc: -1.7
      scale: 0.5
    proposal: 0.5
  # Shear calibration parameters
  LSST_M1:
    prior:
      dist: norm
      loc: 0.0191832
      scale: 0.005
    ref:
      dist: norm
      loc: 0.0191832
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^1
  LSST_M2:
    prior:
      dist: norm
      loc: -0.0431752
      scale: 0.005
    ref:
      dist: norm
      loc: -0.0431752
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^2
  LSST_M3:
    prior:
      dist: norm
      loc: -0.034961
      scale: 0.005
    ref:
      dist: norm
      loc: -0.034961
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^3
  LSST_M4:
    prior:
      dist: norm
      loc: -0.0158096
      scale: 0.005
    ref:
      dist: norm
      loc: -0.0158096
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^4
  LSST_M5:
    prior:
      dist: norm
      loc: -0.0158096
      scale: 0.005
    ref:
      dist: norm
      loc: -0.0158096
      scale: 0.005
    proposal: 0.005
    latex: m_\mathrm{LSST}^5

theory:
  # emul_cosmic_shear: neural emulator of the cosmic-shear data vector (use_emulator: 1)
  emul_cosmic_shear:
    path: ./cobaya/cobaya/theories/
    stop_at_error: True
    extra_args:
      # device: the torch device ("cpu"; "cuda" only when asked for and available)
      device: 'cuda'
      file:  ['projects/lsst_y1/emulators/lcdm_nla_halofit_cosmic_shear_trf/transformer.emul']
      extra: ['projects/lsst_y1/emulators/lcdm_nla_halofit_cosmic_shear_trf/transformer.h5']
      ord:   [['logA','ns','H0','omegabh2','omegach2',
               'LSST_DZ_S1','LSST_DZ_S2','LSST_DZ_S3','LSST_DZ_S4','LSST_DZ_S5',
               'LSST_A1_1','LSST_A1_2']]
      extrapar: [{'MLA': 'TRF', 'INT_DIM_RES': 256,
                  'INT_DIM_TRF': 1024, 'NC_TRF': 32, 'OUTPUT_DIM': 780}]
"""
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
model = get_model(yaml_load(yaml_string))

# Use Cobaya's sampled order to locate this parameter in the optimizer vectors.
names = list(model.parameterization.sampled_params())
if args.profile not in names:
    sampled_names = ", ".join(names)
    parser.error(
        f"--profile {args.profile!r} must name a sampled parameter. "
        f"Choose from: {sampled_names}"
    )
index = names.index(args.profile)

def chi2(p):
    p = [float(v) for v in p.values()] if isinstance(p, dict) else p
    point = dict(zip(model.parameterization.sampled_params(), p))
    res1 = model.logprior(point,make_finite=False)
    if np.isinf(res1):
      return 1e20
    res2 = model.loglike(point,
                         make_finite=True,
                         cached=False,
                         return_derived=False)
    return -2.0*(res1+res2)
def chi2v2(p):
    p = [float(v) for v in p.values()] if isinstance(p, dict) else p
    point = dict(zip(model.parameterization.sampled_params(), p))
    logposterior = model.logposterior(point, as_dict=True)
    chi2likes=-2*np.array(list(logposterior["loglikes"].values()))
    chi2prior=-2*np.atleast_1d(model.logprior(point,make_finite=False))
    return np.concatenate((chi2likes, chi2prior))
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
def min_chi2(x0,
             cov, 
             fixed=-1, 
             maxfeval=3000, 
             nwalkers=5):

    def mychi2(params, *args):
        z, fixed, T = args
        params = np.array(params, dtype='float64')
        if fixed > -1:
            params = np.insert(params, fixed, z)
        return chi2(p=params)/T
    if fixed > -1:
        z      = x0[fixed]
        x0     = np.delete(x0, (fixed))
        args = (z, fixed, 1.0)
        cov = np.delete(cov, (fixed), axis=0)
        cov = np.delete(cov, (fixed), axis=1)
    else:
        args = (0.0, -2.0, 1.0)

    def log_prior(params):
        return 1.0
    
    def logprob(params, *args):
        lp = log_prior(params)
        if not np.isfinite(lp):
            return -np.inf
        else:
            return -0.5*mychi2(params, *args) + lp
    
    class GaussianStep:
       def __init__(self, stepsize=0.2):
           self.cov = stepsize*cov
       def __call__(self, x):
           return np.random.multivariate_normal(x, self.cov, size=1)
    
    ndim        = int(x0.shape[0])
    nwalkers    = int(nwalkers)
    nstw        = int(nstw)
    temperature = np.array([1.0, 0.25, 0.1, 0.005, 0.001], dtype='float64')
    ntemp       = len(temperature)
    stepsz      = temperature/2.0

    partial_samples = [x0]
    partial = [mychi2(x0, *args)]

    for i in range(len(temperature)):
        x = [] # Initial point
        for j in range(nwalkers):
            x.append(GaussianStep(stepsize=stepsz[i])(x0)[0,:])
        sampler = emcee.EnsembleSampler(nwalkers, 
                                        ndim, 
                                        logprob, 
                                        args=(args[0], args[1], temperature[i]),
                                        moves=[(emcee.moves.DEMove(), 0.8),
                                               (emcee.moves.DESnookerMove(), 0.2)]) 
        sampler.run_mcmc(np.array(x, dtype='float64'), 
                         nstw, 
                         skip_initial_state_check=True)
        samples = sampler.get_chain(flat=True, discard=0)
        j = np.argmin(-1.0*np.array(sampler.get_log_prob(flat=True)))
        partial_samples.append(samples[j])
        partial.append(mychi2(samples[j], *args))
        x0 = copy.deepcopy(samples[j])
        sampler.reset()  
    # min chi2 from the entire emcee runs
    j = np.argmin(np.array(partial))
    result = [partial_samples[j], partial[j]]
    return result
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
def prf(x0, nstw, cov, nwalkers, fixed=-1):
    res =  min_chi2(x0=np.array(x0, dtype='float64'), 
                    cov=cov, 
                    fixed=fixed,
                    nstw=nstw, 
                    nwalkers=nwalkers)
    return res
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
from cobaya.theories.emultheta.emultheta2 import emultheta
etheta = emultheta(extra_args={ 
    'device': "cuda",
    'file': ['external_modules/data/emultrf/CMB_TRF/emul_lcdm_thetaH0_GP.joblib'],
    'extra':['external_modules/data/emultrf/CMB_TRF/extra_lcdm_thetaH0.npy'],
    'ord':  [['omegabh2','omegach2','thetastar']],
    'extrapar': [{'MLA' : "GP"}]})
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
from mpi4py import MPI
from mpi4py.futures import MPIPoolExecutor

if __name__ == '__main__':
    # 1st: Set the parameter range ---------------------------------------------
    executor = MPIPoolExecutor()
    comm = MPI.COMM_WORLD
    numpts = comm.Get_size()

    bounds = model.prior.bounds(confidence=0.999999)              # Cobaya call
    start  = np.zeros(model.prior.d(), dtype='float64')
    stop   = np.zeros(model.prior.d(), dtype='float64')
    for i in range(model.prior.d()):
      start[i] = bounds[i][0]
      stop[i]  = bounds[i][1]
    param = np.linspace(start = start[index], 
                        stop  = stop[index], 
                        num   = numpts)
    
    # 2nd: Print to the terminal -----------------------------------------------
    nstw = args.nstw
    maxfeval = nstw*ntemp*nwalkers
    print(f"maxfeval={maxfeval}, " 
          f"nstw (evals/Temp/walkers)={nstw}, "
          f"param={names[index]}")
    print(f"profile param values = {param}")
        
    # 3rd: Set the array that will hold the final result -----------------------
    (x0, results) = model.get_valid_point(max_tries=1000, 
                                          ignore_fixed_ref=False,
                                          logposterior_as_dict=True)
    xf = np.tile(x0, (numpts, 1))
    xf[:,index] = param
    
    # 4th: Run the profile -----------------------------------------------------
    dim      = model.prior.d()    
    nwalkers = 3*dim
    ntemp    = 5
    maxevals = int(maxfeval/(ntemp*nwalkers))
    cov = model.prior.covmat(ignore_external=False) # cov from prior
    res = np.array(list(executor.map(functools.partial(prf, 
                                                       fixed=index,
                                                       nstw=nstw, 
                                                       nwalkers=nwalkers,
                                                       cov=cov), xf)),dtype="object")
    xf = np.array([np.insert(row,index,p) for row, p in zip(res[:,0], param)], dtype='float64')
    chi2res = np.array(res[:,1], dtype='float64')
    
    #6th: Append derived parameters --------------------------------------------
    tmp = [
        etheta.calculate({
            'thetastar': row[2],
            'omegabh2':  row[3],
            'omegach2':  row[4],
            'omegamh2':  row[3] + row[4] + (0.06*(3.046/3)**0.75)/94.0708
        })
        for row in xf
      ]
    xf = np.column_stack((xf, 
                          np.array([d['H0'] for d in tmp], dtype='float64'), 
                          np.array([d['omegam'] for d in tmp], dtype='float64'),
                          np.array([chi2v2(d) for d in xf], dtype='float64')))
    
    #7th: Save output file -----------------------------------------------------   
    hd = [names[index], "chi2"]+['H0', 'omegam']
    hd = hd + list(model.info()['likelihood'].keys()) + ["prior"]
    os.makedirs(os.path.dirname(f"{args.root}chains/"),exist_ok=True)
    np.savetxt(f"{args.root}chains/{args.outroot}.{names[index]}.txt",
               np.concatenate([np.c_[param, chi2res], xf],axis=1),
               fmt="%.6e",
               header=f"maxfeval={maxfeval}, param={names[index]}\n"+' '.join(hd),
               comments="# ")
    # MPI Shutdown -------------------------------------------------------------
    executor.shutdown()
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------