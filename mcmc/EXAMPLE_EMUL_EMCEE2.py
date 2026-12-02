"""Samples the CMB + BAO + SN + LSST-Y1 shear posterior with emcee (emulated theory).

The likelihoods are Planck 2018 CMB (high-l TTTEEE, low-l TT and EE),
DESI DR2 BAO, DES-Y5 supernovae and LSST-Y1 cosmic shear. Emulators
replace every Boltzmann-code product: theta* (emultheta), the drag-epoch
sound horizon (emulrdrag), the CMB spectra (emulcmb), the BAO and SN
distances (emulbaosn) and the 780 xi_+ and xi_- entries of the
cosmic-shear data vector (emul_cosmic_shear).

In these examples the cosmolike likelihood runs with use_emulator: 1:
it adds only the shear calibration, the point masses and the mask to the
emulated data vector (likelihood/_cosmolike_prototype_base.py). The
complete Cobaya configuration is the yaml_string below. Every chi2 in
this script is -2 (log prior + log likelihood), the -2 log posterior.

emcee is an ensemble sampler: a set of walkers (3 per sampled
parameter, or one per MPI process when there are more processes) moves
through parameter space, and each proposed move is built from the
positions of other walkers (differential-evolution moves, 80%, and
snooker moves, 20%). The walkers start at points drawn from the
reference distributions of the yaml. After the run, the first 5
autocorrelation times are discarded as burn-in and the chain is
thinned by half the shortest autocorrelation time.

Run from the Cocoa/ folder with Cocoa activated (start_cocoa.sh), under
MPI, for example (the project README lists the full commands):

    mpirun -n 5 python ./projects/lsst_y1/mcmc/EXAMPLE_EMUL_EMCEE2.py --maxfeval 1000000 \\
        --root ./projects/lsst_y1/ --outroot EXAMPLE_EMUL_EMCEE2

Options: --maxfeval = total likelihood evaluations, shared among the
walkers; --root = folder whose chains/ subfolder receives the output;
--outroot = output name; --progress = show emcee's progress bar.
Output in <root>chains/, in getdist's format: <outroot>.1.txt (weight,
log posterior, parameters, chi2*), <outroot>.ranges (prior bounds),
<outroot>.paramnames, <outroot>.covmat (the chain covariance), and the
emcee checkpoint <outroot>.h5.

Warning: the data-vector emulator was trained on CAMB takahashi halofit
vectors; the project's CAMB and EMUL2 examples and synthetic data use
mead2020, so chains are not comparable to them at accuracy-test precision.
"""
import warnings
import os
from sklearn.exceptions import InconsistentVersionWarning
# Silence warnings that are expected here, so the sampler output stays
# readable: a scikit-learn version mismatch when the pickled emulator
# models load, a deprecation message of the sacc package, numpy
# invalid-value and overflow warnings at points far from the emulator
# training range (their chi2 becomes 1e20 below), and known UserWarnings
# matched by their message text.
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
from emcee.autocorr import AutocorrError
from cobaya.yaml import yaml_load
from cobaya.model import get_model
from getdist import IniFile
from getdist import loadMCSamples
from schwimmbad import MPIPool
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
parser = argparse.ArgumentParser(prog='EXAMPLE_EMUL_EMCEE')

parser.add_argument("--maxfeval",
                    dest="maxfeval",
                    help="Minimizer: maximum number of likelihood evaluations",
                    type=int,
                    nargs='?',
                    const=1,
                    default=5000)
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
parser.add_argument("--progress",
                    dest="progress",
                    help="Show Emcee Progress",
                    nargs='?',
                    type=bool,
                    default=False)
# parse_known_args (unlike parse_args) ignores options it does not define,
# such as those an MPI launcher adds, instead of stopping
args, unknown = parser.parse_known_args()
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# yaml_string = the complete Cobaya configuration: likelihoods, sampled and
# derived parameters with their priors, and the emulator theory blocks
# (file = the trained network, extra = its normalization data, ord = the
# order of the network inputs, extrapar = the network architecture). The
# lines starting with # inside the string are YAML comments.
yaml_string=r"""
likelihood:
  planck_2018_highl_plik.TTTEEE:
    path: ./external_modules/
    clik_file: plc_3.0/hi_l/plik/plik_rd12_HM_v22b_TTTEEE_33_396.clik
  planck_2018_lowl.TT:
    path: ./external_modules
  # choose only one low ell EE likelihood
  #planck_2018_lowl.EE:
  #  path: ./external_modules
  planck_2018_lowl.EE_sroll2: null
  #planck_2020_lollipop.lowlE:
  #  data_folder: planck/lollipop
  bao.desi_dr2.desi_bao_all:
    path: ./external_modules/data/
  sn.desy5:
    path: ./external_modules/data/sn_data
  lsst_y1.cosmic_shear:
    # path: the folder with this project's data (the .dataset file and the files it names)
    path: ./external_modules/data/lsst_y1
    # data_file: the .dataset file naming the data vector, covariance, n(z) files and mask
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
    print_datavector_file: "./projects/lsst_y1/chains/theory.modelvector"
  # top hat on the derived Omega_m (sampled here through omegach2,
  # omegabh2 and theta): log-likelihood 0 at 0.2 <= omegam <= 0.5 and
  # -inf outside, the box the omegam prior sets in the other examples
  omegam_cap:
    external: "lambda _self: 0.0 if 0.2 <= _self.provider.get_param('omegam') <= 0.5 else -np.inf"
    requires: {omegam: null}

params:
  logA:
    prior:
      min: 1.61
      max: 3.91
    ref:
      dist: norm
      loc: 3.0448
      scale: 0.05
    proposal: 0.05
    latex: \log(10^{10} A_\mathrm{s})
  ns:
    prior:
      min: 0.92
      max: 1.05
    ref:
      dist: norm
      loc: 0.96605
      scale: 0.005
    proposal: 0.005
    latex: n_\mathrm{s}
  thetastar:
    prior:
      min: 1
      max: 1.2
    ref:
      dist: norm
      loc: 1.04109
      scale: 0.0004
    proposal: 0.0002
    latex: 100\theta_\mathrm{*}
    renames: theta
  omegabh2:
    prior:
      min: 0.01
      max: 0.04
    ref:
      dist: norm
      loc: 0.022383
      scale: 0.005
    proposal: 0.005
    latex: \Omega_\mathrm{b} h^2
  omegach2:
    prior:
      min: 0.06
      max: 0.2
    ref:
      dist: norm
      loc: 0.12011
      scale: 0.03
    proposal: 0.03
    latex: \Omega_\mathrm{c} h^2
  tau:
    prior:
      min: 0.04
      max: 0.1
    ref:
      dist: norm
      loc: 0.055
      scale: 0.006
    proposal: 0.003
    latex: \tau_\mathrm{reio}
  As:
    derived: 'lambda logA: 1e-10*np.exp(logA)'
    latex: A_\mathrm{s}
  A:
    derived: 'lambda As: 1e9*As'
    latex: 10^9 A_\mathrm{s}
  mnu:
    value: 0.06
  w0pwa:
    value: -1.0
    latex: w_{0,\mathrm{DE}}+w_{a,\mathrm{DE}}
    drop: true
  w:
    value: -1.0
    latex: w_{0,\mathrm{DE}}
  wa:
    value: 'lambda w0pwa, w: w0pwa - w'
    derived: false
    latex: w_{a,\mathrm{DE}}
  H0:
    derived: true
    latex: H_0
  omegamh2:
    derived: true
    value: 'lambda omegach2, omegabh2, mnu: omegach2+omegabh2+(mnu*(3.046/3)**0.75)/94.0708'
    latex: \Omega_\mathrm{m} h^2
  omegam:
    derived: true
    latex: \Omega_\mathrm{m}
  rdrag:
    derived: true
    latex: r_\mathrm{drag}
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
  # emultheta: Gaussian-process emulator that converts the sampled 100theta_* into H0
  emultheta:
    path: ./cobaya/cobaya/theories/
    provides: ['H0', 'omegam']
    extra_args:
      # device: the torch device ("cpu"; "cuda" only when asked for and available)
      device: "cpu"
      file: ['external_modules/data/emultrf/CMB_TRF/emul_lcdm_thetaH0_GP.joblib']
      extra: ['external_modules/data/emultrf/CMB_TRF/extra_lcdm_thetaH0.npy']
      ord: [['omegabh2','omegach2','thetastar']]
      extrapar: [{'MLA' : "GP"}]
  # emulrdrag: Gaussian-process emulator of the sound horizon at the drag epoch r_drag
  emulrdrag:
    path: ./cobaya/cobaya/theories/
    provides: ['rdrag']
    extra_args:
      file: ['external_modules/data/emultrf/BAO_SN_RES/emul_lcdm_rdrag_GP.joblib']
      extra: ['external_modules/data/emultrf/BAO_SN_RES/extra_lcdm_rdrag.npy']
      ord: [['omegabh2','omegach2']]
  # emulcmb: neural emulators of the CMB TT, TE and EE spectra
  emulcmb:
    path: ./cobaya/cobaya/theories/
    extra_args:
      # This version of the emul was not trained with CosmoRec
      # eval: which spectra the emulator returns, in the order TT, TE, EE, PHIPHI
      eval: [True, True, True, False]
      # device: the torch device ("cpu"; "cuda" only when asked for and available)
      device: "cuda"
      ord: [['omegabh2','omegach2','H0','tau','ns','logA','mnu','w','wa'],
            ['omegabh2','omegach2','H0','tau','ns','logA','mnu','w','wa'],
            ['omegabh2','omegach2','H0','tau','ns','logA','mnu','w','wa'],
            None]
      file: ['external_modules/data/emultrf/CMB_TRF/emul_lcdm_CMBTT_CNN.pt',
             'external_modules/data/emultrf/CMB_TRF/emul_lcdm_CMBTE_CNN.pt',
             'external_modules/data/emultrf/CMB_TRF/emul_lcdm_CMBEE_CNN.pt',
             None]
      extra: ['external_modules/data/emultrf/CMB_TRF/extra_lcdm_CMBTT_CNN.npy',
              'external_modules/data/emultrf/CMB_TRF/extra_lcdm_CMBTE_CNN.npy',
              'external_modules/data/emultrf/CMB_TRF/extra_lcdm_CMBEE_CNN.npy',
              None]
      extrapar: [{'ellmax' : 5000, 'MLA': 'CNN', 'INTDIM': 4, 'INTCNN': 5120},
                 {'ellmax' : 5000, 'MLA': 'CNN', 'INTDIM': 4, 'INTCNN': 5120},
                 {'ellmax' : 5000, 'MLA': 'CNN', 'INTDIM': 4, 'INTCNN': 5120},
                 None]
  # emulbaosn: neural emulators of the background expansion (distances and H(z))
  emulbaosn:
    path: ./cobaya/cobaya/theories/
    stop_at_error: True
    extra_args:
      # device: the torch device ("cpu"; "cuda" only when asked for and available)
      device: "cuda"
      file:  [None, 'external_modules/data/emultrf/BAO_SN_RES/emul_lcdm_H.pt']
      extra: [None, 'external_modules/data/emultrf/BAO_SN_RES/extra_lcdm_H.npy']
      ord: [None, ['omegam','H0']]
      extrapar: [{'MLA': 'INT', 'ZMIN' : 0.0001, 'ZMAX' : 3, 'NZ' : 600},
                 {'MLA': 'ResMLP', 'offset' : 0.0, 'INTDIM' : 1, 'NLAYER' : 1,
                  'TMAT': 'external_modules/data/emultrf/BAO_SN_RES/PCA_lcdm_H.npy',
                  'ZLIN': 'external_modules/data/emultrf/BAO_SN_RES/z_lin_lcdm.npy'}]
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
# model = the Cobaya model of the configuration: model.logprior,
# model.loglike and model.logposterior evaluate one point
model = get_model(yaml_load(yaml_string))
def chi2(p):
    """Return -2 (log prior + log likelihood) at one parameter point.

    Arguments:
      p = sampled-parameter values in Cobaya's sampled order (a list or
          array), or a {name: value} dictionary.

    Returns:
      float; 1e20 when the prior or the likelihood is infinite or NaN
      (outside the prior, or an evaluation that failed), so samplers and
      minimizers treat the point as forbidden.

    Raises:
      ValueError when a parameter value is infinite or NaN.
    """
    p = [float(v) for v in p.values()] if isinstance(p, dict) else p
    if np.any(np.isinf(p)) or  np.any(np.isnan(p)):
      raise ValueError(f"At least one parameter value was infinite (CoCoa) param = {p}")
    point = dict(zip(model.parameterization.sampled_params(), p))
    res1 = model.logprior(point, make_finite=False)
    if np.isinf(res1) or  np.any(np.isnan(res1)):
      return 1.e20
    res2 = model.loglike(point,
                         make_finite=False,
                         cached=False,
                         return_derived=False)
    if np.isinf(res2) or  np.any(np.isnan(res2)):
      return 1e20
    return -2.0*(res1+res2)
def chi2v2(p):
    """Return the -2 log posterior split into its parts at one point.

    Arguments:
      p = sampled-parameter values, as in chi2.

    Returns:
      1D array: -2 log likelihood of each likelihood of the model, in the
      order of the yaml likelihood block, followed by -2 log prior.
    """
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
def chain(x0,
          ndim,
          nwalkers,
          cov,
          names,
          maxfeval=3000, 
          pool=None,
          checkpoint=None):  
    """Run emcee and return the thinned, burned-in chain.

    Arguments:
      x0       = starting points [nwalkers, ndim].
      ndim     = number of sampled parameters.
      nwalkers = number of walkers.
      cov      = parameter covariance (not used by the moves here).
      names    = sampled-parameter names.
      maxfeval = steps per walker.
      pool     = MPI pool that evaluates the walkers, or None.
      checkpoint = HDF5 file where emcee stores the chain as it runs.

    Returns:
      [rows, tau]: rows [n, ndim + 3] = weight 1, log posterior, the
      parameters and chi2 = -2 log posterior; tau = the integrated
      autocorrelation time of each parameter, in steps.
    """
  
    def logprob(params, *args):
        """Return the log probability -chi2/2 emcee samples (-inf if forbidden)."""
        res = chi2(params)
        if (res > 1.e19 or np.isinf(res) or  np.isnan(res)):
          return -np.inf
        else:
          return -0.5*res

    backend = emcee.backends.HDFBackend(checkpoint)

    sampler = emcee.EnsembleSampler(nwalkers=nwalkers, 
                                    ndim=ndim, 
                                    log_prob_fn=logprob, 
                                    parameter_names=names,
                                    moves=[(emcee.moves.DEMove(), 0.8),
                                           (emcee.moves.DESnookerMove(), 0.2)],
                                    pool=pool,
                                    backend=backend)
    sampler.run_mcmc(x0, 
                     maxfeval, 
                     skip_initial_state_check=True, 
                     progress=args.progress)
    
    tau = sampler.get_autocorr_time(quiet=True, has_walkers=True)
    print(f"Partial Result: tau = {tau}, nwalkers={nwalkers}")

    burn_in = int(5*np.max(tau))
    thin    = int(0.5*np.min(tau))
    xf      = sampler.get_chain(flat=True, discard=burn_in, thin=thin)
    lnpf    = sampler.get_log_prob(flat=True, discard=burn_in, thin=thin)
    weights = np.ones((len(xf),1), dtype='float64')
    local_chi2 = -2*lnpf
    
    return [np.concatenate([weights,
                           lnpf[:,None], 
                           xf, 
                           local_chi2[:,None]], axis=1), 
            tau]

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# The block below runs only when this file is executed as a script.
# MPIPool (schwimmbad) makes MPI rank 0 the master, which runs the block;
# every other rank waits in pool.wait(), evaluating the walkers the master
# sends, until the master closes the pool, and then exits.
if __name__ == '__main__':
    with MPIPool() as pool:
        if not pool.is_master():
            pool.wait()
            sys.exit(0)
        
        # dim = number of sampled parameters; bounds = the 99.9999% prior
        # ranges; nwalkers = 3 per parameter, at least one per MPI process;
        # maxevals = steps per walker
        dim      = model.prior.d()                                      # Cobaya call
        bounds   = model.prior.bounds(confidence=0.999999)              # Cobaya call
        names    = list(model.parameterization.sampled_params().keys()) # Cobaya Call
        nwalkers = max(3*dim,pool.comm.Get_size())
        maxevals = int(args.maxfeval/(nwalkers))
        print(f"\n\n\n"
              f"maxfeval={args.maxfeval}, "
              f"nwalkers={nwalkers}, "
              f"maxfeval per walker = {maxevals}"
              f"\n\n\n")
        # get initial points: one draw per walker from the yaml ref -----------
        x0 = [] # Initial point x0
        for j in range(nwalkers):
          (tmp_x0, tmp) = model.get_valid_point(max_tries=10000, 
                                                ignore_fixed_ref=False,
                                                logposterior_as_dict=True)
          x0.append(tmp_x0[0:dim])
        x0 = np.array(x0, dtype='float64')
        
        # get the covariance of the prior -------------------------------------
        cov = model.prior.covmat(ignore_external=True) # cov from prior
        
        # the emcee checkpoint: an HDF5 file that stores the chain as it runs
        checkpoint = f"{args.root}chains/{args.outroot}.h5"

        # run the chains (chain() returns [rows, autocorrelation times]) ------
        res = chain(x0=np.array(x0, dtype='float64'),
                    ndim=dim,
                    nwalkers=nwalkers,
                    cov=cov, 
                    names=names,
                    maxfeval=maxevals,
                    pool=pool,
                    checkpoint=checkpoint)

        # save the chain in getdist's text format: <outroot>.1.txt -----------
        os.makedirs(os.path.dirname(f"{args.root}chains/"),exist_ok=True)
        hd=f"nwalkers={nwalkers}, maxfeval={args.maxfeval}, max tau={res[1]}\n"
        np.savetxt(f"{args.root}chains/{args.outroot}.1.txt",
                   res[0],
                   fmt="%.7e",
                   header=hd + ' '.join(names),
                   comments="# ")
        # save the .ranges file (prior bounds, read by getdist) --------------
        hd = ["weights","lnp"] + names + ["chi2*"]
        rows = [(str(n),float(l),float(h)) for n,l,h in zip(names, bounds[:,0], bounds[:,1])]
        with open(f"{args.root}chains/{args.outroot}.ranges", "w") as f: 
          f.write(f"# {' '.join(hd)}\n")
          f.writelines(f"{n} {l:.5e} {h:.5e}\n" for n, l, h in rows)

        # save the .paramnames file (name and LaTeX label per column) --------
        param_info = model.info()['params']
        latex  = [param_info[x]['latex'] for x in names]
        names.append("chi2*")
        latex.append("\\chi^2")
        np.savetxt(f"{args.root}chains/{args.outroot}.paramnames", 
                   np.column_stack((names,latex)),
                   fmt="%s")
    
        # save the chain covariance (.covmat), read back with getdist --------
        samples = loadMCSamples(f"{args.root}chains/{args.outroot}",
                                settings={'ignore_rows': u'0.0'})
        np.savetxt(f"{args.root}chains/{args.outroot}.covmat",
                   np.array(samples.cov(), dtype='float64'),
                   fmt="%.5e",
                   header=' '.join(names),
                   comments="# ")
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------