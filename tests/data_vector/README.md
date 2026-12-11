# Data-vector and likelihood tests

# Table of contents

1. [Overview of the tests](#the_tests)
2. [Running the tests](#run_tests)
3. [Numerical accuracy in ΛCDM](#numerical_accuracy)
4. [Numerical accuracy in w0waCDM](#numerical_accuracy_w0wa)
5. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
6. [FoM convergence](#fom-convergence)
7. [Frozen regression and likelihood checks](#frozen_regression)
8. [The sector-ladder cache check](#cache_ladder)
9. [Setting sequences](#setting_sequences)
10. [The photo-z convention checks](#photoz_conventions)
11. [Baryonic feedback checks](#baryon_checks)
12. [Frozen emulator checks](#advisory_checks)
13. [Scale-cut diagnostics](#scale_cut_diagnostics)
14. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
15. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
16. [The EE2 modification tests](#ee2_tests)
17. [Appendix](#appendix)

# Overview of the tests <a name="the_tests"></a>

These tests recommend the numerical settings to use with this project
(the section
[Summary of recommended settings](#recommended_settings)
lists them), and they also look for bugs. They fall into four groups:

- **Numerical accuracy.** The numerical settings are accurate enough for
  the data vector in three regions of parameter space:
  - the fiducial point;
  - the focused points: Gaussian draws from the covariance of a Fisher
    forecast, 13 inside the joint 68% region and 12 between the 68% and
    95% contours, the region where the MCMC walkers concentrate their
    inference; a draw is kept only when it respects the analysis prior
    and the emulator box (the parameter range in which the emulators
    were trained);
  - the broad points, which cover the whole prior.
- **Emulators.** The hybrid emulator pipeline, called EMUL2, is compared
  with CAMB. The pipeline is hybrid because it emulates only the CAMB
  part: neural-network emulators replace CAMB, while CosmoLike still
  computes the projections.
- **Bugs.** For example:
  - the LSST Y1 likelihood reads its inputs correctly;
  - a change of a parameter or a setting updates the prediction;
  - the C version of FAST-PT (CFASTPT) agrees with the original Python
    code;
  - a prediction stays the same when the same point is evaluated again
    after other cosmologies, which a race condition or leftover state
    would change.
- **Sensitivity to physics choices.** The tests measure how much the
  likelihood changes between sensible choices of physics, such as
  HMCode2020 and EuclidEmulator2 for the nonlinear matter power spectrum.
  These comparisons report the differences; they do not require
  agreement within the numerical tolerance.

Each test file groups related calculations; the appendix section
[FAQ: What does each test file do?](#test_files) describes each file.

Most checks pass or fail. A failed check shows as FAILED in pytest,
with the condition it broke and the measured value. The end-to-end run
records the failure, goes on with the other tests, and skips every step
that would write a yaml or a record from the failed result. A few
checks, the accuracy and emulator comparisons, are advisory: they
report their distances and never fail.

Run times in this guide are measured after one warm-up evaluation,
which fills the caches, so they leave out one-time setup. They come
from one machine and only indicate the cost; no check selects a
setting by a time measured during its run, and only the
affordable-upgrade rule of the w0wa scan reads the committed timing
records (the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy)).

Many checks are shared: the same test code runs in several CosmoLike
projects, and only the project's examples, data and settings change. The
CosmoLike core README explains how each shared check works, in its
section [The shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks).
This guide records what LSST Y1 runs and what it measured.

## Test input and output <a name="test_io"></a>

The tests do not read the example yamls at the project root, but
baseline copies of those examples in `tests/baseline_yamls/`, which only
developers change, so every result in this folder can be reproduced
from the yaml that produced it. Each test record lists every setting it
used, and a report lists every setting in which a user's example differs
from its baseline copy. The checks use the CAMB settings of the
baseline copies of the examples (the MCMC settings) unless a section
says otherwise; the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline) lists them.

A test run writes only into its own folder under `chains/`, which the
repository does not track, so it never changes a file of the project.
After the run, a user can apply its recommended settings to the project
yamls, and a developer can publish its records into `tests/`; the
appendix section [FAQ: What happens after a cluster run?](#hpc_details) gives both
commands.

A user can also run the checks on their own examples. The pytest option
`--yamls FOLDER` makes the checks that load an example while they run,
such as the hybrid-emulator checks of `test_emul2.py`, read another
folder with the same layout; with `--yamls projects/lsst_y1`, they test the
user's own examples. The frozen-snapshot checks keep the baseline
copies. Likewise, `test_w0wa_accuracy.py --validate-production`
checks that the baseline copies of the w0wa MCMC examples use the
selected settings, and `--yaml PATH` checks a user's example instead.

## Test snapshots <a name="test_snapshots"></a>

The tests compare their results with a saved snapshot of the project,
kept in `tests/frozen/`. It holds the frozen configurations, each a
complete Cobaya configuration with its evaluation point; the data they
read (data vectors, covariance, redshift distributions, masks, and the
generated TATT and feedback vectors); the reference $`\chi^2`$ of
every configuration and variant; and the refined vectors of the
points of the section
[Limited N-random-models check in ΛCDM](#nmodels_check). The appendix section
[FAQ: What does this project's snapshot hold?](#frozen_copy) lists the
files. Throughout this guide, "native" refers to the CosmoLike C
library, as opposed to CAMB and the Python wrappers.

Many checks read the snapshot (the diagram below). The basic regression
checks of `test_examples.py` use three of its configurations, each one
fixed parameter point with the likelihood and settings of a baseline
example: cosmic shear (`EXAMPLE_EVALUATE1.yaml`), 3×2pt
(`EXAMPLE_EVALUATE2.yaml`) and 2×2pt (the same 3×2pt example, evaluated
with the 2×2pt likelihood). Each of these configurations has four
tests: the frozen-reference check and the race check, each run with the
two intrinsic-alignment models, NLA (nonlinear alignment) and TATT
(tidal alignment and tidal torquing).

- The frozen-reference check computes $`\chi^2`$ at the frozen point and
  requires it to stay within 0.2 of the value saved in the snapshot, so
  a change of the code or of its inputs shows up.
- The race check evaluates the fiducial point after nine other
  cosmologies and requires the same $`\chi^2`$ as a fresh evaluation. A
  race condition is a bug in which several evaluations in a row corrupt
  a later result; the cause is leftover internal state or OpenMP threads
  that write to the same memory, and either shows up here.

The CosmoLike core README explains both checks in its section
[Frozen references and the race check](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen).
The TATT variants set these parameters:

    IA_model: 1
    LSST_A2_1: 0.05
    LSST_BTA_1: 0.05
    LSST_A2_2: -1.51541

The frozen data and reference values are the inputs of the regression
and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

## How accurate is accurate enough <a name="accuracy_rule"></a>

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, on the data rows that the scale-cut mask keeps. $`C`$ is
the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point.

This limit follows the model-validation rules of the DES Y3 methods
paper (Krause et al. 2021, [arXiv:2105.13548](https://arxiv.org/abs/2105.13548),
section "Model Validation"). There, a change of the model that moves the
data vector by $`\Delta\chi^2 < 0.2`$, without refitting, is
insignificant. A change with $`\Delta\chi^2 < 1`$ is not
negligible, but it is small enough that importance sampling of the
baseline chain measures its effect on the parameters. Numerical errors
are such a change, so the same limits apply to them.

These tests relax the rule in one way. The 0.2 limit holds at the
fiducial point and inside the 95% Fisher contour, where the MCMC
walkers concentrate. Far from that region, in the broad prior, the MCMC
setting may exceed it.

Keeping $`\Delta\chi^2 < 0.2`$ is much harder across the broad prior
than near the fiducial, for three reasons.
First, the broad points reach parameter values far from the fiducial (large
$`A_s`$, $`\Omega_m`$ or intrinsic-alignment amplitudes, for example),
where the signal is larger, while the covariance stays at its fiducial
value; a numerical error that is a fixed fraction of the signal then
gives a $`\Delta\chi^2`$ that grows with the square of the signal.
Second, at those values more of the signal also comes from small scales and high
multipoles, where the integration grids and the multipole range chosen
near the fiducial are least accurate.

Third, some parameter values make the integrals harder in ways
specific to the physics they switch on. Large intrinsic-alignment
parameters are one example. An alignment amplitude that grows steeply
with redshift can make the intrinsic-alignment terms of the
highest-redshift source bins much larger than the lensing signal, so a
small relative error in those integrals becomes a large
$`\Delta\chi^2`$.

The postprocessing settings, applied when the chain is
importance-sampled, are chosen to bring every broad point back below
0.2, and the tests check the result at every broad point. Importance
sampling has its own limit: it only reweights the points the chain
already holds, so it cannot correct a large shift of the posterior,
which would need points the chain never drew. The chain rarely visits
the far regions where the MCMC settings fail, so such a shift is not
expected; a user who is unsure can run the whole MCMC at the
postprocessing settings.

## Summary of recommended settings <a name="recommended_settings"></a>

Table 1 lists the settings that change between the MCMC and the
postprocessing runs, with one postprocessing column for ΛCDM chains and
one for w0waCDM chains; every other setting is the same in all columns,
as the baseline copies (`tests/baseline_yamls/`) state.

**Table 1.** Recommended MCMC and postprocessing settings. Post.
stands for postprocessing; the last three rows give the time of one
evaluation relative to the MCMC settings. The table concerns numerical
accuracy only: every column keeps the physics of the baseline copies
(HMCode2020 for the nonlinear matter power and $`N_{\rm eff}=3.046`$),
and the tests do not decide which physical prescription is better, for
example HMCode2020 or EuclidEmulator2; the section
[HMCode2020 and EuclidEmulator2](#halofit_ee2) reports how much that
choice changes the likelihood. Cosmic shear has no galaxy clustering,
so the non-Limber keys do not apply (n/a).

| Key | Shear, MCMC | Shear, ΛCDM post. | Shear, w0waCDM post. | 3×2pt, MCMC | 3×2pt, ΛCDM post. | 3×2pt, w0waCDM post. |
| --- | :---: | :---: | :---: | :---: | :---: | :---: |
| `accuracyboost` | 1 | 1 | 3 | 1 | 1 | 3 |
| `internal_accuracyboost` | 1 | 1 | 2 | 1 | 1 | 2 |
| `integration_accuracy_ss` | 1 | 4 | 4 | 1 | 4 | 4 |
| `lmax` | 50000 | 50000 | 200000 | 65000 | 65000 | 200000 |
| `lmax_nonlimber` | n/a | n/a | n/a | 225 | 225 | 400 |
| `nonlimber_tolerance_gg` | n/a | n/a | n/a | 0.001 | 0.0002 | 0 |
| `nonlimber_tolerance_gs` | n/a | n/a | n/a | 0.0002 | 0.0002 | 0 |
| `kmax_boltzmann` | 5 | 5 | 40 | 5 | 5 | 40 |
| CAMB `AccuracyBoost` | 1.05 | 1.05 | 2 | 1.05 | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 10 | 50 | 10 | 10 | 50 |
| CAMB `kmax` | 10 | 10 | 50 | 10 | 10 | 50 |
| CosmoLike time (× MCMC) | 1 | ≈ 1 | 4.7 | 1 | ≈ 1 | 4.8 |
| CAMB time (× MCMC) | 1 | 1 | 13 | 1 | 1 | 12 |
| CosmoLike + CAMB time (× MCMC) | 1 | ≈ 1 | 13 | 1 | ≈ 1 | 12 |

**The ΛCDM postprocessing columns.** Each key comes from the ΛCDM check
that chooses it: `integration_accuracy_ss` from the native integration
check (Table 2) and the clustering early exit from the non-Limber
transition test (Table 7). The cost diagnostic (Table 4) finds that at
the worst broad point the integration change alone brings
$`\Delta\chi^2`$ below 0.2, so the CAMB, k-range, `lmax` and
`accuracyboost` settings stay at their MCMC values, and the time stays
close to the MCMC time (Table 4). Each change passes in its own check;
the column as a whole is not scored as one setting.

**The w0waCDM postprocessing columns.** The CosmoLike keys come from
the native integration check in w0waCDM (Table 13); the CAMB keys and
`kmax_boltzmann` from the `high` candidate of the limited
N-random-models check in w0waCDM (Table 14). Scored as one setting at
the 25 broad w0wa points against the `finer` reference, the column
gives a largest $`\Delta\chi^2`$ of 0.11 (cosmic shear) and 0.0095
(3×2pt), with no point at or above 0.2; at the 25 focused points,
$`3.9\times10^{-6}`$ and $`2.9\times10^{-5}`$. The times come from the
same run (five OpenMP threads; CosmoLike as the ratio of the mean
times, CAMB and the total as the median of the per-point ratios). The
w0waCDM column is at least as strict, key by key, as the ΛCDM one, so
it also serves ΛCDM chains, at a higher cost.
[Producer](score_w0wa_table1_post.py) ·
[Cosmic shear record](w0wa_accuracy/shear/table1_postprocessing.txt) ·
[3×2pt record](w0wa_accuracy/3x2pt/table1_postprocessing.txt)

# Running the tests <a name="run_tests"></a>

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step :one:**: Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :three:**: Run the data-vector tests.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector
```

The pytest options do the following:

- `-s`: show the diagnostics that a check prints;
- `-v`: print the name and status of each test.

Step :three: runs every pytest test of this folder, including the long
accuracy checks: the native integration check, the N-random-models
check and the EMUL2 against CAMB comparison. The ΛCDM vs w0wa scoring
runs, the non-Limber settings scan and the FoM checks are standalone
commands that pytest does not collect; each section's running
subsection gives them. The end-to-end script
[run_end_to_end.sh](run_end_to_end.sh) runs both kinds in a fixed
order, except three scripts that are run by hand:

- `nonlimber_joint_refinement.py` (Tables 8 and 9), with the commands
  of the section [Running the non-Limber checks](#nonlimber_running);
- `nonlimber_boost_scan.py` (Table 12), with the commands of the same
  section;
- `score_w0wa_table1_post.py` (the w0waCDM columns of Table 1), with
  the commands at the top of the script.

The appendix section
[FAQ: How do I run the tests on a cluster?](#hpc_mpi_accuracy) submits it as one
SLURM job.

The standalone commands in this guide use the same setup. Some checks
run in a child process. The parent test checks the exit status and the
assertions. An error message printed by the C library does not by itself mean
that a check failed: the parent's exit-status and assertion checks
decide.

# Numerical accuracy in ΛCDM <a name="numerical_accuracy"></a>

The checks of this group measure the numerical accuracy of the
project's settings: each compares a prediction at candidate settings
with a much more accurate reference prediction and scores the
difference as $`\Delta\chi^2`$ (the section
[How accurate is accurate enough](#accuracy_rule)).

**How the checks build on one another**

1. Choose the MCMC and postprocessing settings of the line-of-sight
   integration, on the focused and broad points, in the section
   [Native integration accuracy in ΛCDM](#native_integration_accuracy).
2. Test the MCMC settings with every other setting raised at 75 points
   of 3×2pt in ΛCDM, and find the postprocessing CAMB, k-range, `lmax`
   and accuracy-boost settings at its worst broad point, in the
   section [Limited N-random-models check in ΛCDM](#nmodels_check).
3. Choose the non-Limber settings of galaxy clustering and
   galaxy–galaxy lensing in ΛCDM, in the section
   [The non-Limber checks in ΛCDM](#nonlimber_checks).

The section [Numerical accuracy in w0waCDM](#numerical_accuracy_w0wa)
repeats the integration and N-random-models checks with $`w_0`$ and
$`w_a`$ free.

## Native integration accuracy in ΛCDM <a name="native_integration_accuracy"></a>

Every angular power spectrum $`C_\ell`$ is an integral along the line
of sight, which the CosmoLike C library computes as a weighted sum at a
finite number of nodes. This section tests that integration: it compares
candidate integration settings with a much finer reference, at
integration level 7, and requires the MCMC setting to keep
$`\Delta\chi^2 < 0.2`$ at the [focused points](#the_tests). The
CosmoLike core README explains the shared mechanism in its section
[Accuracy checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy).

At each point, the check raises only the number of integration nodes.
It keeps CAMB, the input power, the physical parameters and the survey
precision fixed. The broad points guide the
settings for postprocessing (the section
[How accurate is accurate enough](#accuracy_rule)).

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2×2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. The configurations keep the frozen survey and
intrinsic-alignment inputs. They use the MCMC settings of the baseline copies, which the section
[Summary of recommended settings](#recommended_settings)
lists. The baseline copies state every option of the
likelihood class.

`integration_accuracy` sets the global integration level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance. Raising the level increases the number of
nodes in every radial integral, following a fixed ladder for each
observable (per panel; a lens bin of galaxy–galaxy lensing or
clustering has up to two panels):

    level L:                 0     1     2     3     4     5     6    >=7
    cosmic shear:           96   128   256   512  1024  2048  4096  8192
    galaxy-galaxy lensing:  64   128   256   512  1024  2048  4096  8192
    galaxy clustering:     128   256   512  1024  1024  2048  4096  8192

On top of the global level, three keys multiply the node count of a
single observable (Table 2). An observable X then integrates with

```math
N_X = \left\lceil N_L(X)\, f_X \right\rceil
```

nodes, where $`N_L(X)`$ is the ladder value at level
$`L`$ = `integration_accuracy` and $`f_X`$ is the multiplier of $`X`$
(`integration_accuracy_ss`, `integration_accuracy_gs` or
`integration_accuracy_gg`). For example, `integration_accuracy: 2`
with `integration_accuracy_gs: 4` gives galaxy–galaxy lensing
256 × 4 = 1024 nodes, while cosmic shear and clustering keep their
own multipliers.

**Table 2.** Integration settings of the native check and their
largest Δχ² for each likelihood. The MCMC setting must keep
$`\Delta\chi^2 < 0.2`$ at every focused point, and the postprocessing
setting at every broad point; both are scored against the reference.
The finer-reference column scores the reference against the finer
reference: the reference's own convergence. Scored against the finer
reference, the focused MCMC values agree with those shown (the focused
records print both distances). An empty cell: the column's setting is
the reference of that block, so the distance is not defined.
A dash: not in a record. The scan stops at the first candidate that
passes the focused points, so the postprocessing setting has no
focused-point value. The broad-point scan requires the reference to
agree with the finer reference at every point, but its record does not
yet print that distance.

| | MCMC | Postprocessing | Reference | Finer reference |
| --- | :---: | :---: | :---: | :---: |
| `integration_accuracy` | 0 | 0 | 7 | 7 |
| `integration_accuracy_ss` | 1 | 4 | 2 | 4 |
| `integration_accuracy_gs` | 1 | 1 | 2 | 4 |
| `integration_accuracy_gg` | 1 | 1 | 2 | 4 |
| **Largest Δχ², 25 focused points** | | | | |
| Cosmic shear, NLA | 1.5×10⁻³ | – | | 9.1×10⁻¹² |
| Cosmic shear, TATT | 1.7×10⁻³ | – | | 1.1×10⁻¹¹ |
| 3×2pt, NLA | 2.1×10⁻³ | – | | 1.2×10⁻¹¹ |
| 3×2pt, TATT | 2.2×10⁻³ | – | | 1.4×10⁻¹¹ |
| **Largest Δχ², 25 broad points** | | | | |
| Cosmic shear, NLA | 3.17 | 1.2×10⁻² | | – |
| Cosmic shear, TATT | 3.27 | 1.2×10⁻² | | – |
| 2×2pt, NLA | 1.2×10⁻³ | 1.2×10⁻³ | | – |
| 2×2pt, TATT | 1.2×10⁻³ | 1.2×10⁻³ | | – |
| 3×2pt, NLA | 4.51 | 1.4×10⁻² | | – |
| 3×2pt, TATT | 4.61 | 1.4×10⁻² | | – |

### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The standard accuracy comparison uses **25 focused and 25 broad
points per configuration**. Each draw varies the cosmology and the
nuisance parameters together. The points are drawn once, from a fixed
seed that the test saves, and every candidate integration setting is
evaluated at these same points, so a difference between two
candidates comes from the setting alone. The focused points select the
MCMC setting and the broad points the postprocessing setting.

**Figure 1.** The 25 focused and 25 broad points of the native check
in ΛCDM, in the cosmological parameters and the NLA alignment
parameters $`A_1^1`$ and $`A_1^2`$: cosmic shear in the lower triangle,
3×2pt in the upper triangle. Gray: the 68% and 95% regions of each
probe's ΛCDM Fisher forecast, from which the focused points are drawn.
Orange: the 3×2pt broad points, which every likelihood of the check
evaluates, so both triangles show the same broad points. Shaded: what
the prior excludes inside the axis ranges (here the cap
$`\Omega_b h^2 < 0.035`$); the 3×2pt amplitude-bias cut on
$`A_s b_i^2`$ is not drawn, because the biases are not panels here.
[Generator](plot_test_points.py)

<img src="figures/test_points.png" width="900" alt="LSST Y1: focused and broad test points over the Fisher 68% and 95% regions, cosmic shear below and 3x2pt above the diagonal">

For cosmic shear and 3×2pt, the focused points of each probe are the
25 saved in
[tests/fisher_reference/lcdm_forecast/focused_native_shear.npz](../fisher_reference/lcdm_forecast/focused_native_shear.npz)
(cosmic shear) and
[tests/fisher_reference/lcdm_forecast/focused_native_3x2pt.npz](../fisher_reference/lcdm_forecast/focused_native_3x2pt.npz)
(3×2pt). They are drawn, with a fixed seed, from the ΛCDM Fisher
forecast of the probe: the w0wa Fisher matrix with $`w_0 = -1`$ and
$`w_a = 0`$ held fixed, which keeps only the rows and columns of the
other parameters. Each row varies every sampled cosmological and
nuisance parameter together, so the correlations with the alignment
amplitudes, photo-z shifts, shear calibration and, for 3×2pt, lens
biases are kept.

TATT reuses the NLA draws of each
probe and fixes its three extra
coefficients at the TATT values of the section
[Test snapshots](#test_snapshots). The TATT evaluations
therefore test the TATT response on the NLA draws. Each record row
keeps its index in the Fisher sample.
[Shear NLA](figures/focused_shear_nla.txt) ·
[Shear TATT](figures/focused_shear_tatt.txt) ·
[3×2pt NLA](figures/focused_3x2pt_nla.txt) ·
[3×2pt TATT](figures/focused_3x2pt_tatt.txt) ·
[Cosmic shear focused selection](figures/focused_native_selection_shear.txt) ·
[3×2pt focused selection](figures/focused_native_selection_3x2pt.txt)

The broad points are the 25 rows of
[tests/fisher_reference/3x2pt/prior_25_joint.txt](../fisher_reference/3x2pt/prior_25_joint.txt),
the 3×2pt broad points of Figure 1. Each row is a draw from the
benchmark prior from a fixed sequence of seeds; a draw is kept only if
it passes the prior, the cap $`\Omega_b h^2 < 0.035`$, the emulator's
range and $`0.6 \le \sigma_8 \le 1`$
([draw record](../fisher_reference/3x2pt/joint_points.json)). Every
likelihood (cosmic shear, 2×2pt and 3×2pt, with NLA and with TATT) is
evaluated at these points and keeps only the parameters it samples.

Both halves of the check are evaluated with the example
configurations, which are ΛCDM: every point runs at $`w_0 = -1`$ and
$`w_a = 0`$. Points farther out, such as the largest
clustering amplitudes, are the subject of the
[N-random-models check](#nmodels_check).
[Selection record](figures/native_integration_selection.txt) ·
[Cosmic shear NLA](figures/native_integration_shear_nla.txt) ·
[Cosmic shear TATT](figures/native_integration_shear_tatt.txt) ·
[2×2pt NLA](figures/native_integration_2x2pt_nla.txt) ·
[2×2pt TATT](figures/native_integration_2x2pt_tatt.txt) ·
[3×2pt NLA](figures/native_integration_3x2pt_nla.txt) ·
[3×2pt TATT](figures/native_integration_3x2pt_tatt.txt)

### Finding the MCMC and postprocessing integration settings <a name="native_setting_scan"></a>

The scan goes through 20 candidate integration settings in a fixed
order, from the fewest Gauss–Legendre nodes (the cheapest) to the
most, with CAMB fixed. The MCMC setting is the first candidate with
$`\Delta\chi^2 < 0.2`$ at every focused point. The postprocessing
setting is the first eligible candidate with $`\Delta\chi^2 < 0.2`$
at every broad point of every likelihood; a candidate is eligible
when it also passes against the finer reference and no control lies
below the MCMC floor (the largest MCMC control of the tested
likelihoods).

The scan orders the candidates by the integration nodes they use,
counted with the node rule and ladder of the section
[Native integration accuracy in ΛCDM](#native_integration_accuracy), in two
groups: the galaxy nodes $`G = N_{\rm gs} + N_{\rm gg}`$
(galaxy–galaxy lensing plus clustering) and the shear nodes
$`S = N_{\rm ss}`$.

**Why galaxy nodes are compared first.** Cosmic shear reads the matter
power spectrum once per node and shares it across all its source bins,
while galaxy–galaxy lensing and clustering read it again inside each
lens bin, so a galaxy node costs several times more than a shear node.
The appendix section
[FAQ: Why do galaxy nodes cost more than shear nodes?](#node_cost) works this out
with the Limber sums the code evaluates.

The scan therefore sorts the candidates by G first and by S only when
G is equal; the level and the multipliers break the remaining ties.
The order depends only on the settings, never on a timing, so the
first candidate that passes is the one with the fewest nodes. The
ordered list starts at:

- level 0 with multipliers (1, 1, 1): G = 64 + 128 = 192, S = 96;
- level 0 with (2, 1, 1): G = 192, S = 192;
- level 0 with (4, 1, 1): G = 192, S = 384.

G is equal for the three candidates, so the shear nodes set their
order.

**Figure 2.** The 20 native settings: largest error at the 25 broad
points (upper panel) and change of the mean
CosmoLike time relative to level 7 with local multipliers of 2 (lower
panel). The candidates are drawn in the order the selection goes
through them, from the fewest Gauss–Legendre nodes to the most. The
gray band marks the setting selected for postprocessing.
[Selection record](figures/native_integration_selection.txt)

<img src="figures/native_integration_candidates.png" width="900" alt="LSST Y1: 20 native settings, worst broad-point errors, and runtime relative to level 7 with local multipliers of 2">

In the upper panel of Figure 2, a marker above the 0.2 line means that
at least one broad point fails, not that every point fails.

The section
[Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings](#accuracy_cost) tests the selected
settings together with the other numerical settings at one point of the
N-random-models check, the broad 3×2pt point with the largest MCMC
distance ($`A_1^1=-4.26`$, seed 175).
The focused tests support the faster MCMC settings, so a failure at
this far-out point does not require raising them.

### Per-observable multiplier test <a name="native_multiplier_test"></a>

**What it tests.** Each observable has its own multiplier,
`integration_accuracy_ss`, `_gs` or `_gg`, which scales its number of
integration nodes on top of the global level. This test checks the
wiring of those keys: that each one reaches the integral of its own
observable and no other, and that the code notices every change. A key
that changed the wrong part of the data vector, or a cache that kept an
old result, would pass every accuracy check.

**How.** The test takes the frozen 3×2pt configuration at its frozen
point, at integration level 0. The setter changes only the integration
rules, after Cobaya has supplied the power spectra, so every comparison
shares the same spectra, redshift distributions and parameters; only
the quadrature changes. It then checks that:

- raising one multiplier to 2 changes that observable's block of the
  data vector ($`\xi_\pm`$ for ss, $`\gamma_t`$ for gs, $`w(\theta)`$ for
  gg) and leaves every other block identical bit for bit;
- for gs and gg, which this project computes with the non-Limber FKEM
  method, the multiplier also reaches the two Limber integrals that FKEM
  uses as inputs;
- setting the multiplier back to 1 restores the first vector bit for
  bit, so no cache keeps the old result;
- setting `integration_accuracy_gs: 2` in the yaml and through the
  notebook setter `ci.init_accuracy_boost` gives the same vector bit for
  bit;
- a multiplier of 0, −1, nan or inf stops the run with an error that
  names the setting and says it must be finite and positive.

**Step :one:**: Run the test.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_projection_quadrature.py
```

### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). The timing comparison uses eight
OpenMP threads and one BLAS thread.

**Step :one:**: Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:**: Check the MCMC settings at the focused points of the
four combinations of probe and alignment model.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step :three:**: Compare the cost and accuracy of the MCMC and
postprocessing settings on the focused and broad point sets.

```bash
COCOA_NATIVE_COST_SEARCH=1 python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_accuracy.py -k test_native_cost_search
```

Each probe uses its first ten focused points. The reports
`cost_shear.txt` and `cost_3x2pt.txt` record the native likelihood
costs for NLA and TATT, in `projects/lsst_y1/chains/native_integration/`.

**Step :four:**: Measure the targeted tail errors and native costs.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py -k native_integration
```

The check writes one table per likelihood, `native_integration_selection.txt`
and `native_integration_candidates.png` to `projects/lsst_y1/chains/native_integration`.

**Step :five:**: Redraw Figure 2 from a saved selection table.

```bash
python projects/lsst_y1/tests/data_vector/generate_native_integration_figure.py \
  projects/lsst_y1/chains/native_integration
```

Without an argument, the script redraws the published Figure 2 from
`tests/data_vector/figures`.

## Limited N-random-models check in ΛCDM <a name="nmodels_check"></a>

The N-random-models check compares the MCMC prediction with a refined
prediction at 75 saved points, with every numerical setting raised
(Table 3). The check is limited in two ways:

- it runs on 3×2pt with NLA only: cosmic shear, 2×2pt and TATT have no
  N-random-models case;
- its refined prediction keeps the non-Limber settings at their MCMC
  values, so it does not test them; the section
  [The non-Limber checks in ΛCDM](#nonlimber_checks) does. The native check raised only the integration settings and
held CAMB and the other CosmoLike settings fixed; this check stress-tests
those non-integration settings as well.

At the broad points the MCMC integration settings already fail (the
section [Native integration accuracy in ΛCDM](#native_integration_accuracy)), so
broad points above 0.2 are expected; they are reported with their
distances, and the section
[Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings](#accuracy_cost) separates
the non-integration part at one of them. The
[focused points](#the_tests) must keep $`\Delta\chi^2 < 0.2`$. Every
setting changes at once, so the check cannot tell which setting caused
a discrepancy. The CosmoLike core README explains the shared mechanism
in its section
[The N-random-models check](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels).

**The settings it tests.** Table 3 lists the raised settings of the
refined prediction; every one changes at once.

<a name="accuracy_raised_settings"></a>

**Table 3.** Settings of the refined prediction: the high controls,
raised from the MCMC settings of the baseline copies.
[Accuracy settings and their meaning](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)

| Setting | MCMC value | Raised value |
| --- | :---: | :---: |
| `accuracyboost` (cosmolike) | 1 | 3 |
| `integration_accuracy` (cosmolike) | 0 | 10 |
| `internal_accuracyboost` (cosmolike) | 1 | 2 |
| `lmax` (cosmolike) | 50000 (shear); 65000 (3×2pt) | 200000 |
| `kmax_boltzmann` (cosmolike) | 5 | 40 |
| `AccuracyBoost` (CAMB) | 1.05 | 2 |
| `k_per_logint` (CAMB) | 10 | 50 |
| `kmax` (CAMB) | 10 | 50 |

Every likelihood YAML of this project and the notebook wrappers set
`internal_accuracyboost: 1.0`, which selects the exact single-grid
calculation. The default of the C library, 0.5 (in `structs.c`),
applies only when no caller sets the value.

### Cosmologies and nuisance parameters <a name="nmodels_draw"></a>

The check has its own 75 points, all in ΛCDM ($`w_0=-1`$, $`w_a=0`$), shown in
Figure 3:

- **25 broad draws** from the prior. They vary the cosmological
  parameters, the NLA amplitude and redshift slope, and the five lens
  biases, with $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2\leq8`$ in each
  lens bin.
- **25 held draws**: broad draws that keep $`\Omega_m`$, $`A_s`$ and
  the five biases at the fiducial and vary $`H_0`$, $`\Omega_b`$,
  $`n_s`$ and the two NLA parameters. With the clustering amplitude
  $`A_s b_i^2`$ at its fiducial value, their Δχ² shows what the other
  parameters do to the accuracy.
- **25 focused draws** from the ΛCDM 3×2pt Fisher matrix at the
  fiducial ([forecast summary](../fisher_reference/lcdm_forecast/3x2pt.json)),
  varying its 27 cosmology, alignment, lens-bias, photo-z and
  shear-calibration parameters together: 13 inside its 68% region and
  12 between 68% and 95%.

The broad and held draws use the fiducial shear calibration and photo-z
shifts. Every draw satisfies the priors, including
$`0.89\leq n_s\leq1.04`$ and $`\Omega_m<0.475`$; the tables record each
row's seed (137–204), and the tables' checksums are verified by the loader. The
native and hybrid-emulator checks use the 25 focused and 25 broad points
of Figure 1 instead.
[50 broad and held inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

**Figure 3.** The 75 points of the N-random-models check over the 68%
and 95% regions of the ΛCDM 3×2pt Fisher matrix of the focused draws,
in the cosmological parameters and the NLA alignment parameters
$`A_1^1`$ and $`A_1^2`$. The held draws sit at the fiducial
$`\Omega_m`$ and $`A_s`$. The check runs in ΛCDM, so $`w_0`$ and
$`w_0+w_a`$ are not panels. [Generator](plot_nmodels_points.py)

<img src="figures/nmodels_points.png" width="700" alt="LSST Y1: the 25 focused, 25 broad and 25 held points of the N-random-models check over the LCDM 3x2pt Fisher regions">

### Results <a name="nmodels_results"></a>

At the MCMC settings, the focused points give a median
$`\Delta\chi^2`$ of $`9.2\times10^{-3}`$ and a maximum of
$`1.8\times10^{-2}`$. Among the 50 broad and held points, eight broad
draws and two held draws exceed 0.2. The largest broad distance is
$`\Delta\chi^2 = 5.81`$ (seed 175, $`A_1^1=-4.26`$); the largest held
distance is $`\Delta\chi^2 = 0.44`$ (seed 174, $`A_1^1=+4.23`$).
[All 75 distances](figures/accuracy_nmodels75_example2_seed137.txt) ·
[50-point record](figures/accuracy_nmodels_example2_seed137.txt) ·
[Focused vectors at MCMC settings](figures/accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Refined focused vectors and precision](../frozen/nmodels_focused_example2.npz)

**Figure 4.** Distances of the 3×2pt MCMC predictions from the refined
predictions at the 50 broad and held points and the 25 focused points,
in the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes.

![Distances for 50 prior and 25 focused LSST Y1 3×2pt predictions](figures/accuracy_nmodels75_example2_seed137.png)

In Figure 4, the amplitude axis is the largest
$`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the five lens bins. The
contours are marginalized to the two plotted parameters, so a focused
point can lie outside a two-dimensional 95% contour. The color scale
runs from $`10^{-3}`$ to 10, with arrows for values outside.
[Conditional ΛCDM contours](../fisher_reference/3x2pt/lcdm_accuracy_contours.json)

### Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings <a name="accuracy_cost"></a>

The native check (the section
[Finding the MCMC and postprocessing integration settings](#native_setting_scan))
already chose the postprocessing integration setting. What is left are
the settings that are not integration settings: the CosmoLike
`accuracyboost`, `internal_accuracyboost`, `lmax` and `kmax_boltzmann`,
and the CAMB `AccuracyBoost`, `k_per_logint` and `kmax`. This search
finds which of them postprocessing must raise, and at what cost, for
3×2pt with NLA, the likelihood of the N-random-models check. The
non-Limber settings (`nonlimber_accuracyboost`, the cap
`lmax_nonlimber`, the early-exit tolerances, `nonlimber_zmax`) stay at
their MCMC values in every configuration, the reference included; the
section [The non-Limber checks in ΛCDM](#nonlimber_checks) chooses them.

The N-random-models check finds broad points where the MCMC settings
fail. Scoring every candidate setting at all of them is too expensive:
the refined prediction (every control of Table 3 raised, integration
level 10 with multipliers ×4, checked against ×8) is the most costly
calculation of this guide. This search therefore takes one point, chosen by a rule in the
script (`test_accuracy.py diagnose --cost-point largest`): the broad
point with the largest MCMC distance in the N-random-models record.
That is seed 175, where the MCMC settings give $`\Delta\chi^2 = 5.81`$
for 3×2pt with NLA ($`\Omega_m = 0.432`$, $`10^9 A_s = 2.41`$,
$`A_1^1 = -4.26`$, $`A_1^2 = -4.57`$; Figure 3). Inside the end-to-end
script the rule reads that run's own N-random-models record, so a run
whose broad scores change studies its own worst point.

Every configuration is scored against the same refined prediction,
with the same mask and covariance, so the search shows whether a change
moves the prediction toward it. It tests nothing beyond this point.

The search starts from the MCMC settings with the postprocessing
integration setting of the native check (the gray band of Figure 2,
read from its [selection record](figures/native_integration_selection.txt)).
The configurations:

- the MCMC settings, for comparison;
- the postprocessing integration setting alone;
- that setting with one of the settings above raised to its value in
  Table 3, one at a time (`accuracyboost` also at 1.5 and 2);
- that setting with all of them raised together;
- the reference.

Each configuration is evaluated twice, with four OpenMP threads and one
BLAS thread. The first evaluation, at seed 175, gives its
$`\Delta\chi^2`$ and also pays the one-time costs (the first CAMB
call, the CosmoLike tables). The second, at a different fixed point
(the first focused draw of the check, the same for every
configuration), is the timed one: a second call at seed 175 could
reuse cached results and look too cheap. No $`\Delta\chi^2`$ is
computed at the timed point.

**Table 4.** The configurations of the search at seed 175, for 3×2pt
with NLA,
scored against the reference (local multipliers ×4) and the finer reference
(×8), with the full and CosmoLike times of their timed evaluation as a
percentage of the reference's. A configuration passes only when it meets
the 0.2 limit against both. Every row, the reference included, keeps
the non-Limber settings at their MCMC values: `lmax_nonlimber` = 225,
`nonlimber_accuracyboost` = 1, early-exit tolerances 10⁻³ (clustering)
and 2×10⁻⁴ (galaxy–galaxy lensing), `nonlimber_zmax` = 4.5. They are
tested in the section [The non-Limber checks in ΛCDM](#nonlimber_checks).
[Generator](cost_diagnostic_table.py) ·
[Record](figures/accuracy_diagnostic/diagnostic.json) ·
[Theory vectors and precision](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz)

| Configuration | Δχ² vs ×4 reference | Δχ² vs ×8 finer reference | Full time | CosmoLike time |
| --- | ---: | ---: | ---: | ---: |
| MCMC settings | 5.8 | 5.8 | 5% | 1% |
| postprocessing integration setting | 0.0527 | 0.0527 | 5% | 1% |
| postprocessing integration setting + `accuracyboost=1.5` | 0.0545 | 0.0545 | 5% | 1% |
| postprocessing integration setting + `accuracyboost=2` | 0.0549 | 0.0549 | 5% | 1% |
| postprocessing integration setting + `accuracyboost=3` | 0.0567 | 0.0567 | 6% | 2% |
| postprocessing integration setting + `internal_accuracyboost=2` | 0.0527 | 0.0527 | 5% | 1% |
| postprocessing integration setting + `lmax=200000` | 0.0358 | 0.0358 | 5% | 1% |
| postprocessing integration setting + `kmax_boltzmann=40` | 0.0434 | 0.0434 | 7% | 1% |
| postprocessing integration setting + `AccuracyBoost=2` | 0.0427 | 0.0427 | 12% | 1% |
| postprocessing integration setting + `k_per_logint=50` | 0.0534 | 0.0534 | 8% | 1% |
| postprocessing integration setting + `kmax=50` | 0.0433 | 0.0433 | 8% | 1% |
| postprocessing integration setting + every other setting raised | 0.00136 | 0.00136 | 60% | 2% |
| reference (all raised, level 10, ×4) | 0 | 3.86e-10 | 100% | 100% |

**Conclusion.** At seed 175 the MCMC settings give
$`\Delta\chi^2 = 5.8`$; the postprocessing integration setting alone,
level 0 with multipliers (4, 1, 1), brings it to 0.053, below 0.2, at 5%
of the reference's run time. No other setting alone removes the rest:
the largest single gain is `lmax` (0.036); `internal_accuracyboost`
changes nothing, and `accuracyboost` and `k_per_logint` move it slightly
away (up to 0.057). Raising all of them together brings it to
$`1.4\times10^{-3}`$, at 60% of the reference's run time, most of it in
CAMB.

### Running the N-random-models check <a name="nmodels_running"></a>

Before changing a setting of this check or regenerating its
references, read the appendix section
[FAQ: Where does the N-random-models check read its settings?](#nmodels_settings).

Run every command from the `Cocoa/` folder with Cocoa activated
(`source start_cocoa.sh`), four OpenMP threads and one BLAS thread:

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :one:**: Compare predictions at the MCMC settings with the saved
vectors.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py -k nmodels
```

`COCOA_ACCURACY_NMODELS_FIGURES` sets the folder this step draws
Figure 4 into; unset, it goes to the system temporary folder.

**Refresh the saved vectors** (on purpose only). The commands evaluate
the saved points; they never draw new ones.

**Step :one:**: Recompute and save the refined predictions.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py --nmodels
```

**Step :two:**: Refresh the refined predictions for the 25 focused
inputs.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py --nmodels-focused example2
```

**Redraw Figure 4** from its saved measurements, without running CAMB
or CosmoLike.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py \
  --plot-nmodels example2 --output /tmp/lsst_nmodels75.png
```

It reads the [75 scores](figures/accuracy_nmodels75_example2_seed137.txt),
the two point tables, the fiducial and the ΛCDM contours.

**Run the quick fiducial checks.** Seven pytest checks compare the
MCMC and raised settings at the fiducial, one at a time and all
together. They take minutes and catch a broken setting without the
75-point run.

**Step :one:**: Run the seven fiducial checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py \
    -k 'TestAccuracyAdvisory and not nmodels'
```

**Step :two:**: Test the accepted range of `integration_accuracy`,
without evaluating a cosmology.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
```

The output (excerpt):

```text
test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
  PASS integration_accuracy=-1: accepted
  PASS integration_accuracy=0: accepted
  PASS integration_accuracy=10: accepted
  PASS integration_accuracy=62: accepted
    ...
PASSED
============================== 1 passed in 0.70s ===============================
```

Every level in $`[-126,126]`$ must be accepted; $`\pm127`$ must stop
with `must be in [-126, 126]`. Each level runs in its own process, so a
crash for another reason fails the check.

**Run the complete postprocessing search** with the threads set above (the section
[Finding the postprocessing CAMB, k-range, `lmax` and accuracy-boost settings](#accuracy_cost)).

**Step :one:**: Measure every configuration at the point of the rule
(seed 175), against the
high controls of Table 3 with multipliers ×1, into a new folder. To
list the configurations first, use `--dry-run` without `--output`.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose \
  --cost-point largest \
  --native-selection projects/lsst_y1/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/lsst_accuracy_cost_base
```

**Step :two:**: Rescore them against the ×4 reference, checked against
×8; only these two references are evaluated.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose \
  --cost-point largest --refine-from /tmp/lsst_accuracy_cost_base \
  --native-selection projects/lsst_y1/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/lsst_accuracy_cost_refined
```

For another model, run Steps one and two with `--config` (its CAMB
benchmark YAML), `--point` (every sampled parameter), `--timing-points`
(a header and one row) and `--native-selection`; start with
`--dry-run`. Check that its refined reference has converged: the ΛCDM
results here do not carry over.

**Step :three:**: Print the table of the search from its record, without
evaluating a model.

```bash
python projects/lsst_y1/tests/data_vector/cost_diagnostic_table.py
```


## The non-Limber checks in ΛCDM <a name="nonlimber_checks"></a>

CosmoLike projects the three-dimensional power spectrum onto the
angular power spectra $`C_\ell^{ij}`$ of two tomographic bins $`i`$
and $`j`$. Each bin enters through its radial kernel $`W^i(\chi)`$, a
function of the comoving distance $`\chi`$: the lens galaxy density of
a lens bin, or the lensing efficiency of a source bin. In clustering,
redshift-space distortions and magnification add kernels that are
projected the same way. The exact
projection of a spectrum that separates as
$`P(k,z)=D^2(z)\,P_{\rm lin}(k)`$, with $`D`$ the growth factor,
integrates over every wavenumber with spherical Bessel functions
$`j_\ell`$:

```math
C_\ell^{ij,\,\rm exact}\big[P_{\rm lin}\big] = \frac{2}{\pi}\int dk\,k^2\,P_{\rm lin}(k)\,
\Delta_\ell^i(k)\,\Delta_\ell^j(k),
\qquad
\Delta_\ell^i(k) = \int d\chi\,W^i(\chi)\,D(\chi)\,j_\ell(k\chi).
```

The Limber approximation keeps only the wavenumber
$`k=(\ell+1/2)/\chi`$ at each distance:

```math
C_\ell^{ij,\,\rm Limber}\big[P\big] = \int d\chi\,\frac{W^i(\chi)\,W^j(\chi)}{\chi^2}\,
P\!\left(\frac{\ell+1/2}{\chi},\,z(\chi)\right).
```

It is fast and accurate at high multipoles and for broad kernels. At
low multipoles CosmoLike can instead use a non-Limber calculation, the
FKEM method. The exact projection needs a separable spectrum, and only
the linear part of the full spectrum $`P`$ is separable; FKEM projects
that part exactly and adds the rest in Limber:

```math
C_\ell^{ij,\,\rm FKEM} = C_\ell^{ij,\,\rm exact}\big[P_{\rm lin}\big]
+ C_\ell^{ij,\,\rm Limber}\big[P\big] - C_\ell^{ij,\,\rm Limber}\big[D^2 P_{\rm lin}\big].
```

At high multipoles the exact projection of the linear part tends to
its Limber projection, the first and last terms cancel, and FKEM tends
to Limber. Two criteria decide where
each spectrum switches from FKEM to Limber, the cap and the early
exits; the section
[The non-Limber to Limber transition](#nonlimber_projection) explains
both.

Five tests check whether the non-Limber calculation is needed, where it
switches to Limber, and the calculation itself:

1. **Limber at every multipole**
   ([Limber at every multipole](#nonlimber_fiducial)): measures the
   change of the fit at the 3×2pt fiducial when Limber replaces the
   non-Limber calculation at every multipole, for clustering and
   galaxy–galaxy lensing separately.
2. **The non-Limber to Limber transition**
   ([The non-Limber to Limber transition](#nonlimber_projection)):
   chooses the cap and the early exits for MCMC and for postprocessing
   on the N-random-models points.
3. **Low-rank clustering** ([Low-rank clustering](#nonlimber_lowrank)):
   compares FKEM with the low-rank SVD engine in clustering, at the
   3×2pt fiducial and at points with free quadratic bias, where the two
   engines treat the
   non-separable part of the galaxy power spectrum differently.
4. **The radial endpoint** ([Radial endpoint](#nonlimber_endpoint)):
   moves the maximum redshift of the non-Limber radial grid and checks
   that only its range changes.
5. **Radial grid density** ([Radial grid density](#nonlimber_density)):
   varies the density of the non-Limber radial grid,
   `nonlimber_accuracyboost`, on the N-random-models points and chooses
   it for MCMC and for postprocessing.

The CosmoLike core README explains the shared mechanism in its section
[Non-Limber checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber).

### Recommended non-Limber settings <a name="nonlimber_recommended"></a>

**Table 5.** Recommended non-Limber settings for MCMC and for
postprocessing, and the subsection that tests each. In every non-Limber
check, the settings a check does not vary (integration, CAMB, k-range,
`lmax`, `accuracyboost` and the other non-Limber settings) stay at their
MCMC values, with two stated exceptions: the quadratic-bias study uses
cap 250 with both early exits off, and the endpoint test uses cap 200
with both early exits off.

| Setting | What it controls | MCMC | Postprocessing | Tested in |
| --- | --- | ---: | ---: | --- |
| `adopt_limber_gs` | galaxy–galaxy lensing: Limber everywhere (1) or FKEM until the switch (0) | `0` | `0` | [Limber at every multipole](#nonlimber_fiducial) |
| `adopt_limber_gg` | clustering: Limber everywhere (1) or FKEM until the switch (0) | `0` | `0` | [Limber at every multipole](#nonlimber_fiducial) |
| `lmax_nonlimber` | the cap: highest multipole of the non-Limber calculation | `225` | `225` | [Transition](#nonlimber_projection) |
| `nonlimber_tolerance_gg` | early exit of clustering | `0.001` | `0.0002` | [Transition](#nonlimber_projection) |
| `nonlimber_tolerance_gs` | early exit of galaxy–galaxy lensing | `0.0002` | `0.0002` | [Transition](#nonlimber_projection) |
| `nonlimber_lowrank_gg` | clustering engine: FKEM (0) or low-rank SVD (1) | `0` | `0` | [Low-rank clustering](#nonlimber_lowrank) |
| `nonlimber_accuracyboost` | radial grid density | `1` | `1` | [Radial grid density](#nonlimber_density) |
| `nonlimber_zmax` | radial grid end (redshift) | `4.5` | `4.5` | behaviour only, not the accuracy of 4.5: [Radial endpoint](#nonlimber_endpoint) |

### Limber at every multipole <a name="nonlimber_fiducial"></a>

This test measures how much the fit would change without the
non-Limber calculation, with Limber at every multipole. The answer is
clear for clustering, whose narrow lens kernels make Limber poor at low
multipoles, but not for galaxy–galaxy lensing; the test gives both in
Δχ².

For either switch of Table 5 (`adopt_limber_gs`, `adopt_limber_gg`),
`1` uses Limber at every multipole and `0` uses FKEM until the switch
set by the cap and the early exits. Both switches are `0` in this
project.

The test runs at one point, the 3×2pt fiducial, and keeps the
cosmology, nuisance parameters and CAMB spectra fixed. It sets one
switch to `1`, for one observable at a time, and measures the change
of the prediction as Δχ². Only the selected observable may change, and
restoring the switch to `0` must recover the original prediction bit
for bit.

**Table 6.** Δχ² when Limber replaces FKEM at every multipole,
with the stored target the test compares it with (within 5%), and the
largest single contributions: lens–source blocks for galaxy–galaxy
lensing, lens bins changed one at a time for clustering. The
contributions omit the cross terms between blocks, so they do not add
up to the total. The values come from the two test outputs of the
section [Running the non-Limber checks](#nonlimber_running): the
galaxy–galaxy lensing excerpt (`TestNonLimberGGL`) and the clustering
excerpt (`TestNonLimberGG`).

| Observable | Δχ² | Stored target | Largest contributions |
| --- | ---: | ---: | --- |
| Galaxy–galaxy lensing | 1.88 | 1.882 | (0,0) 0.67 · (1,1) 0.66 · (3,3) 0.43 · (3,2) 0.39 · (2,2) 0.38 |
| Galaxy clustering | 144 | 144.19 | bin 0: 4.1 · bin 1: 16 · bin 2: 27 · bin 3: 47 · bin 4: 54 |

**Conclusion.** Limber at every multipole changes the fit by Δχ² = 144
in clustering and 1.88 in galaxy–galaxy lensing, both above 0.2: each
needs the non-Limber calculation. In galaxy–galaxy lensing the error
sits in the diagonal blocks, where lens and source bins overlap and
intrinsic alignments couple the source shapes to the lens density.

### The non-Limber to Limber transition <a name="nonlimber_projection"></a><a name="nonlimber_tolerance"></a>

Each angular spectrum switches from FKEM to Limber at some multipole,
and two criteria decide where:

- **The cap**, `lmax_nonlimber`: the largest multipole at which the
  non-Limber calculation is ever used. Every multipole above it uses
  Limber.
- **The early exits**, `nonlimber_tolerance_gg` (clustering) and
  `nonlimber_tolerance_gs` (galaxy–galaxy lensing): below the cap, the
  code computes the multipoles in blocks of 16 and compares each block
  with Limber. Once a lens bin, or a lens–source pair, agrees with
  Limber within the tolerance, its remaining blocks use Limber, even
  below the cap. A tolerance of 0 turns the early exit off.

A higher cap and smaller tolerances are more accurate and slower. This
test measures, at the N-random-models points, how each cap and
early-exit setting changes Δχ², and chooses both criteria for MCMC and
for postprocessing.

Two details of the early exits matter for these checks. A parameter
change can move the switch by one block, which puts a small step into
the prediction (the section [FoM convergence](#fom-convergence) tests
what that step does to a Fisher derivative). And when CosmoLike's
`accuracyboost` is above one, the code divides each nonzero tolerance
by $`1+2(\texttt{accuracyboost}-1)`$. Fourier data vectors always
compute their full multipole range.

Two checks choose the cap and the early exits:

- **Settings scan** (`nonlimber_settings_scan.py`). Every cap and
  tolerance row is scored against cap 800 with both exits off. The MCMC
  setting is chosen on the 25 focused points, the postprocessing setting
  on the 50 broad points. The scan also gives the distance between cap
  600 and the cap-800 reference at every point, which shows that the
  reference has converged.
- **Joint refinement** (`nonlimber_joint_refinement.py`). The MCMC
  setting is compared with level 7 at cap 400 with both exits off, and
  the integration level and the cap are refined one at a time, so each
  row of Table 8 attributes one share of the error, at the 50 broad
  points and three boundary points near $`\Omega_m=0.475`$.

#### Cosmologies and nuisance parameters <a name="nonlimber_tolerance_points"></a>

Both checks use the points of the section
[Limited N-random-models check in ΛCDM](#nmodels_check): 25 focused,
25 broad and 25 held draws of 3×2pt in ΛCDM. The settings scan chooses
the MCMC setting on the 25 focused points and the postprocessing
setting on the 50 broad and held points. The joint refinement adds
three boundary points near the prior edge $`\Omega_m = 0.475`$, where
the non-Limber projection is hardest (Figure 5).
[Boundary points](figures/nonlimber_cap_reference.json)

**Figure 5.** The points of the settings scan and the joint
refinement over the ΛCDM 3×2pt Fisher regions of the focused draws: the
N-random-models points of Figure 3 and the three boundary points
(stars). [Generator](plot_nonlimber_points.py)

<img src="figures/nonlimber_tolerance_points.png" width="750" alt="LSST Y1: the N-random-models points and the three boundary points of the non-Limber tolerance checks">

#### Finding the MCMC and postprocessing non-Limber settings <a name="nonlimber_tolerance_results"></a>

The settings scan walks the candidates in a fixed order, cheapest
first. The MCMC setting is the first candidate with
$`\Delta\chi^2 < 0.2`$ at every focused point. The postprocessing
setting is the first candidate at least as strict as the MCMC setting
(cap no lower, tolerances no larger) with $`\Delta\chi^2 < 0.2`$ at
every broad and held point.

**Table 7.** The settings scan of the cap and the early exits. Each row
is a candidate setting (cap `lmax_nonlimber`, early-exit tolerances of
clustering, gg, and galaxy–galaxy lensing, gs), with its largest Δχ²
against the reference, cap 800 with both early exits off. The MCMC
setting is chosen on the 25 focused points and the postprocessing
setting on the 50 broad and held points; the broad rows give, in
parentheses, the number of points at or above 0.2. The last two rows compare cap
600 with the cap-800 reference: their small distances show that the
reference has converged.
[Focused selection](figures/nonlimber_settings_scan_focused.txt) ·
[Broad comparison](figures/nonlimber_settings_scan.txt)

| Setting | Points | Max $`\Delta\chi^2`$ |
| --- | --- | ---: |
| MCMC: cap 225, gg 0.001, gs 0.0002 | 25 focused | 0.014 |
| MCMC: cap 225, gg 0.001, gs 0.0002 | 50 broad and held | 0.29 (1) |
| Postprocessing: cap 225, gg 0.0002, gs 0.0002 | 50 broad and held | 0.11 (0) |
| Cap 600, both exits off (stability) | 25 focused | 0.0006 |
| Cap 600, both exits off (stability) | 50 broad and held | 0.012 |

**Conclusion.** The MCMC setting (cap 225, early exits 10⁻³ for
clustering and 2×10⁻⁴ for galaxy–galaxy lensing) passes every focused
point (largest Δχ² = 0.014) and fails one of the 50 broad points
(0.29). Tightening the clustering early exit to 2×10⁻⁴ brings every
broad point below 0.2 (largest 0.11): that is the postprocessing
setting. Cap 600 against cap 800 shows that the reference has
converged.

#### The joint refinement <a name="nonlimber_joint"></a>

**Table 8.** The joint refinement: does the cap or the integration
level dominate the error of the MCMC setting? The reference is
integration level 7 at cap 400 with both early exits off. Each row
compares a setting with it, or two settings with each other, and gives
the largest Δχ² at the 50 broad and held points (with its row of the
record) and at the three boundary points. The MCMC setting is level 0,
cap 225 and early exits 10⁻³ (clustering) and 2×10⁻⁴ (galaxy–galaxy
lensing); every other setting is at its MCMC value.
[Producer](nonlimber_joint_refinement.py) ·
[Record](figures/nonlimber_cap_reference.txt) ·
[Scores](figures/nonlimber_cap_reference.json) ·
[Vectors and precision](figures/nonlimber_cap_reference.npz)

| Comparison | 50 broad and held | 3 boundary |
| --- | ---: | ---: |
| The MCMC setting against the reference | 6.12 (row 39) | 1.34 |
| Cap only: cap 225 with the MCMC early exits against the reference, both at level 7 | 0.29 (row 23) | 0.21 |
| Level only: level 0 against level 7, both at cap 225 with the MCMC early exits | 6.08 (row 39) | 1.16 |
| Level only: level 0 against level 7, both at cap 400 with exits off | 6.08 (row 39) | 1.16 |

**Table 9.** The most sensitive of the three boundary points
($`n_s = 1.0399`$, $`\Omega_m = 0.475`$, row 53 of the record): Δχ² of
cap 225 with the MCMC early exits against four higher-cap settings with
both early exits off, all at the MCMC integration level 0.
[Record](figures/nonlimber_cap_reference.txt)

| Compared with | Δχ² of cap 225 |
| --- | ---: |
| cap 400 | 0.24 |
| cap 500 | 0.24 |
| cap 600 | 0.25 |
| cap 600, `nonlimber_accuracyboost` 2 | 0.27 |

**Conclusion.** At the broad points the error of the MCMC setting comes
from the integration level, not the cap (Table 8): at row 39, seed 175,
level 0 alone accounts for 6.08 of 6.12. This is the broad tail of the
native check, which its postprocessing integration setting removes
(Table 2). The cap and the early exits alone reach 0.29 at one broad
point (row 23), the value of the settings scan's MCMC broad row (Table
7), whose postprocessing early exits bring it below 0.2. At the most
sensitive boundary point, cap 225 with the MCMC early exits stays 0.24
to 0.27 from every higher cap (Table 9), above 0.2: a tail inference
there needs a stricter non-Limber setting than the MCMC one (this
record does not score the postprocessing setting there).

### Low-rank clustering <a name="nonlimber_lowrank"></a>

The two clustering engines differ in which part of the galaxy power
spectrum $`P_g(k,z)`$ they project exactly. FKEM (equation in the
section [The non-Limber checks in ΛCDM](#nonlimber_checks), with
$`P = P_g`$) projects only its linear part,
$`b_1^2 D^2(z)\,P_{\rm lin}(k)`$ with linear bias $`b_1`$, exactly;
everything else, nonlinear growth included, enters only through the
Limber terms.

The low-rank engine instead factorizes the full spectrum of each lens
bin with a singular-value decomposition truncated at rank $`R`$,

```math
\sqrt{P_g(k,z)} \approx \sum_{r=1}^{R} u_r(k)\,v_r(z),
```

and projects each separable term exactly, so no term needs the Limber
hand-off below its cap. With linear bias only, the two engines differ
by FKEM's Limber treatment of the nonlinear matter power. A second-order
bias $`b_2`$ adds terms such as $`b_1 b_2 P_{\delta,\delta^2}(k,z)`$,
which grow as $`D^4`$ and do not separate: FKEM computes them only in
Limber, the low-rank engine with the exact projection, up to its rank
truncation.

#### At the fiducial <a name="nonlimber_lowrank_fiducial"></a>

The fixed-point test computes the 3×2pt NLA fiducial with FKEM and
with rank-5 SVD, both at cap 225, and measures the distance between the
two engines. Only the clustering entries may differ. The distance is
Δχ² = 2.4×10⁻⁴, far below 0.2. The test also compares it with the value
stored for this project within 10%: a regression guard, so that a code
change in either engine shows up even when it stays far below 0.2.

#### The quadratic-bias study <a name="nonlimber_bias_study"></a>

The quadratic-bias study tests whether the $`b_2`$ terms, which FKEM
computes only in Limber, change the fit. It
frees $`b_2`$ independently in the five lens bins, with
$`-3<b_2<3`$, and keeps the linear-bias priors and amplitude cuts. At
integration level 0, it compares FKEM with SVD ranks 5 (the rank the
likelihood yamls ship) and 16 (the largest they accept), all with cap
250 and both early exits off, so that the distance measures the engines
and not where the early exits switch (the MCMC cap is 225; Table 10 adds
the MCMC and reference caps). Only clustering changes, and the distance
uses the full survey precision.

##### Cosmologies and nuisance parameters <a name="nonlimber_points"></a>

The quadratic-bias study has its own 25 broad and 25 focused draws of
the 32 sampled ΛCDM
cosmology and nuisance parameters, the second-order biases $`b_2`$ of
the five lens bins included (Figure 6). The focused draws lie inside
the joint 95% region of its own Fisher matrix.

The fiducial $`b_2`$ of each bin comes from its linear bias $`b_1`$
through the fit of
[Lazeyras et al. 2016](https://arxiv.org/abs/1511.01096) (Eq. 5.2):

```math
b_2 = 0.412 - 2.143\,b_1 + 0.929\,b_1^2 + 0.008\,b_1^3 .
```

The flat prior $`-3<b_2<3`$ bounds the draws, which are seeded and
saved; no person chooses them. The Fisher matrix approximates the local
curvature of the likelihood around a fiducial with nonzero bias in
every bin; its derivatives use CosmoLike's `accuracyboost` 2 and
integration level 4.
[Points](figures/nonlimber_bias250/bias_points.npz) ·
[Fisher](figures/nonlimber_bias250/fisher.npz)

**Figure 6.** The 25 broad and 25 focused draws of the low-rank
clustering study over the 68% and 95% regions of its Fisher matrix, in
the cosmological parameters, the NLA alignment parameters and the
second-order biases of lens bins 1 and 5. The axes stop at the study's
prior. [Generator](plot_nonlimber_points.py)

<img src="figures/nonlimber_bias_points.png" width="750" alt="LSST Y1: the 25 broad and 25 focused points of the low-rank clustering study over its Fisher regions">

##### Results <a name="nonlimber_lowrank_results"></a>

**Figure 7.** Distances between the FKEM and rank-16 SVD clustering
engines, with five independent quadratic biases, at 25 broad and 25
focused points.

![Clustering-engine distances for five independent quadratic biases](figures/nonlimber_bias250/bias_comparison.png)

The contours in Figure 7 apply the priors and marginalize the other
parameters.

The study runs at cap 250. To check that the two engines also agree at
the caps this project actually uses, it is repeated at three more caps:
225, the MCMC cap, and 600 and 800, the caps the settings scan uses for
its stability check and its reference (the section
[The non-Limber to Limber transition](#nonlimber_projection)). Stage 7 of
[run_end_to_end.sh](run_end_to_end.sh) runs this repetition and reads
the MCMC cap from the project's baseline settings.

The pass rule is $`\Delta\chi^2<0.2`$ at all 25 focused points; the
broad points are reported. The run also scores each engine at each cap
against the same engine at cap 250. The stage's receipt
([FAQ: What are the stored references and receipts?](#reference_store))
records the caps, so a change of the MCMC cap makes the end-to-end run
repeat the study.

**Table 10.** FKEM against SVD at each cap, at the 25 focused and 25
broad points with free $`b_2`$: the largest Δχ² (broad: with the number
of points at or above 0.2), the largest rank-5 against rank-16
distance, and FKEM against FKEM at cap 250. Against the same engine at
cap 250, the largest change of any engine is 0.09 (SVD at cap 600).
`bias_comparison_cap<cap>.png` draws Figure 7 for each cap.
[Distances](figures/nonlimber_bias250/bias_comparison.json)

| Cap | FKEM–SVD 16,<br>focused | FKEM–SVD 16,<br>broad | SVD 5–SVD 16,<br>largest | FKEM against<br>cap 250, broad |
| --- | ---: | ---: | ---: | ---: |
| 250 | 2.4×10⁻³ | 0.26 (1) | 7.7×10⁻⁴ | – |
| 225 (MCMC) | 2.0×10⁻³ | 0.27 (1) | 4.7×10⁻⁴ | 0.025 |
| 600 | 4.2×10⁻³ | 0.25 (1) | 5.0×10⁻⁵ | 0.073 |
| 800 | 4.5×10⁻³ | 0.24 (1) | 9.4×10⁻⁵ | 0.056 |

At every cap the focused points stay below $`5\times10^{-3}`$, and one
broad point reaches 0.24–0.27. Doubling the radial
sampling at that worst broad point left the engine difference at
Δχ² = 0.25. Agreement between the engines measures their consistency,
not their absolute accuracy.
[Point coordinates](figures/nonlimber_bias250/bias_points.npz) ·
[Radial refinement](figures/nonlimber_bias250/radial_comparison.json)

### Radial endpoint <a name="nonlimber_endpoint"></a>

Both non-Limber engines, FKEM and the low-rank SVD, integrate over
comoving distance on a grid that ends at a maximum redshift,
`nonlimber_zmax`. The project sets $`z_{\rm max} = 4.5`$; the library
default, restored by a reset of the native state, is 4.0. The endpoint
check tests that the endpoint behaves as a setting of its own: it
changes the prediction, the two accuracy boosts leave it unchanged, a
running process gives the same prediction as a new process after any
sequence of endpoints, and invalid values stop the run. It does not
measure how accurate $`z_{\rm max} = 4.5`$ is.

The sequence tests run FKEM and rank-5 SVD, both at cap 200 with both
early exits off, with NLA and with TATT. Both caps are set to 200, the
low-rank cap `nonlimber_lowrank_lmax` and `lmax_nonlimber`, so that the
two engines compute non-Limber over the same multipoles; with the early
exits off, the switch to Limber cannot move between two evaluations. In one running process each
moves the endpoint from 4 to 5, then 4.5, then back to 4, and compares
every prediction with one from a new process.

**Table 11.** The nine checks of the endpoint test and their result
(`test_nonlimber_endpoint.py`). "Bit for bit" means exact equality of
every data-vector entry, with no numerical tolerance.

| Check | Engines | What it verifies | Result |
| --- | --- | --- | --- |
| Endpoint sequence, NLA | FKEM; SVD rank 5 | In one running process the endpoint moves from 4 to 5, then to 4.5, then back to 4. After each move the prediction must equal, entry by entry, the prediction of a new process started directly at that endpoint. So no table computed for an earlier endpoint is reused by mistake. | pass: 3 of 3 moves, each engine |
| Endpoint sequence, TATT | FKEM; SVD rank 5 | The same sequence and comparison, with TATT intrinsic alignments. | pass: 3 of 3 moves, each engine |
| The endpoint changes the prediction | FKEM | The predictions at endpoints 4 and 5 must both be finite and must differ, so the setting reaches the calculation. Moving back to 4 must give the first prediction again, entry by entry. | pass |
| Default and accuracy boosts | – | After a reset of the native state the endpoint is the library default, 4.0. An endpoint set to 5.0 must stay 5.0 when `accuracyboost`, `integration_accuracy` and `nonlimber_accuracyboost` are raised: those settings refine the grid but never move its end. | pass |
| Project yaml | – | When the 3×2pt example does not set the endpoint itself, the value must come from the likelihood yaml: 4.5, this project's choice. | pass |
| Invalid values, compiled code | – | Each of 3.999, 3, 0, −1, NaN, +∞ and −∞ is sent to the compiled code in a new process. Each process must stop with an error containing `must be finite and >= 4.0`. | pass: 7 of 7 |
| Invalid values, notebook wrapper | – | The notebook wrapper must refuse the same seven values with an error before they reach the compiled code, and keep the endpoint it had before (5.0). | pass: 7 of 7 |

### Radial grid density <a name="nonlimber_density"></a>

Both non-Limber engines integrate over comoving distance on a grid of
`NL_Nchi` nodes. The key `nonlimber_accuracyboost` sets its density: the
grid has $`511\,m + 1`$ nodes, where $`m`$ is `accuracyboost` ×
`nonlimber_accuracyboost` rounded up to a power of two, so boost 1 gives
512 nodes and boost 8 gives 4089 (a product below one instead shrinks
the grid in proportion). The FFTLog padding grows with the
grid. A denser grid is more accurate and slower. The boost changes
nothing else: the early-exit tolerances stay at 10⁻³ (clustering) and
2×10⁻⁴ (galaxy–galaxy lensing) at every boost. The script reads them
back from CosmoLike at each boost, stops if they differ, and the record
prints them.

This test measures how the density changes the fit, at the
N-random-models points of the section
[The non-Limber to Limber transition](#nonlimber_tolerance_points) (25
focused, 50 broad and held), with the 3×2pt NLA example. It scores
boosts 1, 2 and 4 against boost 8; boost 16 checks that the boost-8
reference has converged. Every other setting stays at its MCMC value:
integration level 0, `accuracyboost` 1, FKEM, cap 225 and early exits
10⁻³ (clustering) and 2×10⁻⁴ (galaxy–galaxy lensing). The MCMC setting
is the first boost, in the order 1, 2, 4, with $`\Delta\chi^2 < 0.2`$ at
every focused point; the postprocessing setting is the first boost, at
least as large, with $`\Delta\chi^2 < 0.2`$ at every broad and held
point. Before scoring, the script evaluates boost 1, then 8, then 1
again at the first point: the two boost-1 predictions must be identical,
so no table of one grid is reused on another.

**Table 12.** Largest Δχ² against boost 8 for each `nonlimber_accuracyboost`,
with the number of points at or above 0.2 in parentheses, and the
mean time of one CosmoLike data-vector computation. The boost-16 row
compares the finer reference with boost 8. Every other setting is at
its MCMC value.
[Focused record](figures/nonlimber_boost_scan_focused.txt) ·
[Broad record](figures/nonlimber_boost_scan.txt)

| `nonlimber_accuracyboost` | Radial nodes | 25 focused | 50 broad and held | Time [ms] |
| --- | ---: | ---: | ---: | ---: |
| 1 (MCMC and postprocessing) | 512 | 2.6×10⁻³ (0) | 2.8×10⁻² (0) | 80 |
| 2 | 1023 | 8.1×10⁻⁶ (0) | 4.2×10⁻⁴ (0) | 94 |
| 4 | 2045 | 5.8×10⁻⁸ (0) | 1.1×10⁻⁷ (0) | 139 |
| 8 (reference) | 4089 | – | – | 226 |
| 16 (finer reference) | 8177 | 1.8×10⁻⁹ (0) | 5.2×10⁻⁹ (0) | 404 |

**Conclusion.** The default radial grid, boost 1, passes every focused
point (largest 2.6×10⁻³) and every broad and held point (largest
2.8×10⁻²): it is both the MCMC and the postprocessing setting. Boost 8
agrees with boost 16 to 5×10⁻⁹, so the reference has converged.

### Running the non-Limber checks <a name="nonlimber_running"></a>

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step :one:**: Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberGG::test_nonlimber_gg
    chi2 = 0.009055  (1.3 s, first evaluation of the model)
    chi2 = 144.118382  (1.3 s, first evaluation of the model)
    chi2 = 0.009055  (1.3 s, first evaluation of the model)
  delta chi2 report (example2, NLA):
    non-Limber (default): chi2 = 0.009055 (frozen reference 0.009055)
    Limber: chi2 = 144.118382
    delta^T C^-1 delta = 144.194021505 (pinned 144.1940215)
    per lens bin (the bin's block alone):
      lens bin 4              54.35551
      lens bin 3              47.424467
      lens bin 2              26.617921
      lens bin 1              16.147723
      lens bin 0              4.0750312
    ...
PASSED
```

The galaxy–galaxy lensing part of the same output (excerpt):

```text
test_nonlimber.py::TestNonLimberGGL::test_nonlimber_ggl
    chi2 = 0.009055  (1.3 s, first evaluation of the model)
    chi2 = 1.889488  (1.3 s, first evaluation of the model)
    chi2 = 0.009055  (1.3 s, first evaluation of the model)
  delta chi2 report (example2, NLA):
    non-Limber (default): chi2 = 0.009055 (frozen reference 0.009055)
    Limber: chi2 = 1.889488
    delta^T C^-1 delta = 1.88171171193 (pinned 1.881711712)
    per lens-source pair (the pair's block alone):
      (lens 0, source 0)       0.66844597
      (lens 1, source 1)       0.65875059
      (lens 3, source 3)       0.42891711
      (lens 3, source 2)       0.38551555
      (lens 2, source 2)       0.38034656
      ...
PASSED
...
============================== 2 passed in 15.95s ==============================
```

**Run the engine switch** (the section
[Low-rank clustering](#nonlimber_lowrank)).

**Step :one:**: Run the engine switch.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
    chi2 = 0.009055  (steady-state evaluation 1.21 s)
  building model (example2, NLA, low-rank SVD) ...
    chi2 = 0.009148  (steady-state evaluation 1.21 s)
  building model (example2, NLA, FKEM again (round trip)) ...
    chi2 = 0.009055  (steady-state evaluation 1.20 s)
  engine report (example2, NLA, {'nonlimber_lowrank_lmax': 225}):
    FKEM (default): chi2 = 0.009055 (frozen reference 0.009055), 1.21 s
    low-rank SVD: chi2 = 0.009148, 1.21 s
    delta^T C^-1 delta = 0.000235733231393 (pinned 0.0002357332)
PASSED
```

The printed `delta^T C^-1 delta` line gives the difference between the
engines, both at cap 225: $`2.4\times10^{-4}`$ at integration level 0. To pass, the
difference must agree with the project reference within 10%, only
clustering entries may change, and switching back must recover the
FKEM vector bit for bit.
[Measurements at level 0](figures/nonlimber_stencil_level0.json)

<details><summary>Reproduce the engine comparison</summary>

Use the activated Cocoa directory of the section
[Running the tests](#run_tests).

**Step :one:**: Check the model and the priors, with output to a new
directory.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study preflight --output /tmp/lsst_bias250
```

**Step :two:**: Check the five quadratic-bias derivatives.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study steps --output /tmp/lsst_bias250
```

**Step :three:**: Build the local Fisher matrix.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study fisher --output /tmp/lsst_bias250
```

**Step :four:**: Draw the broad and focused points.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study points --output /tmp/lsst_bias250
```

**Step :five:**: Draw the bounded, marginalized Fisher contours for the
plot.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study contours --output /tmp/lsst_bias250
```

**Step :six:**: Compare the engines on those same rows.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study compare --output /tmp/lsst_bias250
```

**Step :seven:**: (optional) Double the radial sampling at the two
worst points.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study radial --output /tmp/lsst_bias250
```

**Step :eight:**: Redraw the point comparison of Figure 7 from the
saved scores without model evaluations.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-comparison --output /tmp/lsst_bias250
```

</details>

**Run the endpoint check** (the section
[Radial endpoint](#nonlimber_endpoint)).

**Step :one:**: Run the endpoint check.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

The output (excerpt):

```text
test_nonlimber_endpoint.py::TestNonLimberEndpoint::test_default_and_accuracy_independence
...
========================= 9 passed in 91.84s (0:01:31) =========================
```

**Run the radial grid density scan** (the section
[Radial grid density](#nonlimber_density)). It takes about one minute
for the focused points and two for the broad points.

**Step :one:**: Set five OpenMP threads and one BLAS thread.

<details><summary>Linux</summary>

```bash
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (arm)</summary>

```bash
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

**Step :two:**: Run the focused points first (they choose the MCMC
setting), then the broad points (they read the MCMC setting from the
focused record in the same output folder).

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_boost_scan.py --bank focused
```

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_boost_scan.py --bank broad
```

The records go to `projects/lsst_y1/chains/nonlimber_boost_scan/`; the
installed copies are in `figures/`. Each ends with the selected setting:

```text
# selected MCMC setting: nonlimber_accuracyboost 1
# selected postprocessing setting: nonlimber_accuracyboost 1
```

**Run the cap and early-exit checks** (the section
[The non-Limber to Limber transition](#nonlimber_projection)).

Use Bash in the main `Cocoa/` directory with Cocoa activated.

**Step :one:**: Set five OpenMP threads per MPI process and one BLAS
thread.

<details><summary>Linux</summary>

```bash
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (arm)</summary>

```bash
export OMP_NUM_THREADS=5 COCOA_TEST_OMP_THREADS=5 OMP_DYNAMIC=FALSE \
  OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
  OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

**Step :two:**: Reproduce the cap and tolerance comparison at the 50
points: every row scored against cap 800, plus the cap-600 stability
check. The output lists the timing of every measured setting.

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/lsst_y1/tests/data_vector/nonlimber_settings_scan.py --mpi
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/lsst_y1/tests/data_vector/nonlimber_settings_scan.py --mpi
```

</details>

**Step :three:**: Check the configuration of the joint refinement of
the cap and the integration level (Tables 8 and 9). `--dry-run` runs
in one process, times one evaluation of every setting at the first
point, prints the plan and the estimated cost, and writes nothing.

```bash
python projects/lsst_y1/tests/data_vector/nonlimber_joint_refinement.py --dry-run
```

**Step :four:**: Reproduce the joint refinement. The script writes its
three records to `figures/` (`--output-dir` changes the folder).

<details><summary>Linux</summary>

```bash
"${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
  --mca pml ob1 --mca btl vader,tcp,self \
  --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
  python -m mpi4py projects/lsst_y1/tests/data_vector/nonlimber_joint_refinement.py --mpi
```

</details>

<details><summary>macOS (arm)</summary>

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/lsst_y1/tests/data_vector/nonlimber_joint_refinement.py --mpi
```

</details>

**Step :five:**: Test the native setters of the tolerances, their
bit-for-bit round trip and the restoration of the production values.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  -k 'TestNonLimberTolerance and not stencil and not handoff and not svd_noise'
```

The output (excerpt):

```text
test_nonlimber.py::TestNonLimberTolerance::test_1_default_reproduces_native_chi2
  chi2 = 236.073638; production tolerances (gg, gs) = (0.001, 0.0002), expected (0.001, 0.0002)
PASSED
...
```

# Numerical accuracy in w0waCDM <a name="numerical_accuracy_w0wa"></a>

The checks of this group repeat two checks of the section
[Numerical accuracy in ΛCDM](#numerical_accuracy) with $`w_0`$ and
$`w_a`$ free. The w0wa Fisher region extends farther in $`\Omega_m`$
than the ΛCDM region, so settings that are accurate in ΛCDM need not
be accurate in w0waCDM.

1. Find the CosmoLike postprocessing settings at the 25 broad w0wa
   points, in the section
   [Native integration accuracy in w0waCDM](#cosmolike_postprocessing).
2. Test the MCMC settings with every other setting raised, the
   non-Limber cap and early exits included, in the section
   [Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy).

## Native integration accuracy in w0waCDM <a name="cosmolike_postprocessing"></a>

This section repeats the native integration check of the section
[Native integration accuracy in ΛCDM](#native_integration_accuracy)
with $`w_0`$ and $`w_a`$ free, for cosmic shear and 3×2pt with NLA,
at the 25 broad w0wa points. The focused points already pass at the
MCMC settings (the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy),
Table 15), so only the broad tail needs a postprocessing setting.
In w0waCDM the integration settings alone
do not bring every broad point below 0.2, so the scan also raises the
other CosmoLike settings: `accuracyboost`, `internal_accuracyboost`,
`lmax` and, for 3×2pt, the non-Limber cap. CAMB stays at the w0wa
example's MCMC settings in every candidate and in the reference, and
every candidate requests the same k range from CAMB (the product
`kmax_boltzmann` × `accuracyboost` is kept equal), so a difference
comes from CosmoLike alone.

**Table 13.** The largest Δχ² at the 25 broad w0wa points, with the
number of points at or above 0.2 in parentheses, for four settings: the
MCMC settings; the grid row that raises only the integration with the
smallest largest Δχ²;
`accuracyboost`, `internal_accuracyboost` and `lmax` raised together,
with the integration at its MCMC setting; and the selected
postprocessing setting. An integration setting is written as the
four values (`integration_accuracy`, `integration_accuracy_ss`,
`integration_accuracy_gs`, `integration_accuracy_gg`), as in Table 2.
Every setting the table does not name stays at its MCMC value, except
the early exits: every row that raises the non-Limber cap turns both
early exits off. For 3×2pt every grid row from integration level 3 up
lies within 10⁻⁵ of that row's value: the two remaining points
above 0.2 do not respond to more integration nodes. The reference
raises the integration to level 7 with multipliers (2, 2, 2),
`accuracyboost` to 3, `internal_accuracyboost` to 2, `lmax` to 200000
and, for 3×2pt, the non-Limber cap to 800 with both early exits off; the
finer reference raises the multipliers to 4, and the two differ by at
most 1.4×10⁻⁵ (shear) and 1.3×10⁻⁷ (3×2pt).
[Shear record](w0wa_accuracy/shear/cosmolike_postprocessing.txt) ·
[3×2pt record](w0wa_accuracy/3x2pt/cosmolike_postprocessing.txt)

| Settings (CAMB at the MCMC settings) | Cosmic shear, NLA | 3×2pt, NLA |
| --- | ---: | ---: |
| MCMC settings, integration (0, 1, 1, 1) | 26.90 (8) | 1.02 (10) |
| Integration only, the grid row with the smallest largest Δχ² (shear (3, 1, 1, 1); 3×2pt (7, 1, 1, 1)) | 5.74 (2) | 0.26 (2) |
| `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000, at integration (0, 1, 1, 1) | 29.0 (7) | 0.98 (9) |
| Selected: `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000 and integration (0, 4, 1, 1); for 3×2pt also the non-Limber cap at 400 with both early exits off | 0.088 (0) | 0.0088 (0) |

### Cosmologies and nuisance parameters <a name="native_w0wa_points"></a>

The w0waCDM checks use the points of the w0wa examples, drawn inside
the exact priors of example 4, with $`w_0`$ and $`w_a`$ varying with
the point (Figure 8):

- **25 focused points per probe** from that probe's w0wa Fisher matrix,
  drawn together in cosmology and nuisance parameters inside its joint
  95% region. Each Fisher matrix was computed with CAMB and HMCode2020
  at the ΛCDM fiducial
  $`(\Omega_m, 10^9A_s, w_0, w_a) = (0.3, 2.1, -1, 0)`$; its derivative
  steps passed the convergence check.
  Cosmic shear: [Fisher reference](../fisher_reference/mcmc_w0wa/shear/reference.json) ·
  [Coordinates](../fisher_reference/mcmc_w0wa/shear/focused_25_joint.txt).
  3×2pt: [Fisher reference](../fisher_reference/mcmc_w0wa/3x2pt/reference.json) ·
  [Coordinates](../fisher_reference/mcmc_w0wa/3x2pt/focused_25_joint.txt)
- **25 broad points per probe** drawn from the prior.
  [Cosmic shear coordinates](../fisher_reference/mcmc_w0wa/shear/prior_25.txt) ·
  [3×2pt coordinates](../fisher_reference/mcmc_w0wa/3x2pt/prior_25.txt)

This section scores the integration candidates at the broad points;
the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy) uses
both sets.

**Figure 8.** The 25 focused and 25 broad points of the
w0waCDM checks over the 68% and 95% regions of each probe's w0wa Fisher
forecast: cosmic shear in the lower triangle, 3×2pt in the upper
triangle. Shaded: what the prior excludes inside the axis ranges.
[Generator](plot_test_points.py)

<img src="figures/test_points_w0wa.png" width="900" alt="LSST Y1: focused and broad test points of the w0waCDM checks over the w0wa Fisher regions, cosmic shear below and 3x2pt above the diagonal">

### Finding the postprocessing CosmoLike settings in w0waCDM <a name="native_w0wa_scan"></a>

The scan walks its candidates in this fixed order:

1. the integration grid of the section
   [Finding the MCMC and postprocessing integration settings](#native_setting_scan);
2. one CosmoLike setting raised at a time: `accuracyboost` 2,
   `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000;
3. `accuracyboost` 3, `internal_accuracyboost` 2 and `lmax` 200000
   together, first at the MCMC integration (0, 1, 1, 1), then with each
   integration setting of the grid;
4. for 3×2pt, the non-Limber caps 400, 600 and 800, each with both
   early exits off, at the MCMC settings otherwise;
5. for 3×2pt, each of these caps, with both early exits off, together
   with `accuracyboost` 3, `internal_accuracyboost` 2, `lmax` 200000 and
   each integration setting of the grid.

The candidates that do not raise the cap keep the MCMC non-Limber cap
and early exits. The scan
keeps the first candidate, at least as strict as the MCMC settings,
with $`\Delta\chi^2 < 0.2`$ at every broad point; if none passes, the
candidate with the smallest largest $`\Delta\chi^2`$ (ties: the smaller
median, then the earlier candidate), with a warning.

**Conclusion.** In w0waCDM neither the integration settings nor the
other CosmoLike settings bring every broad point below 0.2 on their
own (Table 13). Together they do: `accuracyboost` 3,
`internal_accuracyboost` 2, `lmax` 200000 and integration (0, 4, 1, 1),
the same integration setting as in ΛCDM, give a largest Δχ² of 0.088
in shear; 3×2pt also needs the non-Limber cap at 400 with both early
exits off (largest 0.0088). Raising `accuracyboost`,
`internal_accuracyboost` and `lmax` without the integration leaves the
broad tail in place and can enlarge the worst distance (shear: from
26.90 to 29.0): the broad tail comes mainly from the line-of-sight
integration, which the integration-only row lowers to 5.74.
These are the CosmoLike postprocessing settings of Table 1, which takes
the CAMB settings from the section
[Limited N-random-models check in w0waCDM](#lcdm_w0wa_accuracy).

### Running the native integration check in w0waCDM <a name="cosmolike_postprocessing_running"></a>

Run every command from the `Cocoa/` folder with Cocoa activated
(`source start_cocoa.sh`), four OpenMP threads per MPI process and one
BLAS thread:

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

**Step :one:**: Score the integration candidates and the raised
CosmoLike settings at the 25 broad points (macOS launcher; on Linux
add `--mca pml ob1 --mca btl vader,tcp,self
--bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}"`).

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py \
  --probe shear --cosmolike-postprocessing --mpi
```

```bash
mpirun -n 2 --bind-to none python -m mpi4py \
  projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py \
  --probe 3x2pt --cosmolike-postprocessing --mpi
```

In an end-to-end run, `--resume DIR --from-step w0wa_cosmolike_post_shear`
(or `w0wa_cosmolike_post_3x2pt`) makes
[run_end_to_end.sh](run_end_to_end.sh) run this scan again in the run
folder `DIR`.

## Limited N-random-models check in w0waCDM <a name="lcdm_w0wa_accuracy"></a>

This check compares the MCMC prediction in w0waCDM with a refined
prediction, with every numerical setting raised (Table 14), the
non-Limber cap and early exits included. The check is limited in two
ways:

- it runs on cosmic shear and 3×2pt with NLA only: 2×2pt and TATT have
  no case here;
- `nonlimber_accuracyboost` stays at its MCMC value; the section
  [Radial grid density](#nonlimber_density) tests it in ΛCDM.

**The settings it tests.** The check starts from the ΛCDM numerical
setting: the numerical controls of the baseline copy of the ΛCDM
example, applied to w0wa parameters (it does not fix $`w_0`$ or
$`w_a`$). It then walks a ladder of stricter candidates, shortest run
time first, and scores each against the reference `finer`. The
candidate `high` differs from `finer` by at most $`3.3\times10^{-6}`$
(shear) and $`2.8\times10^{-5}`$ (3×2pt) at the 25 focused points, so
`finer` is converged at the scale of the 0.2 limit.

**Table 14.** Controls of the w0wa scan: the ΛCDM numerical setting
(`base`), the stricter candidates in ladder order, the stability
reference `high` and the scoring reference `finer`. The last two
columns apply to 3×2pt only (cosmic shear has no non-Limber terms), and
shear skips the two 3×2pt-only rows.

| Setting | Integration level (local ×) | `accuracy`<br>`boost` | `internal_`<br>`accuracyboost` | `kmax_`<br>`boltzmann` | `lmax` | CAMB<br>`AccuracyBoost`<br>`k_per_logint`<br>`kmax` | Non-Limber cap | Early exits gg/gs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `base` | 0 (×1) | 1 | 1 | 5 | 50,000 shear; 65,000 3×2pt | 1.05<br>10<br>10 | 225 | 0.001/0.0002 |
| `zero_early_exit` (3×2pt only) | 0 (×1) | 1 | 1 | 5 | 65,000 | 1.05<br>10<br>10 | 225 | off |
| `cap400` (3×2pt only) | 0 (×1) | 1 | 1 | 5 | 65,000 | 1.05<br>10<br>10 | 400 | off |
| `kmax10` | 0 (×1) | 1 | 1 | 10 | 50,000 shear; 65,000 3×2pt | 1.05<br>10<br>10 | 400 | off |
| `camb2` | 0 (×1) | 1 | 1 | 10 | 50,000 shear; 65,000 3×2pt | 2<br>50<br>50 | 400 | off |
| `high` | 10 (×1) | 3 | 2 | 40 | 200,000 | 2<br>50<br>50 | 400 | off |
| `finer` | 10 (×2) | 3 | 2 | 60 | 200,000 | 3<br>70<br>70 | 400 | off |

### Cosmologies and nuisance parameters <a name="lcdm_w0wa_points"></a>

The check uses the 25 focused and 25 broad points of the section
[Cosmologies and nuisance parameters](#native_w0wa_points) of the
native check in w0waCDM (Figure 8).

Figure 9 compares the focused points of the two models. The gray region
shows the visible part of the ranges $`-2<w_0\leq-0.01`$ and
$`-3\leq w_0+w_a<-0.4`$, and every point obeys $`0.2<\Omega_m<0.475`$.
The ΛCDM region is a point at $`(w_0,w_a)=(-1,0)`$ in the right panel.
[Plotted coordinates](figures/lcdm_w0wa_space_focused_points.npz)

**Figure 9.** The 25 ΛCDM and 25 w0wa focused points over each model's
Fisher ellipses.

![LSST Y1 ΛCDM and w0wa Fisher regions](figures/lcdm_w0wa_space.png)

### Results <a name="lcdm_w0wa_results"></a>

The MCMC setting must keep $`\Delta\chi^2 < 0.2`$ at every focused
point; the broad points show where a finished chain may need more
accurate postprocessing. For both probes the ΛCDM numerical setting
already passes at the focused points, so it is kept (Table 15).

**Table 15.** The selected w0wa settings at the 25 focused and 25 broad
points. The broad column gives the largest $`\Delta\chi^2`$ and, in
parentheses, the number of the 25 broad points at or above 0.2.

| Likelihood | Selected setting | 25 focused: largest $`\Delta\chi^2`$ | 25 broad: largest $`\Delta\chi^2`$ (points ≥ 0.2) |
| --- | --- | ---: | ---: |
| Cosmic shear | the ΛCDM numerical setting | 0.0091 | 28.83 (8) |
| 3×2pt | the ΛCDM numerical setting | 0.016 | 1.04 (10) |

The scan also allows an **affordable upgrade**: a stricter candidate
replaces the base when it adds less than 10%, or less than 0.01 s, per
evaluation in both CosmoLike and CAMB time (on ten paired points) and
lowers the median $`\Delta\chi^2`$ of the focused or the broad rows by
at least 0.1. No candidate qualified for either probe. The timings
cover CosmoLike and CAMB, not the whole Cobaya step.

The candidate `high` of Table 14, the source of the CAMB keys and
`kmax_boltzmann` of the postprocessing setting in Table 1, brings the
largest broad $`\Delta\chi^2`$ to 0.0024 in shear and
$`3.3\times10^{-4}`$ in 3×2pt:
raising the other settings together with the integration closes the
broad tail that integration alone leaves open (the section
[Native integration accuracy in w0waCDM](#cosmolike_postprocessing)).
[Shear scores](w0wa_accuracy/shear/results.json) ·
[Shear ΛCDM-setting broad scores](w0wa_accuracy/shear/base_broad_results.json) ·
[Shear paired times](w0wa_accuracy/shear/timing.json) ·
[3×2pt scores](w0wa_accuracy/3x2pt/results.json) ·
[3×2pt ΛCDM-setting broad scores](w0wa_accuracy/3x2pt/base_broad_results.json) ·
[3×2pt paired times](w0wa_accuracy/3x2pt/timing.json)

**Figure 10.** Distances of the ΛCDM and w0wa MCMC predictions from the
`finer` reference at the broad and focused points of each model, in
the $`\Omega_m`$–$`10^9A_s`$ and $`A_1^1`$–$`A_1^2`$ planes. Squares
show the w0wa broad points at the `high` candidate of Table 14, the
source of the postprocessing CAMB keys.

![LSST Y1 ΛCDM and w0wa 3×2pt accuracy](w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png)

The planes and the $`\Delta\chi^2`$ color scale follow Figure 4 (the
section [Results](#nmodels_results)).

### Running the limited N-random-models check in w0waCDM <a name="lcdm_w0wa_running"></a>

Run every command from the `Cocoa/` folder with Cocoa activated
(`source start_cocoa.sh`), four OpenMP threads and one BLAS thread:

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        NUMEXPR_NUM_THREADS=1

The saved Fisher banks and paired timings are committed inputs. Each
score command checks the determinism record of its probe before
evaluating the 25 focused and 25 broad points.

**Step :one:**: Redraw Figure 9 from the saved points.

```bash
python projects/lsst_y1/tests/data_vector/plot_lcdm_w0wa_space.py
```

**Step :two:**: For each probe, check the settings and the determinism
of repeated evaluations, score the candidates, then score the ΛCDM
setting on the same 25 broad points.

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe shear --preflight
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe shear --run
python projects/lsst_y1/tests/data_vector/score_w0wa_broad_baseline.py --probe shear
```

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe 3x2pt --preflight
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe 3x2pt --run
python projects/lsst_y1/tests/data_vector/score_w0wa_broad_baseline.py --probe 3x2pt
```

**Step :three:**: Draw Figure 10 from the saved records.

```bash
python projects/lsst_y1/tests/data_vector/plot_lcdm_w0wa_accuracy.py
```

To plot a run in another folder, pass its `results.json` to
`--w0wa-record` and give `--output`; the baseline broad scorer accepts
the same `--output`. The separate `--retime` mode refreshes the paired
costs; it is not part of this order, because the scoring run reads the
committed timing record.

# Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

The hybrid emulator, EMUL2, replaces CAMB in the likelihood:
neural-network emulators supply the distances, the matter power, the
sound horizon and $`\sigma_8`$. A chain run with EMUL2 is only as good
as the emulated prediction, so this test evaluates EMUL2 and CAMB at
the same saved points and reports the distance $`\Delta\chi^2`$
between the two predictions. Every [focused point](#the_tests) keeps
that distance below 0.2 for both probes; the broad points are reported
with their distances.

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a CAMB prediction at 25 broad and 25 focused
points per probe. Each point sets the cosmology and the nuisance
parameters together. Both predictions use the same $`H_0`$, HMCode2020
prescription, mask and survey precision. The selected
likelihoods use the total matter power. Differences come from the
emulated physics, the wavenumber range and the extrapolation beyond
it.

<!-- hybrid-emulator figure -->

## Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis limits of Table 16 and the emulator support cuts (the
parameter range in which the emulators were trained). Saved points and
plots keep the ranges recorded when they were made.

**Table 16.** Analysis limits of the comparison points, with the EMUL2
caps on the dark-energy parameters.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2; EMUL2 cap w₀ ≥ −1.35 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4; EMUL2 cap w₀ + wₐ ≤ −0.7 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

The two saved benchmarks, shear and 3×2pt
([Benchmarks and the physics guard](#emulator_benchmarks)), also
include the support caps of the EMUL2 examples.
The test adds them to the same box of allowed values:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

So the Fisher matrix, its bounded samples, the contours and the focused
points stay inside the emulator range. The other sampled parameters
keep the project priors. The test refuses a supplied point table with a
row outside the box, caps included.

The test lists rows outside the other EMUL2 support cuts, or with CAMB
$`\sigma_8`$ outside $`[0.6, 1.0]`$, as unscored. A supplied row keeps
its coordinates and status. Users can check new draws for a calibration
against these limits before they save the sample.

## Saved comparison figures <a name="emulator_figures"></a>

The Fisher contours of Figures 11 and 12 marginalize the nuisance
parameters.

Both benchmarks use the MCMC settings of the examples (the section
[Summary of recommended settings](#recommended_settings)
and the appendix section
[FAQ: Which CAMB settings do the checks use?](#camb_baseline)), with the early-exit
tolerances of each example.
All 100 pairs of predictions at matched coordinates were finite and
inside the support cuts.

Each row of Table 17 contains 25 draws: broad from the whole prior,
focused from the bounded Fisher sample near the fiducial.

**Table 17.** Distance between the EMUL2 and CAMB predictions at the
same MCMC settings.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.19 | 7.53 | 13 | 21 |
| Shear, focused | 0.02 | 0.09 | 25 | 25 |
| 3×2pt, broad | 0.61 | 3.78 | 3 | 15 |
| 3×2pt, focused | 0.08 | 0.15 | 25 | 25 |

The distances are differences between EMUL2 and CAMB at the same MCMC
settings; the native check of the section
[Native integration accuracy in ΛCDM](#native_integration_accuracy), by
contrast, changes only the integration settings.
[Prediction distances, table hashes and figure inputs](figures/emulator_precision.json)

**Figure 11.** Distances between the EMUL2 and CAMB cosmic-shear
predictions at 25 broad and 25 focused points.

![LSST Y1 cosmic-shear EMUL2 prediction distances](figures/emulator_precision.png)

**Figure 12.** Distances between the EMUL2 and CAMB full 3×2pt
predictions at 25 broad and 25 focused points.

![LSST Y1 3×2pt EMUL2 prediction distances](figures/emulator_precision_3x2pt.png)

<!-- end hybrid-emulator figure -->

## Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

The pytest version of the comparison lives in `test_emul2.py`; the
scripts, figures and run folders call this test E5. It reads the saved `benchmark.yaml` for [cosmic shear](../fisher_reference/)
or [full 3×2pt](../fisher_reference/3x2pt/). The benchmark fixes the
likelihood, the data selection, the sampled parameters, the fiducial
and the MCMC numerical settings.

**Physics guard.** Each benchmark contains the CAMB block of its
example: plain `mead2020` with `nnu: 3.046` and
`standard_neutrino_neff: 3.046`. Before building any model, the
comparison, the FoM screen (the section
[FoM convergence](#fom-convergence)) and the regeneration (the section
[Regenerating the saved reference](#fisher_reference_regeneration))
refuse a benchmark whose
CAMB block is different. The comparison also refuses a saved reference, or a
focused table taken from one, if its recorded physics is different or
missing. The error message names the file, each difference and the
regeneration command.

The [shear](../fisher_reference/calibration_provenance.json) and
[3×2pt](../fisher_reference/3x2pt/calibration_provenance.json) records
identify the source YAML by its checksum and check its effective prior
bounds against the installed benchmark.

The shear calibration uses 705 data rows that pass the mask and 19
parameters with derivatives. The full 3×2pt calibration uses 959 rows
and 29 parameters. Each uses its own precision matrix and nuisance
priors. For clustering, the bounded Fisher samples also apply the five
joint amplitude–bias cuts of the 3×2pt example. The NLA model has no
response to the TATT-only parameters.

Each probe reads its own `prior_25_joint.txt` and `focused_25_joint.txt`.
The NLA calibration fixes the three TATT-only coefficients. The [shear
record](../fisher_reference/joint_points.json) and [3×2pt
record](../fisher_reference/3x2pt/joint_points.json) identify the broad
seeds and the rows of the bounded sample that each point came from. In
advisory mode, the comparison still needs CAMB predictions and at least
one valid pair. It saves both vectors and reports the points above the threshold
($`\Delta\chi^2 = 1`$ by default).

[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

## Running the comparison <a name="emulator_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated. By
default, the comparison uses the installed emulator weights. To test
other weights, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`. That
checkout must contain `emulmps/w0wa_mead2020/emulator_mead2020.keras`
and its `metadata.joblib`.

**Step :one:**: Before a comparison, run the YAML, provider and
point-table checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_emul2.py \
  -k 'TestEmul2YamlsUseOnlyEmulators or test_emul2_runtime_providers or TestBenchmarkTables'
```

The output (excerpt):

```text
test_emul2.py::TestEmul2YamlsUseOnlyEmulators::test_numbered_emul2_theory_uses_only_emulators
PASSED
...
================ 9 passed, 5 deselected, 32 warnings in 19.20s =================
```

The runtime check prints each YAML, the Cobaya theory block that
provides each quantity, a positive $`\sigma_8(0)`$ and the OpenMP
thread counts. Both evaluations must use the configured threads. A
provider failure names the theory connection to inspect; a table
failure names an invalid coordinate or sample count.

**Step :two:**: Set the four OpenMP threads and single BLAS thread of
[Running the tests](#run_tests).

**Step :three:**: Run one of these alternatives.

- Pytest

      python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_emul2.py -k e5

- Serial

      python projects/lsst_y1/tests/compare_emulator_camb.py --advisory \
        --output projects/lsst_y1/chains/emulator_check/shear

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/lsst_y1/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/compare_emulator_camb.py --mpi --advisory

The options of the driver do the following:

- `--probe 3x2pt`: run the full 3×2pt comparison. In the serial
  command, also change the output directory from `emulator_check/shear`
  to `emulator_check/3x2pt`.
- `--advisory`: remove it to enforce the threshold $`\Delta\chi^2 < 1`$.
- `--limit`: set another threshold.
- `--models` and `--seed`: draw a custom set of points.

The comparison plot shows the saved 68% and 95% bounded Fisher
contours, with the nuisance parameters marginalized. The saved
reference records the Fisher matrix, priors, fiducial and data
selection.

- `--fisher-reference`: select another saved reference directory.
- `--no-fisher`: show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

**Step :one:**: Redraw the serial run of
[Running the comparison](#emulator_running) from its saved points,
distances and contours.

```bash
python projects/lsst_y1/tests/compare_emulator_camb.py --plot-only projects/lsst_y1/chains/emulator_check/shear
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark. It runs the quick FoM screen of the section
[FoM convergence](#fom-convergence)
and draws bounded Fisher samples. With the standard number of samples,
it writes `prior_25_joint.txt` and `focused_25_joint.txt` tables, with
every coordinate named, to the output directory. The point tables in
the repository keep the selection recorded in each probe's
`joint_points.json`; the hybrid-emulator comparison reads these rows
directly.

`reference.json` records the physics of the run and how the run drew
both tables. The calibration does not accept `--ladder`, the
`check_fom_convergence.py` option that selects a named accuracy ladder
for the quick screen. It generates
its own tables.

Use the activated `Cocoa/` directory and the thread settings of
the section [Running the FoM checks](#fom_running). The commands below use the macOS
launcher. On Linux, use the `mpirun` options of that section.

**Step :one:**: Compute a candidate reference for one probe.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe shear --save-fisher-contours \
        --output projects/lsst_y1/chains/fisher_reference_candidate/shear

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt --save-fisher-contours \
        --output projects/lsst_y1/chains/fisher_reference_candidate/3x2pt

The run writes the candidate to `reference/` inside the output folder.
It does not change `tests/fisher_reference/`. The end-to-end run does not
run this calibration; with `RECOMPUTE_FISHER_SUMMARIES=1` it recomputes
the Fisher-focused region with `tests/fisher_region.py compute`.

**Step :two:**: Before installing the contour files, check the candidate
calibration against the physics, data selection and priors of the
probe. Keep the saved joint comparison points and their provenance
records as they are.

# FoM convergence <a name="fom-convergence"></a>

A Fisher forecast estimates parameter constraints from
finite-difference derivatives of the data vector, and the figure of
merit (FoM) condenses one forecast into one number
([What the FoM measures](#fom_definition)). A derivative subtracts
nearby predictions, so numerical steps that the likelihood tolerates
can still bias it; the Fisher settings are therefore selected
separately from the MCMC settings. A setting is accepted when the
remaining, more accurate rungs of the ladder change every estimated
FoM by less than 1%.

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the bold row of Table 19. The ladder of Table 19
is a sequence of increasingly accurate settings, one per table row,
starting from the ΛCDM example settings. Table 18 compares the bold row
with the examples.

**Table 18.** Controls of the ΛCDM examples (MCMC) and of the Fisher
forecasts.

| Control | ΛCDM examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 4 |
| CosmoLike `nonlimber_accuracyboost` | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 3×2pt 0.001, 0.0002; shear 0.0001, 0.0001 | off (0, 0) |

**How the Fisher setting differs from the examples.** The Fisher
setting raises the CosmoLike and CAMB settings together (Table 18). It
also turns the non-Limber early exit off for every derivative: a switch
multipole that moves with the parameters puts steps into the
finite-difference derivatives
(the section
[The non-Limber to Limber transition](#nonlimber_projection)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every derivative turns both early
exits off and keeps the non-Limber cap at 225. All local multipliers
stay at 1. The native multipole tables extend to 50,000 for cosmic
shear and 65,000 for 3×2pt. CAMB requests a maximum transfer wavenumber of 10 Mpc⁻¹ in every row,
and the likelihood requests `accuracyboost` × `kmax_boltzmann`
(= 5 Mpc⁻¹; the appendix
section [FAQ: Which CAMB settings do the checks use?](#camb_baseline)).
The larger request wins, so the effective limits are 10, 10, 15 and
20 Mpc⁻¹, in table order.
[FoM driver](../check_fom_convergence.py) · the section
[The non-Limber to Limber transition](#nonlimber_projection)

## FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks the three FoM targets of Table 20 separately (the
section [What the FoM measures](#fom_definition)).

In Table 19, the CAMB column gives `AccuracyBoost` / `k_per_logint`.
The last two columns give the largest absolute estimated FoM change
relative to the previous row, over the three targets.

**Table 19.** The FoM ladder. The bold row is the Fisher setting.

| CosmoLike `accuracyboost` | Integration level | CAMB | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | — | — |
| **2** | **4** | **2/50** | **8.7×10⁻³%** | **0.045%** |
| 3 | 5 | 3/75 | 3.1×10⁻³% | 3.5×10⁻³% |
| 4 | 6 | 4/100 | 4.5×10⁻⁴% | 2.0×10⁻⁴% |

Both probes select **`accuracyboost` 2, integration level 4** for
forecasts. The next two rows change every estimated FoM by less than
1%. A column here is the derivative of the data vector with respect to
one parameter. The shear check refines seven of its 14 numerical
columns and computes five extra shear-calibration columns analytically.
The 3×2pt check refines five of its 29 numerical columns. The check
does not constrain smooth shifts of the derivatives or the noise in the
columns it does not refine.

At the selected settings, a comparison evaluated the notebook and
likelihood predictions at five $`\Omega_{\rm m}`$ values spaced by
0.0075. The comparison subtracted the central prediction of each
implementation. The largest full-covariance distance was then 0 for
both probes: the two implementations returned the same stencils. Both
notebook wrappers restored the MCMC level-0 predictions bit for bit.
The bounded contours of the hybrid-emulator comparison use a separate
calibration.
[Forecast settings and per-target results](../fisher_reference/forecast_accuracy.json)

The forecast samples $`(w_0,w_0+w_a)`$, and the notebooks use
$`(w_0,w_a)`$; the derivative stencils point in different directions
in the two coordinate systems (the section
[What the FoM measures](#fom_definition)).

## What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters while the nuisance parameters
vary. It is the inverse area scale
$`1/\sqrt{\det C_{\mathrm{pair}}}`$. Here $`C_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix for that pair, with
nuisance parameters marginalized in the Gaussian approximation. Each
run reports the three targets of Table 20 from the same Fisher matrix.

**Table 20.** The three FoM targets.

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

The sampled pair $`(w_0, w_0+w_a)`$ has the same ellipse area as
$`(w_0, w_a)`$. The ΛCDM target fixes the dark-energy pair at the
fiducial, so it needs a fiducial with $`w_0=-1`$, $`w_a=0`$. The
standard forecast runs at the Evaluate fiducial and removes the
dark-energy rows and columns before inverting the Fisher matrix. The
contour calibration of the hybrid-emulator comparison uses its own
fiducial, $`w_0=-0.9`$, $`w_a=0`$, and reports only the first two
targets.

Gaussian priors add their curvature to the Fisher matrix. Prior
bounds limit where the stencil points can go.

**Mechanism.** The test computes every derivative at the baseline
settings, with a five-point stencil. To estimate the numerical noise, it
takes the fourth difference of the five predictions of each derivative.
By default, the step is 2.5% of the fiducial value when that value is
nonzero, and one tenth of the proposal width when it is zero. Both
benchmarks use an absolute step of $`2\times10^{-4}`$ for the photo-z
shift of source bin 5, `LSST_DZ_S5`. All steps fit inside the priors.

## Why one full Fisher calculation is enough <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and make a forecast too tight. Let $`D`$ contain the
derivatives of the predicted data vector with respect to all
cosmological and nuisance parameters. With data covariance $`C`$ and
Gaussian-prior precision $`P`$, the baseline calculation gives
$`F_0=D^{\mathrm{T}}C^{-1}D+P`$, $`S=F_0^{-1}`$ and
$`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$ denotes the
dark-energy pair. Taking its 2×2 block from the **full inverse** $`S`$
includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathrm{T}}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac{1}{2}\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the dark-energy pair.

Noise therefore matters most in the derivatives with large weights
$`R_j^2\sigma_j^2`$. The test refines only those selected
derivatives at each higher setting.

The estimate assumes that the derivative errors have zero mean and are
uncorrelated. At each setting $`q`$, it adds the noise estimates of the
selected columns, weighted by the inverse covariance, to the diagonal
of the full baseline Fisher matrix:

```math
F_q \simeq F_0 + \mathrm{diag}(a_q), \qquad S_q = F_q^{-1}.
```

The reported ratio evaluates
$`\mathrm{FoM}[F_0+\mathrm{diag}(a_q)]/\mathrm{FoM}[F_0+\mathrm{diag}(a_0)]`$
directly. The numerator uses the noise estimates at the refined
settings; the denominator uses the same columns at the baseline
settings. Only the baseline needs all derivatives. A small change of
the ratio shows convergence within the noise model. It does not
constrain smooth shifts or errors in the columns that the test did not
refine.

## Quick screen <a name="fom_quick_screen"></a>

The quick screen runs the default short global ladder for both probes.
The radial boost (`nonlimber_accuracyboost`) stays fixed. The targets
and fiducials are those of the section
[What the FoM measures](#fom_definition).

## Non-Limber early exits inside a derivative stencil <a name="fom_stencil"></a>

The non-Limber early exit (the section
[The non-Limber to Limber transition](#nonlimber_projection)) can
move by one block of multipoles between two nearby parameter values. A
Fisher derivative then picks up a step that is not physics. On the
[3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml)
($`w(a)=w_0+w_a(1-a)`$ around $`w_0=-0.9`$, $`w_a=0`$), the test
evaluates a five-point stencil in $`w_0`$, $`w_a`$ and the bias of the
highest lens bin, and takes the fourth difference of the predictions.
An early-exit switch inside the stencil shows up there. Pass: the
norm divided by $`\sqrt{70}`$ stays below 0.002, and rank-five SVD
stays within 15% (plus $`10^{-6}`$) of FKEM at the same cap.

**Table 21.** Stencil check: fourth-difference norm divided by
$`\sqrt{70}`$, level 0, both exits off (bound 0.002).
[Record](figures/nonlimber_stencil_level0.json)

| Engine, cap | $`w_0`$ | $`w_a`$ | $`b_5`$ |
| --- | ---: | ---: | ---: |
| FKEM, 225 | $`5.9\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`6.3\times10^{-13}`$ |
| FKEM, 200 | $`6.4\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`6.5\times10^{-13}`$ |
| SVD rank 5, 200 | $`6.9\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`6.4\times10^{-13}`$ |
| FKEM, 150 | $`6.4\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`7.0\times10^{-13}`$ |
| SVD rank 5, 150 | $`6.4\times10^{-4}`$ | $`1.5\times10^{-3}`$ | $`6.9\times10^{-13}`$ |

## Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated.

**Step :one:**: Check the Fisher arithmetic without CAMB, on synthetic
matrices and data vectors.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_fisher_noise.py
```

The output (excerpt):

```text
test_fisher_noise.py::test_toy_example_of_the_note
  toy: R_o^2 = 0.333333, first order 0.05 against exact ratio 1.0408
PASSED
...
============================== 13 passed in 1.46s ==============================
```

For a worked 3×3 matrix, the test prints the first-order estimate and
the exact FoM ratio. With synthetic noise, the mean estimated variance
divided by the injected variance should be consistent with 1. For a
smooth vector, halving the stencil spacing should reduce the
fourth-difference estimate by a factor of 16.

The same file checks the exact shear-calibration derivatives against
five-point evaluations. It also checks bounded Gaussian draws, including
a coupled amplitude cut. These assertions test the estimator; the next
sections measure the numerical forecast itself.

**Step :two:**: Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores \
        OPENBLAS_NUM_THREADS=1 \
          OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :three:**: Reproduce the shear forecast at the Evaluate fiducial.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/lsst_y1/chains/fom_ladder/shear

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe shear --output projects/lsst_y1/chains/fom_ladder/shear

**Step :four:**: Reproduce the 3×2pt forecast with the same short
global ladder.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/lsst_y1/chains/fom_ladder/3x2pt

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt \
        --output projects/lsst_y1/chains/fom_ladder/3x2pt

Each run writes its derivative settings, selected columns and
estimates to `fisher/fom_accuracy.tsv` and to the settings files next
to it.

**Run the stencil check** (the section
[Non-Limber early exits inside a derivative stencil](#fom_stencil)):
the fourth-difference norm for $`w_0`$, $`w_a`$ and `LSST_B1_5`, with
FKEM and rank-five SVD.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  -k 'TestNonLimberTolerance and (stencil or handoff or svd_noise)'
```

# Frozen regression and likelihood checks <a name="frozen_regression"></a>

These checks catch unintended changes to the predictions. The frozen
regression tests evaluate each example at fixed parameters and compare
its χ² with the value stored in `tests/frozen/` (the section
[Test snapshots](#test_snapshots)). The
likelihood check computes the 3×2pt χ² again with numpy, from the mask,
data vector and covariance, to confirm that the compiled likelihood
applies the mask and inverts the covariance correctly.

## Running the frozen regression and likelihood checks <a name="frozen_regression_running"></a>

Use the activated `Cocoa/` directory and the thread settings in the
section [Running the tests](#run_tests).

**Step :one:**: Run the twelve frozen regression tests for cosmic
shear, 2×2pt and 3×2pt.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_examples.py
```

The output shows two comparisons for each test:

- the frozen fit χ² and the fit χ² of this run at the same parameters,
  with an allowed drift $`\lvert\Delta\chi^2\rvert < 0.2`$;
- the fit χ² of the fiducial evaluated on its own and after nine other
  points, with an allowed drift $`\lvert\Delta\chi^2\rvert < 10^{-4}`$.

A failure of the second comparison means that the result depends on the
order of the evaluations.

The output (excerpt):

```text
test_examples.py::TestExample1CosmicShear::test_1_chi2_matches_frozen_reference
  evaluating the fiducial point ...
------------------------------------------------------------------
TEST 1: example1 (cosmic shear, NLA) chi2 vs frozen reference
  chi2 (this run)     = 0.006802
  frozen reference    = 0.006802
  |delta chi2|        = 0.000000   (limit: < 0.2)
  -> OK
    ...
PASSED
...
======================== 12 passed in 147.37s (0:02:27) ========================
```

**Step :two:**: Check the mask and the likelihood calculation
independently.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_native_likelihood.py
```

The output (excerpt):

```text
test_native_likelihood.py::test_mask_data_and_quadratic_form
PASSED
...
============================== 2 passed in 5.41s ===============================
```

The test reads the mask, the data vector and the covariance named in
the frozen 3×2pt `.dataset` file. It keeps the rows that pass the mask
and solves $`C\,x = r`$ with numpy for a known residual $`r`$. The
compiled likelihood must give the same
$`\chi^2 = r^{\mathsf T} C^{-1} r`$. A reader that inverts the full
covariance, instead of the block of kept rows, fails the test.

A second check scores the theory vector returned by the likelihood
again and requires the same Cobaya log-likelihood at that point.

# The sector-ladder cache check <a name="cache_ladder"></a>

Between evaluations, CosmoLike reuses the internal tables whose input
parameters did not change instead of rebuilding everything, and a
reuse bug returns a prediction that belongs to an earlier parameter
point. This check requires exact cache behavior: every parameter step
must change the prediction, and the same ladder walked in reverse must
reach the same final vector bit for bit. The CosmoLike core README
explains the shared mechanism in its section
[The sector-ladder cache check](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder).

CosmoLike keeps the tables computed for each group of parameters (a
"sector"). It rebuilds a table only when its group changes. The test
walks a "sector ladder" in one process. A sector ladder is a sequence of
parameter changes with three steps in each sector (cosmology, intrinsic
alignment, source photo-z shifts, lens photo-z shifts and shear
calibration).

A second model walks the ladder in reverse order. After a step that
changes every sector at once, a return to the final point must
reproduce the stored vector and $`\chi^2`$.

Each shear-calibration step must rescale the prediction by the factor
$`(1+m_i)(1+m_j)`$, with a relative error of at most $`10^{-12}`$.
Here $`m_i`$ and $`m_j`$ are the multiplicative shear calibrations of
source bins $`i`$ and $`j`$. Setting the parameters to the values they
already have must keep the vector the same bit for bit.

**Table 22.** The two 3×2pt models of the sector ladder.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | frozen `example2` (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | frozen `example2` with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

## Running the sector-ladder cache check <a name="cache_ladder_running"></a>

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step :one:**: Run the cache checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

As an alternative to Step :one:, run only the NLA case:

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

The output (excerpt):

```text
test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
  example2, NLA: forward parameter order. Cobaya caching is bypassed; native caches are tested.
    changing As_1e9, H0, omegam
      step 1: PASS data vector changed after the parameter update
      step 2: PASS data vector changed after the parameter update
    ...
PASSED
========================= 1 passed in 63.52s (0:01:03) =========================
```

# Setting sequences <a name="setting_sequences"></a>

Interactive work, a notebook for example, changes settings on an
already initialized likelihood instead of restarting Python, and a
missed internal reset would then leave part of the prediction at the
old setting. This check requires bit-for-bit agreement with a clean
start for every supported change, and a clear refusal for every change
the loaded data layout cannot survive. The CosmoLike core README
explains the shared mechanism in its section
[Setting sequences](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences).

The comparison runs against a new process that saw only the final
settings, and a refusal must print a message that names the required
reinitialization.

The sequences start from the cosmic-shear example (five source bins)
and the 3×2pt example (five lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the cosmic-shear model
and check that a second model in the same process starts from its own
settings.

**Native table ownership.** A loaded table belongs to the configuration
that installed it: after a switch, the prediction must stay valid or
the native code must stop with a message that names the fix. The
ownership check runs eight
transitions, each in its own worker process, for loaded survey data,
angular bins, baryon principal components and FAST-PT tables.

## Running the setting sequences <a name="setting_sequences_running"></a>

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step :one:**: Run the setting sequences.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_cache_consistency.py \
  -k "TestSettingSequences"
```

Each `change` line gives the operation and its arguments. For a
supported change, the line with the number of entries and
`in-process == fresh` compares the vector with that of a separate
process at the same setting. A rejected change passes only when the
child process exits with an error and prints the required message. The
summary prints that message.

For example, the source-bin sequence reports:

```text
step 2: 1872 entries, in-process == fresh
PASS step 2: exact equality, no numerical tolerance
step 3: 1300 entries, in-process == fresh
PASS step 3: exact equality, no numerical tolerance
```

Here the number of source bins goes back from six to five.

To list the exact pytest node IDs that can be selected, without
evaluating a model, run:

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/lsst_y1/tests/data_vector/test_cache_consistency.py
```

The output (excerpt):

```text
data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_tatt
data_vector/test_cache_consistency.py::TestSettingSequences::test_S10_second_model_after_initial_setup
...
13 tests collected in 0.01s
```

The empty `addopts` turns off the default verbose options of the
project for the listing. To run one test, copy a printed
`file::class::method` after `pytest -s -v`, with the project path of
Step :one:.

**Step :two:**: Run the eight transitions of the ownership check.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_cache_transitions.py::test_native_cache_transition
```

The output (excerpt):

```text
test_cache_transitions.py::test_native_cache_transition[data-]
  PASS data: all reset and restoration assertions passed
PASSED
...
============================== 8 passed in 45.07s ==============================
```

Each case name is printed in brackets. Valid round trips must exit
with status zero. Wrong bin edges, missing baryon components and
out-of-date FAST-PT tables must exit with status 1 and print the
message for that case. The pass line says which outcome the test checked.

# The photo-z convention checks <a name="photoz_conventions"></a>

A photo-z (photometric redshift) is a galaxy redshift estimated from
broadband colors, and the analysis reads the resulting source and lens
redshift distributions $`n(z)`$ from tabulated files. Those files do
not state where each tabulated value sits inside its bin or how to
interpolate between rows, so the code fixes these conventions, and
this check measures how much each alternative convention moves the
prediction. The interpolation alternatives sit far below the survey
precision; only the half-bin shift of the z-column reading matters.
The CosmoLike core README explains the shared mechanism in its section
[Photo-z convention checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz).

The test changes one convention for reading the source and lens
redshift distributions and compares the prediction with the default
using $`\Delta\chi^2`$. The cosmology and nuisance parameters stay
fixed. Restoring the default must recover the original vector bit for
bit in the same process. Table 23 lists the conventions.

**Table 23.** Redshift-distribution conventions: the default and the
tested alternatives.

| Setting | LSST Y1 default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

By default, the code reads the z column of the n(z) files as left bin
edges. It therefore places each tabulated value at the center of its
bin. The sample-point alternative places each value at the listed
redshift, half a bin width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again (Table 24).

**Table 24.** Fit χ² of the default convention and distance of each
alternative from it, at the frozen cosmic-shear fiducial.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 6.8\times10^{-3}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 6.6\times10^{-4}`$ |
| Steffen | $`\Delta\chi^2 = 1.7\times10^{-5}`$ |
| Z_MID | $`\Delta\chi^2 = 2.60`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

**Figure 13.** Change of the cosmic-shear prediction when the code
reads the z column of the n(z) files as sample points (`Z_MID`) instead
of left bin edges (`Z_LOW`).

![The Z_LOW vs Z_MID reading of the n(z) z column](figures/photoz_zmid_dxi.png)

**Figure 14.** Change of the cosmic-shear prediction with linear and
Steffen interpolation of n(z), against the cubic spline.

![Linear and Steffen n(z) interpolation vs cubic spline](figures/photoz_interp_dxi.png)

## Redshift-table state <a name="nz_cache_roundtrip"></a>

The round-trip check runs on synthetic redshift histograms, without
CAMB. It changes one reading convention, reconstruction or
interpolation choice at a time; the sampled curves and their bin means
must update, and restoring the choice must recover the original values
bit for bit.

## Running the photo-z convention checks <a name="photoz_running"></a>

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step :one:**: Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

The output (excerpt):

```text
test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
  chi2 report (example1, NLA):
    default: chi2 = 0.006802 (frozen reference 0.006802)
    linear  : chi2 = 0.006208, delta^T C^-1 delta vs default = 6.574515e-04
    steffen : chi2 = 0.006562, delta^T C^-1 delta vs default = 1.662390e-05
    Z_MID   : chi2 = 2.646327, delta^T C^-1 delta vs default = 2.599390e+00
PASSED
============================== 1 passed in 13.15s ==============================
```

**Step :two:**: (optional) Regenerate Figures 13 and 14 in a new
output folder, which keeps the published images intact.

```bash
python projects/lsst_y1/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/lsst_photoz
```

- The command writes `/tmp/lsst_photoz/photoz_zmid_dxi.png` and
  `/tmp/lsst_photoz/photoz_interp_dxi.png`.
- Without `--output-dir`, it overwrites the two published PNGs in
  `tests/data_vector/figures/`.

The command builds four NLA cosmic-shear models at the same frozen
fiducial: the default cubic spline with left bin edges, the
sample-point (`Z_MID`) reading, linear interpolation and Steffen
interpolation. Each panel compares one pair of source bins with the
default prediction. The command does not save the prediction vectors.
Each figure run therefore evaluates the models again.

**Run the redshift-table state checks** (the section
[Redshift-table state](#nz_cache_roundtrip)).

**Step :one:**: Run the synthetic histogram checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nz_cache_roundtrip.py
```

The output (excerpt):

```text
test_nz_cache_roundtrip.py::test_zmid_convention_round_trip[False-0-3]
PASSED
...
============================== 16 passed in 0.27s ==============================
```

Each test name gives the choice under test, and each pass line names
the restored convention or interpolation.

As an alternative to Step :one:, the next command runs only the
histogram-plus-Akima reconstruction on uniform and irregular redshift
bins:

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nz_cache_roundtrip.py::test_histogram_reader_refinement
```

The output (excerpt):

```text
test_nz_cache_roundtrip.py::test_histogram_reader_refinement[False-3]
  PASS uniform histogram: preparation factor 3, lookup refinements agree at rtol=atol=2e-13; requested thread limits 1 and 8 give exactly equal results
PASSED
...
============================== 6 passed in 0.15s ===============================
```

Its six cases compare 2,001 evaluation points. Each pass line
gives the bin spacing and the preparation factor. A finer lookup table
must agree within relative and absolute tolerances of
$`2\times10^{-13}`$. Going from one OpenMP thread to the configured
thread count must give exactly equal arrays.

# Baryonic feedback checks <a name="baryon_checks"></a>

Baryonic feedback is the change of the small-scale matter power by
gas processes in halos, which the likelihood represents with optional
feedback models. These checks measure the numerical error of the MCMC
settings with each feedback model turned on, and they confirm that
each feedback prediction still equals its frozen value. The CosmoLike
core README explains the shared mechanism in its section
[Baryonic feedback: accuracy and drift](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons).

The test script labels the accuracy checks BF and the drift tests BD.

The suppression-table check applies an external
suppression table to the nonlinear power. It checks that the linear
power stays the same and that clearing the table restores the
nonlinear power of the default calculation.

## Running the baryonic feedback checks <a name="baryon_running"></a>

**Step :one:**: Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

The output (excerpt):

```text
test_matter_power.py::TestBaryonAccuracyAdvisory::test_bf0_one_knob_at_a_time
  building the default model (spk akino) ...
  evaluating (writes the synthetic vector) ...
  building the pushed model (accuracyboost 1->3) ...
  evaluating against the synthetic vector ...
    ...
PASSED
...
================= 8 passed, 17 deselected in 250.87s (0:04:10) =================
```

**Step :two:**: Check the frozen feedback predictions and the external
suppression table.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"
```

The output (excerpt):

```text
test_matter_power.py::TestBaryonDrift::test_bd1_spk_power_law
  evaluating the fiducial point ...
------------------------------------------------------------------
DRIFT: BD1: SP(k), power-law fb relation
  chi2 against the frozen feedback vector = 0.000000
    ...
PASSED
...
================ 8 passed, 17 deselected, 2 warnings in 57.11s =================
```

# Frozen emulator checks <a name="advisory_checks"></a>

At the frozen NLA fiducials, the drift checks (cosmic shear and 3×2pt)
compare the EMUL2 likelihood score, the fit χ², with its frozen value.
The repeatability checks evaluate the same point on its own and again
after nine other evaluations, with the configured OpenMP threads, and
compare the two scores. The test script labels the drift checks E1
(shear) and E3 (3×2pt), and the repeatability checks E2 and E4.

The repeatability check compares scores at one thread setting; the
distance between the EMUL2 and CAMB predictions belongs to the section
[Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test).

## Running the frozen emulator checks <a name="advisory_running"></a>

**Step :one:**: Run the four checks from the activated environment
of the section [Running the tests](#run_tests).

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_emul2.py::TestEmul2Advisory
```

**Read a frozen-score result.** The shear check printed:

```text
  chi2 (this run)     = 0.029684
  frozen reference    = 0.029684
  |delta chi2|        = 0.000000   (limit: < 0.2)
  -> OK
```

The absolute drift of the score must be below 0.2. If the check
fails, inspect these items before you replace any reference:

- the frozen input;
- the [reference score](../frozen/reference_chi2.json);
- the installed emulator weights;
- the likelihood settings.

**Read a repeatability result.** For the same shear model:

```text
  fresh-model chi2    = 0.02968368
  10th of 10 in a row = 0.02968368
  |delta chi2|        = 0.00000000   (consistent)
```

The two scores must agree within $`10^{-4}`$. If they do not, rerun the
reported pytest node (the `file::class::method` name of the test) with
the same thread settings. Then inspect the cached state that the
parameter changes in between leave behind.

# Scale-cut diagnostics <a name="scale_cut_diagnostics"></a>

A scale cut removes the data points that depend on wavenumbers outside
the trusted range of the matter-power model, and choosing one requires
knowing which wavenumbers each observable responds to. These
diagnostics compute that response for the shear observables; they
describe the sensitivity of the measurement and remove no survey bins.
The checks require finite responses and cumulative responses that stay
between $`-10^{-6}`$ and 1.01, with the margins allowing for
integration error near the endpoints.

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, a notebook can compute the response of a shear
spectrum $`C_\ell`$ or correlation function $`\xi_\pm(\theta)`$ to the
matter power at each wavenumber, per logarithmic wavenumber and
normalized. The cumulative response is the fraction of the *absolute*
response below a chosen wavenumber.

**Figure 15.** Fourier and angular shear responses to the matter power at
each scale. Top: signed responses; bottom: cumulative fraction of the
absolute response.

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

The default grid has 497 logarithmically spaced wavenumbers plus the
three wavenumbers of the pytest checks ($`k`$ = 0.05, 0.2 and
1 $`h/\mathrm{Mpc}`$). Refining from 252 to 500 total samples changed the
interpolated signed curves by at most 0.4% of each peak.

In the top panels of Figure 15, each curve is divided by its largest
absolute value over the plotted range; the cumulative fraction in the
lower panels runs from low to high wavenumber. For source bins 1 and 2 at 54 arcmin,
modes up to $`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ give 77% of the absolute
$`\xi_+`$ response and 0.41% of $`\xi_-`$.
[Saved curves](figures/scale_cut_responses.npz)

## Clustering scale cuts <a name="clustering_scale_cuts"></a>

The UV-fraction cut splits the power spectrum of each lens bin at
$`k_{\rm max}/D(z)`$ into a low-wavenumber (IR) and a high-wavenumber
(UV) part, where $`D(z)`$ is the linear growth factor normalized at
zero redshift. The cut projects both parts into angular bins and keeps
bins, from large angles down, until the UV fraction reaches 5%.

The test runs the cut with three projection methods: Limber, FKEM and
low-rank SVD (the section [The non-Limber checks in ΛCDM](#nonlimber_checks)
defines them).

**Which modes contribute to clustering at a nonzero quadratic bias?**
The pytest command of Step :one: only runs assertions; Figure 16
evaluates FKEM and rank-16 SVD at the same fiducial with nonzero
quadratic bias, both multipole caps at 250 and both early exits off
(the section
[The non-Limber to Limber transition](#nonlimber_projection)).
The section [The non-Limber checks in ΛCDM](#nonlimber_checks) gives the model
and the biases.

**Figure 16.** High-wavenumber (UV) fraction of the clustering power and
of the angular correlation in the third lens bin, for FKEM and rank-16
SVD with both multipole caps at 250.

![High-wavenumber fraction of clustering power and angular correlation with matched non-Limber caps](figures/nonlimber_bias250/clustering_windows.png)

For each cutoff $`k_{\rm cut}`$, the native code splits the signal
into the IR and UV terms, and Figure 16 plots the fraction
$`|{\rm UV}|/(|{\rm IR}|+|{\rm UV}|)`$ at 513 logarithmically spaced
cutoffs. The survey mask stays fixed.
[Arrays for all five lens bins](figures/nonlimber_bias250/clustering_windows.npz)

## Running the scale-cut diagnostics <a name="scale_cut_running"></a>

**Step :one:**: Run the four shear checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_scale_cut_diagnostics.py
```

The output (excerpt):

```text
test_scale_cut_diagnostics.py::test_dlnC_ss_dlnk
PASSED
...
============================== 4 passed in 5.04s ===============================
```

- `test_dlnC_ss_dlnk` and `test_dlnxi_dlnk` require finite responses in
  Fourier and real space and compare single calculations with the
  matching batch entries.
- `test_rf_C_ss` and `test_rf_xi` check the cumulative responses.

For nonempty EE entries, the result at the largest cutoff must be at
least that at the smallest, within $`10^{-6}`$. The Fourier grid includes
$`\ell=3`$ and 10 to test the low-multipole integration branch.

**Step :two:**: Evaluate the frozen shear model and save the
shear-response PNG, with an array file next to it.

```bash
python projects/lsst_y1/tests/data_vector/test_scale_cut_diagnostics.py \
  --plot /tmp/scale_cut_responses.png
```

**Step :three:**: Redraw from the arrays of Step :two: without
evaluating a model.

```bash
python projects/lsst_y1/tests/data_vector/test_scale_cut_diagnostics.py \
  --redraw /tmp/scale_cut_responses.png
```

**Run the clustering scale cuts** (the section
[Clustering scale cuts](#clustering_scale_cuts)).

**Step :one:**: Run the three projections together.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

The output lists the residual $`w_{\rm IR}+w_{\rm UV}-w`$, the maximum
UV fraction and each lens bin's smallest kept angle. With the cut off,
the code must recover the unfiltered $`w(\theta)`$: exactly for Limber,
within the test tolerances for the non-Limber engines. A tighter cut
must keep a subset of a looser cut's angular bins.
Restoring the original settings must recover the initial data vector
bit for bit.

Part of the output for the FKEM engine (the Limber and SVD blocks have
the same lines):

```text
    FKEM: driver 0.037 s, 5 lens bins x 26 angular bins
    FKEM, lens bin 0: max |w - w_gg_tomo|/max|w_gg_tomo| = 1.91e-05
    ...
    FKEM, k_max = 0.1: max |w_IR + w_UV - w|/(|w_IR| + |w_UV|) = 3.491e-14
    ...
    FKEM: w_gg_scale_cuts_tomo, 13 cuts in 0.49 s
    FKEM, k_max = 20.0: max UV fraction = 1.972e-04
    FKEM, lens bin 0: theta_min [arcmin] = 900 900 516 516 167 133 106 67.3 53.7 42.8 34.1 21.7 2.83
    ...
PASSED
```

**Step :two:**: Recompute the window curves and Figure 16 in a fresh
directory.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --output /tmp/lsst_bias250
```

**Step :three:**: Redraw from the saved arrays without evaluating a
model.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --output /tmp/lsst_bias250
```

# HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

HMCode2020 and EuclidEmulator2 (EE2) are two prescriptions for the
nonlinear matter power, so the distance between their predictions is a
physical model difference, not a numerical error. These checks measure
that difference where the analysis sees it, in the predicted data
vectors, as the distance $`\Delta\chi^2`$ with the survey precision.
Because two models are compared, the pass conditions are structural:
the distances must be finite and nonnegative, and turning feedback on
must change the prediction.

**Mechanism.** Test NL1 predicts cosmic shear and test NL2 predicts the
full 3×2pt data vector, at the same ten cosmologies. At each point,
three calculations of the nonlinear matter power use the same linear
CAMB power, intrinsic alignments, redshift distributions and scale
cuts. Table 25 lists the three calculations.

**Table 25.** The three nonlinear prescriptions.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$, where EE2 has no boost, the EE2 prediction uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

Each HMCode prediction is scored against the EE2 prediction with the
$`\Delta\chi^2`$ of the section
[How accurate is accurate enough](#accuracy_rule), on the selected
mask. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

The medians and ranges of Table 26 run over the ten cosmologies, with
the frozen survey mask.

**Table 26.** Distance of each HMCode2020 prediction from EE2 over ten
cosmologies.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 44 (1.04–77) | 1.6×10² (28–230) |
| 3×2pt | 46 (1.50–83) | 1.7×10² (29–250) |

**Figure 17.** Distances of the HMCode2020 predictions from the
EuclidEmulator2 prediction at ten cosmologies.
[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt) ·
[PDF figure](figures/hmcode2020_vs_ee2.pdf)

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

## Running the HMCode2020 and EuclidEmulator2 comparison <a name="halofit_ee2_running"></a>

**Step :one:**: From the activated `Cocoa/` directory, run both probes
with the frozen survey mask.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The output (excerpt):

```text
test_matter_power.py::TestHalofitVsEE2::test_nl1_halofit_vs_ee2_cosmic_shear
  EE2 cosmology  1/10 evaluated (1.51 s)
  EE2 cosmology  2/10 evaluated (1.40 s)
  EE2 cosmology  3/10 evaluated (1.42 s)
  EE2 cosmology  4/10 evaluated (1.43 s)
    ...
PASSED
...
================= 2 passed, 23 deselected in 116.88s (0:01:56) =================
```

The two files in `projects/lsst_y1/chains/nonlinear_comparison/frozen/`
store $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The option `--mask=ones` repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step :two:**: Redraw the prediction distances from the two saved
tables.

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py \
  --redraw projects/lsst_y1/chains/nonlinear_comparison/frozen
```

# The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt)
describe the sweep, the zero-baseline construction and the `--high`
and `--mask` options.

Test 15 runs the sweep on cosmic shear, test 16 on the 3×2pt likelihood
and test 17 on the 2×2pt likelihood. In test 16, the frozen
configuration fixes the one-loop bias amplitudes (`LSST_B2_*`) at zero.
The sweep therefore scores only the intrinsic-alignment tables, on the
larger data vector. In test 17, the sweep scores the TATT tables
through galaxy–galaxy lensing alone.

The frozen FAST-PT checks also compare the fit χ² with its own frozen
reference (allowed drift 0.2) and print the difference of the two fit χ² values, FAST-PT minus
CFASTPT, next to its frozen value.

`--mask` accepts these LSST Y1 scale-cut masks. The masks M1 to M6 are
the files `data/lsst_y1_M1_GGLOLAP0.05.mask` to
`data/lsst_y1_M6_GGLOLAP0.05.mask`.

- `frozen` (default): the M1 mask of the frozen snapshot, which keeps
  959 of the 1,560 data points;
- `M2` to `M5`: masks that cut more points, keeping 854, 749, 659 and
  569 points in that order;
- `M6`: a mask that cuts fewer points, keeping 1,378;
- `ones`: keeps every point.

## Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison keeps the projection settings fixed and varies
the TATT parameters over 30 points shared by both implementations. Each
entry of Table 27 is the largest prediction distance from CFASTPT over
those points, with the frozen mask. The refined calculation doubles
both FAST-PT grid boosts, the factors that multiply the sizes of the
FAST-PT FFT grids.

**Table 27.** Largest distance from CFASTPT over 30 TATT points, with the
default and the refined FAST-PT grids.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 1.9×10⁻⁴ | 1.5×10⁻⁴ |
| 3×2pt | 2.1×10⁻⁴ | 1.9×10⁻⁴ |
| 2×2pt | 4.7×10⁻⁵ | 4.7×10⁻⁵ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

**Figure 18.** CFASTPT against the default and the refined FAST-PT grids
at 30 TATT points, at the MCMC and at the raised numerical settings.

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

At both CAMB and CosmoLike settings, every recorded distance is below
the 0.2 accuracy threshold. Raising those settings and refining the
FAST-PT grid both reduce the largest cosmic-shear and 3×2pt distances.
Figure 18 draws values recorded as zero at $`5\times10^{-7}`$.

## Running the CFASTPT vs FASTPT comparison <a name="cfastpt_running"></a>

**Step :one:**: Compare the two implementations at the default CAMB and
CosmoLike settings.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_fastpt.py
```

The output (excerpt):

```text
test_fastpt.py::TestFastptTatt::test_9_fastpt_example1_tatt
  evaluating the fiducial point ...
------------------------------------------------------------------
TEST 9: example1 (cosmic shear, TATT+FASTPT) chi2 vs frozen reference
  chi2 (this run, FASTPT)  = 0.006439
    ...
PASSED
...
```

**Step :two:**: Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_fastpt.py --high=1
```

**Step :three:**: Redraw the saved comparison.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/lsst_y1/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/lsst_y1/tests/data_vector/figures/fastpt_grid_comparison.png
```

# The EE2 modification tests <a name="ee2_tests"></a>

Cocoa runs a modified EuclidEmulator2 build, loading the emulator
once and interpolating in parallel. These tests compare that build
with the unmodified EE2 code in the final shear prediction: the
measured distance is $`\Delta\chi^2 = 1.1\times10^{-5}`$, against
the 0.2 limit, and the repeated-evaluation check requires the same
result after nine other cosmologies. The CosmoLike core README
explains the shared mechanism in its section
[The EE2 modification tests](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2).

EE2 multiplies the linear matter power by a nonlinear boost. The
Cocoa C++ implementation interpolates the redshift, wavenumber and
principal-component entries in parallel, and the threads share no
interpolation state that they modify.

Cocoa uses bilinear interpolation where the unmodified EE2 code uses
bicubic interpolation, so the test measures the agreement in the final
shear prediction.
[C++ implementation](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/emulator.cxx) ·
[Python interface](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/euclidemu2.pyx)

The timing covers only the boost that the likelihood receives, on the
same grid of 111 redshifts by 1,500 wavenumbers. CAMB and the survey
projection are outside the timer. Each implementation runs one warm-up
evaluation and then ten different cosmologies, with one BLAS thread.
Table 28 gives the change in mean boost time relative to the serial
unmodified code; negative values mean faster execution.

**Table 28.** Change in mean EE2 boost time relative to the serial
unmodified code.

| EE2 implementation | OpenMP threads | Change in mean boost time |
| --- | ---: | ---: |
| Unmodified | Serial | 0% |
| Cocoa | 1 | −86% |
| Cocoa | 4 | −93% |
| Cocoa | 8 | −94% |

Cocoa returned identical boost arrays at all these thread counts. On
this grid, the largest difference from the unmodified boost was 0.64%.
In Figure 19, the color gives the shear prediction distance Δχ²,
computed after the projection with the survey covariance.

**Figure 19.** Ten shear comparisons of the Cocoa EE2 build against the
unmodified EE2 code, across matter density and primordial amplitude.

![Ten shear comparisons against the unmodified EE2 code across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

## Running the EE2 modification tests <a name="ee2_tests_running"></a>

**Step :one:**: Run the two checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py::TestEE2Modifications
```

The output (excerpt):

```text
test_matter_power.py::TestEE2Modifications::test_x18_ee2_modifications_vs_original
  cocoa cosmology  1/10
  cocoa cosmology  2/10
  cocoa cosmology  3/10
  cocoa cosmology  4/10
    ...
PASSED
...
========================= 2 passed in 63.99s (0:01:03) =========================
```

The first check prints the ten shear prediction distances to the
unmodified EE2 code and their maximum. Pytest skips the check
if the local checkout lacks commit `ff59f66` of the unmodified code. The
second check evaluates the fiducial on its own and again after nine
other evaluations. The two fit χ² values agree to eight printed
decimals.

**Step :two:**: Repeat the matched comparison and timing in a new
directory.

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/lsst_ee2
```

**Step :three:**: Redraw without evaluating cosmologies, from the saved
vectors and timing record of Step :two:.

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/lsst_ee2
```

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

# Appendix <a name="appendix"></a>

## :interrobang: FAQ: How do I run the tests on a cluster? <a name="hpc_mpi_accuracy"></a>

From the main `Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`), submit one job:

```bash
sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch
```

The job runs every stage of [run_end_to_end.sh](run_end_to_end.sh).
[run_uofa.sbatch](run_uofa.sbatch) is an example SLURM script for the
University of Arizona (UofA) cluster. It runs every test on a single
node; we have not adapted it to run on several nodes. Pass your account
or partition as `sbatch` options if your cluster needs them.

The run writes only into its run folder (the section
[Test input and output](#test_io)). It computes with working copies of the baseline yamls of the
tests (`tests/baseline_yamls/`) in `yamls/` of the run folder. Each
selection writes its choice into those copies, so later steps use it.
The run writes its records, figures and new stored references into
`tests/` of the run folder. At the end it lists, in
`recommended_settings.tsv`, the settings in which the working copies
differ from the baseline yamls.

Results go to `projects/lsst_y1/chains/mpi_accuracy/<job id>/`, where
`summary.txt` lists every step with status and time. Resume an
interrupted run with `--resume`. The apply and publish commands,
markers, project lock and redraw commands are in the appendix section
[FAQ: What happens after a cluster run?](#hpc_details).

## :interrobang: FAQ: What happens after a cluster run? <a name="hpc_details"></a>

This appendix collects the details of a cluster run: applying a report
after the run, publishing its records, the files that track the run,
redrawing its figures, and the computations the job leaves out. In every command, replace `JOB_ID`
with the ID that `sbatch` prints.

### Applying a report after the run

The run changes no yaml: its `recommended_settings.tsv` lists the
settings the run selected. The command below writes them into the
project's yamls: into an example yaml that states the setting, else
into the likelihood yaml (`likelihood/*.yaml`) that holds its default,
and into the w0wa MCMC examples. It never writes `tests/baseline_yamls/`.
Run it only if you decide to adopt the selection; the run also prints
it at its end.

```bash
python projects/lsst_y1/tests/data_vector/apply_selected_settings.py --from-report projects/lsst_y1/chains/mpi_accuracy/JOB_ID/recommended_settings.tsv --change-log projects/lsst_y1/chains/mpi_accuracy/JOB_ID/yaml_changes.tsv
```

**Review the yaml changes before you commit.**

If a yaml changed after the run, the command leaves that yaml as it is,
prints the key's value in the file, in the run and in the report, and
exits with status 1. Apply that line of `recommended_settings.tsv` by
hand.

### Publishing a run's records (developers)

The published records under `tests/` change only when a developer
publishes a run:

```bash
python projects/lsst_y1/tests/fisher_region.py publish --kind run --run projects/lsst_y1/chains/mpi_accuracy/JOB_ID
```

It copies the run's new reference-store entries. It copies the run's
records only when the run's working copies equal `tests/baseline_yamls/`
and its copies of the benchmark yamls
(`tests/fisher_reference/benchmark.yaml` and
`tests/fisher_reference/3x2pt/benchmark.yaml`) equal the committed ones;
edit those yamls in a reviewed commit first. Until then,
`test_w0wa_accuracy.py --validate-production` reports a mismatch for
the w0wa examples.

### Files that track the run

- Each completed step writes `markers/<step>` to the run folder, with
  its exit status.
- `cost_base/complete.rc` and `cost_refined/complete.rc` mark the two
  stages of the cost diagnosis.
- The SLURM log file name contains the job ID.

Only one run of a project can go at a time. The job takes the lock
folder `projects/lsst_y1/chains/.uofa_project_test.lock`, created with an
atomic `mkdir`; its `owner.txt` names the host, process and run. Pytest
can write to the project's files, so do not run it by hand while the
job runs.

### Redrawing the figures after the run

The native scan writes its figure into the run folder, and the step
`native_install` copies its records into `tests/data_vector/figures/`
of the run folder, where the refinement reads
`figures/native_integration_selection.txt`.
The step `cost_plot` draws the refined cost figure inside stage 5 of
[run_end_to_end.sh](run_end_to_end.sh), the accuracy checks.

**Step :one:**: Redraw the native integration figure.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py --redraw-native projects/lsst_y1/chains/mpi_accuracy/JOB_ID/native
```

**Step :two:**: Redraw the refined cost figure.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose --replot projects/lsst_y1/chains/mpi_accuracy/JOB_ID/cost_refined
```

### What the job does not compute

- The bounded Fisher contour calibrations that define the
  Fisher-focused region of the hybrid-emulator test, unless
  `RECOMPUTE_FISHER_SUMMARIES=1` runs `tests/fisher_region.py compute`
  before the focused draws (see the section
  [Regenerating the saved reference](#fisher_reference_regeneration)).
- The bias study's Fisher-building, radial and window stages; stage 7 starts from the published points.
- The refreeze of the frozen snapshot (see the section
  [FAQ: How can maintainers refresh the snapshot?](#refreeze)).

## :interrobang: FAQ: What are the stored references and receipts? <a name="reference_store"></a>

The accuracy scans compare each candidate setting with a much stricter
reference calculation, and that reference takes most of their run time.
`tests/data_vector/references/` keeps the reference vectors in Git LFS,
with a plain-text `manifest.json` that lists each entry's setting,
points and checksums. A stored entry whose file is only a Git LFS
pointer is computed again.

A scan reuses a stored entry only when four parts of its key match: the
likelihood and step, the full numerical setting of the reference, the
parameter points, and the computation identity (the CosmoLike, Cobaya,
CAMB, likelihood and data source files, and the model physics).
Otherwise it computes and writes the entry. Each scan's record lists
the entries it used and whether it reused them.

To recompute the stored references, set `RECOMPUTE_REFERENCES=1` (for
`run_end_to_end.sh` and `run_uofa.sbatch`) or pass
`--recompute-references` to a scan or to `run_end_to_end.sh`. The
recompute is all or nothing: every stored reference, and every stage
behind a receipt, runs again. With `--resume` it acts only on the steps
that still run, so a full recompute needs a new run folder. A run
writes new entries into its own store (`tests/data_vector/references/`
of the run folder), and `publish --kind run` copies them into the
committed store.

**Any change the key cannot see is the user's responsibility.**
Table 29 sorts the usual changes.

**Table 29.** What a change does to the stored references.

| Recomputed automatically (the key changes) | Needs `RECOMPUTE_REFERENCES=1` (the key cannot see it) | No recompute needed |
| --- | --- | --- |
| An edit of the CosmoLike C code or the project interface | A rebuild with another compiler or other library versions | An edit of a test or plot script |
| An update of CAMB or Cobaya | Any other change outside the key that can move the numbers | An edit of a README, comment or notebook |
| New data files, covariance, scale cuts or masks | | A comment in a yaml file |
| A physics setting: HMCode version, $`N_{\rm eff}`$, dark-energy model | | A selection rule or threshold (candidates are always computed again) |
| A reference setting of a scan | | A file of another project |
| A new sample (a focused or broad table) | | |

A reused vector is not always bit-identical to a new calculation; it agrees within the cross-process computation noise of the store
(about $`10^{-11}`$ in $`\Delta\chi^2`$ for a TATT vector), far below
every test limit.
This command re-evaluates the first point of one stored reference and
prints the difference as a Δχ²:

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py --check-reference-store
```

Some steps also publish a receipt, `receipt.json`, next to their
records: the checksums of the code, settings, points and inputs they
were computed from. The end-to-end run repeats such a step only when
its receipt differs from the current state, or with
`--recompute-references`.

## :interrobang: FAQ: What does each test file do? <a name="test_files"></a>

**Table 30.** What each test file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race check). |
| [test_native_likelihood.py](test_native_likelihood.py) | Rebuild the masked data and covariance from the data files with numpy and compare the $`\chi^2`$ of a known residual with the compiled likelihood; score the returned data vector again and compare with the Cobaya log-likelihood. |
| [test_projection_quadrature.py](test_projection_quadrature.py) | Raise one probe's radial integration multiplier at a time; check that only that probe's prediction changes and that resetting the multiplier restores the vector. |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with refined settings at focused and broad points; score each difference with $`\Delta\chi^2`$ and check the accepted range of `integration_accuracy`. |
| [test_w0wa_accuracy.py](test_w0wa_accuracy.py) | Score the full MCMC settings against a stable refined calculation at 25 focused and 25 broad w0wa points for shear and 3×2pt. |
| [score_w0wa_broad_baseline.py](score_w0wa_broad_baseline.py) | Score the ΛCDM MCMC settings on the same 25 broad w0wa points and compare them with the selected w0wa settings. |
| [test_fastpt.py](test_fastpt.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and the Cocoa EE2 build with the unmodified EE2 code. |
| [test_matter_power.py](test_matter_power.py) | Compare the baryonic-feedback routes with refined settings and with their frozen predictions. |
| [test_scale_cut_diagnostics.py](test_scale_cut_diagnostics.py) | Compute the response of the shear spectra to each matter-power scale and check its cumulative fraction. |
| [test_nonlimber.py](test_nonlimber.py) | Split each clustering spectrum at a wavenumber cut and check the retained angular bins. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy–galaxy lensing and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the angular projection of galaxy clustering and measure the prediction difference. |
| [test_nonlimber.py](test_nonlimber.py) | Change the non-Limber early-exit tolerance and compare predictions and derivative noise. |
| [test_nonlimber_endpoint.py](test_nonlimber_endpoint.py) | Move the end of the non-Limber radial grid and compare with a fresh process. |
| [test_photoz_conventions.py](test_photoz_conventions.py) | Change the interpolation or the z-column reading of the redshift distributions and measure the prediction difference. |
| [test_nz_cache_roundtrip.py](test_nz_cache_roundtrip.py) | Change how the redshift tables are read and reconstructed; check that restoring the settings restores every value. |
| [test_cache_consistency.py](test_cache_consistency.py) | Walk the sector ladder forward and in reverse and require the same final vector. |
| [test_cache_consistency.py](test_cache_consistency.py) | Change initialized native settings and compare with a fresh process at the same settings. |
| [test_cache_transitions.py](test_cache_transitions.py) | Switch the angular binning, the baryon PCs or a FAST-PT table in one process; require the same prediction or a refusal that names the fix. |
| [test_emul2.py](test_emul2.py) | Check that no EMUL2 yaml can call CAMB and that the hybrid-emulator point tables hold 25 broad and 25 focused points inside the emulator box; run the frozen and hybrid emulator comparisons. |
| [test_fisher_noise.py](test_fisher_noise.py) | Check the shared Fisher-noise functions on a toy Fisher matrix. |

## :interrobang: FAQ: Which CAMB settings do the checks use? <a name="camb_baseline"></a>

The MCMC settings are the CAMB settings of the baseline copies of the
examples (`tests/baseline_yamls/EXAMPLE_EVALUATE1.yaml` for cosmic
shear, `tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml` for 3×2pt), equal
to the examples' pinned set and listed in Table 31.

The refined side of the accuracy and N-random-models checks raises
them to the CAMB values of Table 3 (the section
[Limited N-random-models check in ΛCDM](#nmodels_check)).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

**Table 31.** CAMB settings of the baseline copies of the examples (the MCMC settings).

| Setting | MCMC setting |
| --- | ---: |
| `halofit_version` | `mead2020` |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| `kmax` (Mpc⁻¹) | 10 |
| `lens_potential_accuracy` | 1 |
| `nnu` | 3.046 |
| `standard_neutrino_neff` | 3.046 |
| `num_massive_neutrinos` | 1 |
| `mnu` (eV) | 0.06 |

## :interrobang: FAQ: Why do galaxy nodes cost more than shear nodes? <a name="node_cost"></a>

CosmoLike computes each angular power spectrum in the Limber
approximation, as an integral over the scale factor $`a`$ that it
evaluates with Gauss–Legendre nodes $`a_p`$ and weights $`w_p`$. For
two source bins $`i`$ and $`j`$, cosmic shear is

```math
C^{\kappa\kappa}_{ij}(\ell) = \int da\,\frac{d\chi/da}{\chi^2}\,
W_i(a)\,W_j(a)\,P\!\left(\frac{\ell+1/2}{\chi(a)},\,a\right)
\approx \sum_p w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
W_i(a_p)\,W_j(a_p)\,P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
```

where $`\chi(a)`$ is the comoving distance, $`W_i`$ the lensing weight of
source bin $`i`$ and $`P`$ the matter power spectrum. At each node the
code computes $`\chi`$, $`d\chi/da`$ and the growth factor once, then
reads $`P`$ at every multipole in one batched table read, which is the
expensive step.

Cosmic shear places one set of nodes over the whole source redshift
range, and every pair of source bins uses it. In the sum above, only
$`W_i(a_p)\,W_j(a_p)`$ changes from pair to pair, and the code stores
these weights once per bin and node. The 15 pairs of the five source
bins therefore reuse the same $`P`$ reads and add only a product and a
sum each.

Galaxy–galaxy lensing between lens bin $`i`$ and source bin $`j`$, and
galaxy clustering of lens bin $`i`$, have the same form,

```math
C^{g\kappa}_{ij}(\ell) \approx \sum_{p \in i} w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
W^g_i(a_p)\,W_j(a_p)\,P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
\qquad
C^{gg}_{ii}(\ell) \approx \sum_{p \in i} w_p\,\frac{d\chi/da}{\chi^2}\bigg|_{a_p}\,
\left[W^g_i(a_p)\right]^2 P\!\left(\frac{\ell+1/2}{\chi(a_p)},\,a_p\right),
```

with the galaxy weight $`W^g_i`$ of lens bin $`i`$, but the sum runs over
nodes $`p \in i`$ placed inside that lens bin's narrow redshift range.
Each lens bin has its own nodes, at its own redshifts, so the code reads
$`P`$ again for every lens bin.

The galaxy weight of lens bin $`i`$ has two terms (radial_weights.c):

```math
W^g_i(a) = b_i\,W^{\rm gal}_i(a) + b^{\rm mag}_i\,W^{\mu}_i(a),
\qquad
W^{\rm gal}_i = n_i\big(z(a)\big)\,\frac{dz}{d\chi},
\qquad
W^{\mu}_i = \frac{3}{2}\,\Omega_m\,\frac{\chi(a)}{a}\,g_i(a).
```

The first term, the galaxies themselves, is nonzero only inside the
bin's n(z) range, $`a_{\min,i} \le a \le a_{n(z),i}`$. The second,
magnification, uses the lensing efficiency $`g_i`$ of the lens sample:
the matter in front of the bin bends the light of its galaxies, so it
is nonzero all the way from the bin to us. When
$`b^{\rm mag}_i \neq 0`$, the integration range therefore widens to the
near edge of the source sample, $`a_{\max} = 1/(1 + z_{\min,\rm source})`$
(amax_lens in redshift_spline.c). One Gauss–Legendre rule spread over
that whole range would put only a small fraction of its nodes inside
the narrow n(z) range, where the first term lives. The code
(create_cosmo_nodes_lens in cosmo2D.c) therefore uses two panels, a
full rule on $`[a_{\min,i},\, a_{n(z),i}]`$ and a second full rule on
$`[a_{n(z),i},\, a_{\max}]`$: $`2N`$ nodes instead of $`N`$.
LSST Y1's examples set the magnification coefficients to zero, so
every lens bin has one panel.

At level 0 with unit multipliers, the number of power-spectrum reads
per multipole is:

- cosmic shear: 96 nodes, read once: **96**;
- galaxy–galaxy lensing: 64 nodes in each of the five lens bins: **320**;
- galaxy clustering: 128 nodes in each of the five lens bins: **640**.

Doubling the shear multiplier adds 96 reads; doubling the
galaxy–galaxy lensing multiplier adds 320. That is why the scan of
integration settings (the section
[Finding the MCMC and postprocessing integration settings](#native_setting_scan))
counts galaxy nodes first.

## :interrobang: FAQ: Where does the N-random-models check read its settings? <a name="nmodels_settings"></a>

The check compares two predictions at each of its 75 points, and each
reads its settings from a different place.

- **The MCMC prediction** reads the baseline copy of the Evaluate YAML,
  [tests/baseline_yamls/EXAMPLE_EVALUATE2.yaml](../baseline_yamls/EXAMPLE_EVALUATE2.yaml).
  In a run of `run_end_to_end.sh`, it reads the run's working copy
  instead.
- **The refined prediction** uses the raised settings of Table 3. The
  CosmoLike values are set by `HIGH_ACCURACY_LIKELIHOOD` in
  [the project test settings](../cocoa_test_utils.py); the CAMB values
  by the shared high-accuracy CAMB settings. Keep both equal to Table 3,
  which quotes them.

Who changes them:

- Only a reviewed developer commit changes the baseline copy. The
  section [Summary of recommended settings](#recommended_settings)
  lists its settings.
- A deliberate change of those settings also requires refreshing the
  fiducial snapshot (the appendix section
  [FAQ: How can maintainers refresh the snapshot?](#refreeze)).

What to check in the output:

- The run prints the settings each prediction resolved. The CAMB
  transfer limits are a quick check: the requested and effective
  limits are 10 and 10 Mpc⁻¹ at the MCMC settings, and the reference
  generator prints 50 and 120 Mpc⁻¹ at the refined settings.
- The test checks the resolved MCMC and refined configurations, the
  input coordinates, the recorded checksums of the saved files and the
  masked precision. If one of them does not match, the test stops:
  inspect the changed input before regenerating references.

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
describe how the snapshot is protected. Each `frozen_config_*.py`
stores a complete resolved Cobaya configuration and its evaluation
point. The YAML copies let users compare the snapshot with the live
examples. Table 32 lists the saved files.

**Table 32.** Saved files of the snapshot.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | Cosmic shear, 3×2pt and 2×2pt regressions |
| `frozen_config_emul2_example1.py`, `frozen_config_emul2_example2.py` | Hybrid-emulator shear and 3×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Refined vectors and precision for the 50 broad and held points and the 25 focused points of the section [Limited N-random-models check in ΛCDM](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml`, `EXAMPLE_EMUL2_EVALUATE{1,2}.yaml` | Copies of the four example YAMLs |

All TATT variants evaluate against `frozen/data/tatt_lsst_y1.dataset`,
a synthetic data vector generated when the snapshot was made
(the CosmoLike core README section
[Frozen references and the race check](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
explains why).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change of the data vectors, n(z), covariance, examples or
likelihood defaults requires a new snapshot. The `_meta` block of
`frozen/reference_chi2.json` records when the references were
generated.

From the activated Cocoa directory of the section
[Running the tests](#run_tests):

**Step :one:**: Rebuild the snapshot.

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --overwrite

The command deletes `frozen/` and rebuilds it from the project files.
It prints one reference $`\chi^2`$ per configuration and variant (ten
values) and rewrites the manifest. It does not write the
baryonic-feedback vectors of `test_matter_power.py`.

The command keeps the stored vectors of the section
[Limited N-random-models check in ΛCDM](#nmodels_check). Regenerate the
two reference archives (the section
[Running the N-random-models check](#nmodels_running)) when their
refined settings
or input coordinates change. The hybrid-emulator comparison reads its
benchmark and joint point tables from the separate
`tests/fisher_reference/` directories.

**Step :two:**: Write the baryonic-feedback vectors.

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --baryons

The command evaluates each feedback model once, writes its vector and
dataset file under `frozen/data/`, and updates the checksums in the
manifest. Review the printed $`\chi^2`$ values of both steps before
you commit them. They become the references of the tests.
