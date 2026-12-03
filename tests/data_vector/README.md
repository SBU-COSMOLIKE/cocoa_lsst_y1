# Data-vector and likelihood tests

The frozen snapshot `frozen/` and its manifest `manifest_sha256.json`
live in the parent `tests/` directory; the paths below are relative to
it.

These tests catch two kinds of silent breakage: a $\chi^2$ that drifted
because code or data changed by accident, and a race condition (a bug
where evaluating several points in a row corrupts a later result
through leftover internal state or colliding OpenMP threads). These
tests also measure the accuracy of the hybrid emulated pipelines and
report whether they are accurate enough for data analysis (advisory:
no pass/fail).

The mechanism of every shared check family - the frozen-reference and
race contract, the zero-baseline construction, the sweeps and their
`--high`/`--mask` options, the accuracy settings and their meanings -
is documented once in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks)
of the CosmoLike core. This file records what LSST-Y1 runs and what it
measured.

# Table of contents

1. [Running the tests](#run_tests)
2. [The tests](#the_tests)
    1. [Unnumbered checks](#unnumbered_checks)
    2. [CAMB settings of the checks](#camb_baseline)
    3. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
    4. [The Halofit vs EE2 checks](#halofit_ee2)
    5. [The EE2 modification tests](#ee2_tests)
    6. [Advisory checks](#advisory_checks)
    7. [Scale-cut diagnostics](#scale_cut_diagnostics)
    8. [Accuracy checks](#accuracy_checks)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Baryonic feedback checks](#baryon_checks)
    11. [The photo-z convention checks](#photoz_conventions)
    12. [The non-Limber checks](#nonlimber_checks)
    13. [The sector-ladder cache check](#cache_ladder)
    14. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Plot a saved comparison](#emulator_plot)
    6. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [CMB emulator accuracy](#cmb_emulator_accuracy)
5. [FoM convergence](#fom-convergence)
    1. [Measured FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough for this estimate](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
6. [Appendix](#appendix)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    2. [FAQ: How can maintainers refresh the snapshot?](#refreeze)

## Running the tests <a name="run_tests"></a>

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step :one:** Load Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:** Set four OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :three:** Run the data-vector tests.

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector
```

For unittest discovery, use this alternative.

```bash
python -m unittest discover -s projects/lsst_y1/tests/data_vector -v
```


## The tests <a name="the_tests"></a>

The standard configurations get four tests each - the frozen-reference
drift check and the race check, in NLA and in TATT
([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
The TATT variants set

    IA_model: 1
    LSST_A2_1: 0.05
    LSST_BTA_1: 0.05
    LSST_A2_2: -1.51541

The files group related calculations. The class and method names select
individual checks within each group. The case numbers identify the frozen
configurations in the shared test reports.

| File | Configuration | Tests |
|---|---|---|
| `test_examples.py` | cosmic shear | 1-4 |
| `test_examples.py` | 3x2pt | 5-8 |
| `test_matter_power.py` | frozen FAST-PT references: shear, 3x2pt | 9, 10 |
| `test_examples.py` | 2x2pt (`lsst_y1.combo_2x2pt`) | 11-14 |
| `test_matter_power.py` | the sweep: shear; 3x2pt (`lsst_y1.combo_3x2pt`); 2x2pt (`lsst_y1.combo_2x2pt`) | 15, 16, 17 |
| `test_matter_power.py` | modification pin; race | 18; 19 |

### Unnumbered checks <a name="unnumbered_checks"></a>

Two quick unnumbered checks guard the setup rather than a number.
`TestAccuracyBoundaries` in `test_accuracy.py` runs the native initializer
with valid and invalid `integration_accuracy` levels, in a separate
process each, and checks the exit status and the error text.
`test_cache_transitions.py` switches the angular binning, the baryon PCs
or a FAST-PT table inside one process: each switch must either reproduce
the prediction exactly or stop with a message that names the fix.

Further unnumbered checks run with the same command:

- `test_cache_consistency.py::TestSettingSequences`
  ([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences))
  changes one kind of setting at a time in one process, as a notebook
  does between evaluations, and compares each result bit for bit with a
  fresh process that saw only the final settings. A change the loaded
  data layout cannot follow must stop with an error that names the
  required reinitialization.
- `test_nz_cache_roundtrip.py` switches, on synthetic histograms and
  without evaluating cosmology, how the n(z) tables are read (left bin
  edges or sample points), how they are reconstructed (midpoint curve or
  histogram plus Akima interpolation) and their preparation settings.
  Each switch must take effect at the next query, moving the curves and
  the mean redshifts of the bins together, and restoring the original
  choice must restore every value bit for bit. These checks are shared
  core code, identical in every project.
- `test_nz_cache_roundtrip.py::test_histogram_reader_refinement` builds synthetic uniform and irregular
  histograms and checks that raising only the lookup accuracy, or
  changing the thread count, leaves the Akima-reconstructed n(z)
  unchanged.
- `test_nonlimber_endpoint.py` checks the end of the non-Limber radial
  grid, the redshift `nonlimber_zmax`, which does not set the number of
  nodes. The core default is 4.0 and values below 4 or non-finite values
  are refused; this project's likelihood yamls set 4.5. The test checks
  that preset, resets and the refusals, and moves the endpoint from 4 to
  5, 4.5 and back to 4 in one process, comparing each vector bit for bit
  with a fresh process.
- `test_nonlimber.py::TestNonLimberLowrankGG` evaluates the frozen 3x2pt fiducial
  (NLA) with the FKEM non-Limber clustering engine
  (`nonlimber_lowrank_gg: 0`), the low-rank SVD engine (`1`) and FKEM
  again. Only the clustering entries may change, the return to FKEM must
  reproduce the first vector bit for bit, and the Δχ² between the
  engines must match the value measured for this project to 10%.
- `test_nonlimber.py::TestWggScaleCut` checks the UV-fraction scale cut of w(θ)
  (arXiv:2603.13031). The cut splits each clustering spectrum into the
  part sourced by modes below $k_{\rm max}/D(z)$ and the rest, and keeps
  an angular bin while the second part stays below 5% of the total. On
  the Limber, FKEM and low-rank projections the test checks that the
  scale-cut code with the cut off reproduces w(θ) (bit for bit with
  Limber, within a stated tolerance otherwise), that the two parts
  add up to w(θ), that the kept angular bins shrink in a nested way as
  $k_{\rm max}$ decreases, and that the next ordinary evaluation gives
  the earlier data vector bit for bit.
- `test_fisher_noise.py` checks, with numpy only, the shared
  Fisher-noise functions used by [FoM convergence](#fom-convergence):
  the fourth-difference noise of one derivative, its diagonal Fisher
  contribution $a_j$, the weights $R_j^2\sigma_j^2$ and the predicted
  FoM change. It uses a hand-worked 3×3 toy Fisher matrix and synthetic
  noisy data vectors. It also checks the analytic shear-calibration
  derivatives against five-point stencils and the Gaussian proposals
  built from a bounded Fisher matrix.

### CAMB settings of the checks <a name="camb_baseline"></a>

The frozen configurations, the accuracy checks A0-A6, the N-random-models
check, the hybrid-emulator benchmark and the default tier of the FoM
convergence check all use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3x2pt). The high-accuracy side of the accuracy and N-random-models
checks raises them to `AccuracyBoost` 2, `k_per_logint` 50 and `kmax`
50 Mpc⁻¹.

| Setting | Cosmic shear | 3x2pt and 2x2pt |
| --- | ---: | ---: |
| `AccuracyBoost` | 1.05 | 1.05 |
| `k_per_logint` | 10 | 15 |
| `kmax` (Mpc⁻¹) | 5.0 | 7.5 |

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

The sweep mechanism, the zero-baseline construction and the
`--high`/`--mask` options are in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt).
Here, test 15 runs it on cosmic shear, test 16 on the 3x2pt likelihood
and test 17 on the 2x2pt likelihood. In test 16 the frozen
configuration fixes the one-loop bias amplitudes (`LSST_B2_*`) at
zero, so the sweep scores the intrinsic-alignment tables alone on the
wider data vector; in test 17 the TATT tables are scored through
galaxy-galaxy lensing alone.

The LSST-Y1 scale-cut masks `--mask` accepts: `frozen` (the default)
keeps the M1 mask of the frozen contract (959 of the 1,560 data
points); `M2` to `M5` cut progressively more points (854, 749, 659,
569) and `M6` fewer (1,378); `ones` keeps every point.

#### Why the defaults are the converged configuration <a name="fastpt_minimum"></a>

This is a decision record, built from this check's own sweeps.

- Without upsampling (one shared 1,100-point grid playing both
  roles), the difference against cfastpt reaches
  $\Delta\chi^2 = 21$ across the intrinsic-alignment prior (first
  row of the table below).
- Separating the two grids located the entire divergence in the
  density of the interpolated table and none of it in the
  convolutions.
- Raising the internal grid alone moves nothing (max
  $\Delta\chi^2 = 0.00830$ at 1,100 points, 0.00827 at 4,900, output
  fixed at the default): the convolutions were already accurate on
  their default grid, and the dense splined table removes the
  interpolation error at almost no cost.

Measured on cosmic shear (test 15):

| output table (points) | internal grid (points) | max Δχ² | Runtime / first row |
|---|---|---|---|
| 1,100 | 1,100 (shared) | 21.40 | 1.00 |
| 16,900 | 1,100 | 0.125 | 1.00 |
| 128,900 | 1,100 | 0.0118 | 1.04 |
| 1,024,900 (`accuracyboost: 1`, the default) | 1,100 (the default) | 0.0082 | 1.33 |
| 2,048,900 (`accuracyboost: 2`) | 1,300 (`internal_accuracyboost: 2`) | 0.0080 | 1.62 |

Runtime ratios use the first row of this table as the baseline, with the
same timed scope and machine. They compare sampling costs within this
project; absolute runtimes depend on the machine.

![Convergence of the FAST-PT vs cfastpt difference with the table density](cfastpt_vs_fastpt_convergence.png)

![The 30 comparison points, colored by the per-point difference](cfastpt_vs_fastpt_points.png)

Measured values:

- Test 16 (3x2pt): max $\Delta\chi^2 = 0.00018$ at the defaults,
  $0.00008$ at the pushed camb/cosmolike settings - smaller than
  cosmic shear's 0.0082 at the same points under the 3x2pt masked
  covariance.
- Test 17 (2x2pt): max $\Delta\chi^2 = 0.00004$ at the defaults and
  $0.00001$ pushed, the mildest of the three, with the TATT tables
  entering through galaxy-galaxy lensing alone.
- b2-activated variant (exploratory, not a shipped test:
  `LSST_B2_* = 1.0` fixed in BOTH implementations, every other
  setting the frozen 3x2pt contract): the one-loop galaxy-bias
  tables the frozen configuration turns off measure max
  $\Delta\chi^2 = 0.044$, with a floor of 0.013 at the IA-off null
  where only the bias tables differ. Doubling the FAST-PT boosts
  moves nothing (0.044408 to 0.044394): a density-independent
  numerics difference between the two bias implementations, well
  inside the 0.2 limit.
- `--mask=ones` (no scale cuts, all 1,560 points weighted): every
  sweep still passes. Cosmic shear measures max
  $\Delta\chi^2 = 0.097$ at the default
  camb/cosmolike settings - twelve times its M1 value, insensitive
  to the FAST-PT boosts - and 0.00012 at the pushed settings: the
  unmasked small scales amplify cosmolike's default integration
  error, not a FAST-PT grid deficiency. 3x2pt and 2x2pt measure
  0.0029 and 0.0027 at the defaults, 0.0015 and 0.0014 pushed.

> [!NOTE]
> The fastpt defaults hold this accuracy on their own; raising the
> boosts is a convergence test, not a need. cfastpt (`IA_code: 0`)
> remains the reference implementation.

**Step :one:** Compare the two implementations at the default CAMB and CosmoLike settings.

```bash
python -m pytest projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep or TestFastptTatt"
```

**Step :two:** Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep or TestFastptTatt" --high=1
```

### The Halofit vs EE2 checks <a name="halofit_ee2"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_halofit_ee2):
NL1 evaluates the cosmic-shear data vector and NL2 the 3x2pt one, each
with both nonlinear-power sources at the ten shared cosmologies.
Measured with the frozen M1 mask (the figure below):

- NL1 (cosmic shear): median $\Delta\chi^2$ 23.2, maximum 189.1;
  33.0 and 329.0 under `--mask=ones`.
- NL2 (3x2pt): median 25.4, maximum 204.0, largest at the
  high-omegam draws; median 4,292 and maximum 12,991 under
  `--mask=ones`.
- At the frozen cuts the shear block alone carries nearly the whole
  3x2pt disagreement, and the two nonlinear-P(k) sources are not
  interchangeable at this project's precision; without cuts the
  disagreement is dominated by the small scales the masks remove.

![The ten cosmologies, colored by the Halofit-vs-EE2 difference](halofit_vs_ee2_points.png)

### The EE2 modification tests <a name="ee2_tests"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2):
test 18 pins the physics of Cocoa's EuclidEmulator2 modifications
against the pre-modification build (commit `ff59f66`); test 19 is the
race check with EE2 on. Measured values:

- Test 18: max $\Delta\chi^2 = 8.6\times10^{-6}$ over the ten
  cosmologies (the modifications change no emulated physics).
- Test 19: the fresh and 10th-in-a-row fiducial agree to all eight
  printed decimals.

### Advisory checks (`test_emul2.py`, E1-E4) <a name="advisory_checks"></a>

These checks test the hybrid emulators: trained machine-learning
networks replace the Boltzmann code. There is no pass/fail; each
check prints four quantities:

| printed quantity | meaning |
|---|---|
| emulator χ² | the emulated pipeline evaluated at the fiducial point |
| drift | change against the stored emulator reference; nonzero means the installed emulator no longer reproduces its stored χ² |
| Absolute χ² score difference | the difference against the non-emulated χ² at the same cosmology |
| verdict | agrees at this configuration when the absolute χ² score difference is below 0.2, does not agree otherwise |

A race-condition check (OpenMP threading) runs as well, warning
instead of failing.

> [!NOTE]
> The trained-network files are read from
> `external_modules/data/emultrf`, not from the `frozen/` snapshot; the
> network device is pinned to `cpu` so the numbers do not depend on
> GPU availability.

Run them on their own:

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_emul2.py

### Scale-cut diagnostics (`test_scale_cut_diagnostics.py`) <a name="scale_cut_diagnostics"></a>

The scale-cut diagnostics of arXiv:2011.06469 — the logarithmic slopes
dlnC_ss/dlnk and dlnxi_pm/dlnk, and the response functions rf_C_ss and
rf_xi — are
notebook-facing functions with no role in the likelihood, so this
test is their only automated coverage. It checks, in one process on
the frozen TATT cosmic-shear fiducial, that every scalar and array
overload returns finite values, that the scalar overloads agree with
the matching array entries (they share the batch engines), and that
the response functions behave as normalized cumulative fractions.

The multipoles $\ell \le 20$ take a separate low-$`\ell`$ branch of
rf_C_ss. If $k$ underflowed to zero inside its normalization integrand
there, a guard would stop the process with `exit(1)`, which also kills
a Jupyter kernel running the notebook derivative cells; the test
evaluates $\ell = 3$ and 10 to keep that branch under check.

### Accuracy checks (`test_accuracy.py`, A1-A6) <a name="accuracy_checks"></a>

[Mechanism, setting meanings and cost order](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy):
check A0 scans one setting at a time on the 3x2pt NLA configuration
(including `accuracyboost: 5` as a stress test); A1-A6 re-evaluate
cosmic shear, 3x2pt and 2x2pt, in NLA and TATT, with every setting
pushed at once. This project's pushed values:

| setting | raised to |
|---------|-----------|
| `accuracyboost` (cosmolike) | 3 |
| `integration_accuracy` (cosmolike) | 10 |
| `internal_accuracyboost` (cosmolike) | 2 |
| `lmax` (cosmolike) | 200000 |
| `kmax_boltzmann` (cosmolike) | 40 |
| `AccuracyBoost` (CAMB) | 2 |
| `k_per_logint` (CAMB) | 50 |
| `kmax` (CAMB) | 50 |

Every likelihood yaml of this project and the notebook wrappers set
`internal_accuracyboost: 1.0`, the exact single-grid path; the C
library's own default, 0.5 (`structs.c`), applies only where no
caller sets it.

- The lsst_y1 scan measured
  $\Delta^T C^{-1} \Delta \le 10^{-9}$ against the single-grid path
  down to 0.27.

Run them on their own, or skip them (high-accuracy evaluations take
minutes):

    python -m pytest ./projects/lsst_y1/tests/data_vector/test_accuracy.py
    python -m pytest ./projects/lsst_y1/tests/data_vector --ignore ./projects/lsst_y1/tests/data_vector/test_accuracy.py

### The N-random-models check <a name="nmodels_check"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels):
50 seeded random points across the 3x2pt NLA prior, each scored with
every setting of the A-checks pushed at once against its own
default-settings vector. Model $m$ draws its point with the seed
$137 + m$, so every run repeats the same points and the same figure.
The pushed-settings vectors are stored in
`tests/frozen/nmodels_example2.npz`, so a run builds one model at the
default settings and evaluates the 50 points.

#### Running the N-random-models check <a name="nmodels_running"></a>

Use the activated `Cocoa/` directory and the thread settings in
[Running the tests](#run_tests).

**Compare with the saved vectors**

**Step :one:** Compare the ordinary predictions with the saved vectors.

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector/test_accuracy.py -k nmodels
```

If the prior, draw rules, fiducial or pushed settings change, refresh
the reference from the same environment.

**Refresh the saved vectors**

**Step :one:** Recompute and save the pushed predictions.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py --nmodels
```

`COCOA_ACCURACY_NMODELS_FIGURES` names the folder of the figure
(unset: the system temporary folder, so the run changes no project
file).

#### How the points are drawn <a name="nmodels_draw"></a>

The check is advisory: each $\Delta\chi^2$ only has to be finite. The
points are drawn from the priors of the frozen 3x2pt configuration,
used for this saved comparison: $\Omega_m$ in $[0.2, 0.5]$, and $\Lambda$CDM
with $w_0 = -1$ and $w_a = 0$ fixed. Three settings in
`tests/cocoa_test_utils.py` shape the draw:

- `NMODELS_BOX`: an optional override of the drawn boxes without a
  refreeze. It is `None` here: the frozen priors are the boxes.
- `NMODELS_HOLD`: every second model (seed 138, 140, ...) resets
  $\Omega_m$, $A_s$ and the lens biases to the fiducial after its draw,
  so only the other parameters vary ($H_0$, $n_s$, $\Omega_b$, the
  photo-z shifts, the shear calibrations and the IA amplitudes). Those
  models measure what the other parameters do to the accuracy.
- `NMODELS_AMPLITUDE_CUT`: every drawn lens bin keeps the amplitude
  ratio $(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2 \le 8$, the cut of
  the examples' prior.

#### The N-random-models figure <a name="nmodels_figure"></a>

The check prints a summary of each half and draws a figure:
$\Delta\chi^2$ against $\Omega_m$ and against the clustering-amplitude
ratio $A_s b_i^2/(A_s b_i^2)_{\rm fid}$ (the largest over the five lens
bins), and the plane of the two. A numerical error that is a fixed
fraction of the signal grows by that ratio, and its $\Delta\chi^2$
against the fiducial covariance by the ratio squared. Circles are drawn
across the prior; diamonds hold $\Omega_m$, $A_s$ and the biases at the
fiducial, so they stack at $\Omega_m = 0.3$ and ratio 1. The color
scale saturates at Δχ² = 1.

![LSST Y1 3×2pt prediction distances with saved Fisher contours](accuracy_nmodels_example2_seed137.png)

The upper-right panel shows the same points in Ωm–10⁹Aₛ with the
approximate 68% and 95% contours from the 3×2pt NLA Fisher reference.
The plot uses the recorded distances from a replay of the saved points.
[Saved contours](../fisher_reference/3x2pt/contours.json)
[Recorded distances](accuracy_nmodels_example2_seed137.txt)

#### Measured N-random-models results <a name="nmodels_results"></a>

The check, like every test in this folder, runs `integration_accuracy:
3`: the frozen references pin it through
`FROZEN_LIKELIHOOD_OVERRIDES = {"integration_accuracy": 3}` in
`tests/cocoa_test_utils.py`, while the examples ship level 0. **For
MCMC with real data, `integration_accuracy: 3` is the more cautious
option**; the FAQ
[Which accuracy settings should I choose?](../../README.md#accuracy_choice)
of the project README explains the choice.

Measured at the production non-Limber settings (no
early exit, cap `lmax_nonlimber: 200`), on the 50 stored models (seed
base 137):

| models | median Δχ² | maximum | at or above 0.2 |
|---|---:|---:|---:|
| drawn across the prior | 0.0126 | 0.365 | 1 of 25 |
| Ωm, Aₛ, b at the fiducial | 0.00342 | 0.0203 | 0 of 25 |

- With $\Omega_m$ and the clustering amplitude at the fiducial, the
  other parameters keep every model inside the 0.2 band, with the IA
  amplitudes drawn across their full boxes; the README FAQ
  [Which accuracy settings should I choose?](../../README.md#accuracy_choice)
  works through the quadrature aliasing behind the worst held points
  and the node counts per level.
- The one drawn model at or above 0.2 ($\Delta\chi^2 = 0.365$) sits at
  the edge of the matter-density box, $\Omega_m = 0.4997$; every other
  drawn model stays below $\Delta\chi^2 = 0.16$. The project accepts
  this corner as a documented judgment: the 3x2pt Fisher contours do
  not reach it.
- Above $\Omega_m = 0.5$ the error grows steeply: a 50-point study of
  the earlier $[0.1, 0.9]$ box found $\Delta\chi^2$ up to $1.9\times10^3$
  there, almost all of it in cosmic shear. The examples now impose
  $\Omega_m < 0.475$.

### Baryonic feedback checks <a name="baryon_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
the accuracy checks (BF) report the default-versus-pushed
$\Delta\chi^2$ with each feedback method on; the drift tests (BD) pin
each method's frozen prediction.

**Step :one:** Compare the accuracy settings for each feedback model.

```bash
python -m pytest projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

**Step :two:** Check the frozen feedback predictions and the external suppression table.

```bash
python -m pytest projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"
```

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
the frozen cosmic-shear fiducial under the default, each alternative
convention, and the default again. Measured values:

- default: $\chi^2 = 0.267263$ (the frozen reference exactly).
- linear: $\Delta\chi^2 = 6.3\times10^{-4}$; Steffen:
  $\Delta\chi^2 = 4.1\times10^{-5}$. Either interpolant change is far below
  the survey's statistical precision.
- Z_MID: $\Delta\chi^2 = 1.63$ - the half-bin z-column reading
  is the one photo-z convention that matters at this precision.

The figures below are regenerated by
`generate_photoz_convention_figure.py`:

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

### The non-Limber checks <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
`adopt_limber_gs` and `adopt_limber_gg` are both `0` (non-Limber
below the cap `lmax_nonlimber: 200`) in this project, because the
measured differences below are too large to absorb.

Galaxy-galaxy lensing (the test pins $\Delta\chi^2 = 1.888$ to 5%):

- $\Delta\chi^2 = 1.89$ for the 3x2pt data vector.
- The largest contributions come from the pairs
  with lens bin = source bin, (1,1), (0,0), (3,3), (2,2) with 0.66,
  0.65, 0.43, 0.38, and from pairs with the source bin in front of the
  lens bin, (3,2) and (4,3) with 0.39 and 0.21 (their signal is the
  intrinsic alignment of the sources times the lens density, two
  narrow kernels).

Galaxy clustering (the test pins $\Delta\chi^2 = 148.97$ to 5%):

- $\Delta\chi^2 = 149$ for the 3x2pt data vector, against 1.89 for
  the same comparison in galaxy-galaxy lensing.
- It grows with lens redshift: lens bins 4, 3, 2, 1, 0 contribute
  $\Delta\chi^2 =$ 57.9, 50.1, 27.7, 16.6, 4.1 (each bin's
  block alone).

### The sector-ladder cache check <a name="cache_ladder"></a>

The deterministic mixed-update ladder and its bitwise assertions are
described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder);
this project runs it on its cosmic-shear configurations in both
intrinsic-alignment models.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

The non-Limber $C_\ell$ of $w(\theta)$ (and of $\gamma_t$ where
`adopt_limber_gs: 0`) are computed in blocks of 16 multipoles, and a
lens bin (clustering) or lens-source pair (lensing) whose $C_\ell$
agrees with the Limber $C_\ell$ within a tolerance at the end of a
block takes the Limber values from there: the early exit. The switch
multipole is an integer that moves with the parameters, so a
finite-difference derivative whose stencil straddles a switch sees a
step in the model, which a Fisher matrix reads as information. The
likelihood keys `nonlimber_tolerance_gg` and `nonlimber_tolerance_gs`
set the tolerances, and `0` removes the exit; `accuracyboost` $> 1$
divides a nonzero tolerance in use by $1 + 2\,(\mathrm{boost} - 1)$.
The Fourier data vectors (`C_gg_tomo_ells`, `C_gs_tomo_ells`) never
take the exit.

This project ships both keys at `0.0`: production and Fisher
derivatives run without the early exit. At the core default tolerances
(0.002 for clustering, 0.01 for lensing) the exit moves the data
vector, relative to tolerance 0 at the same accuracy, by $\Delta\chi^2$
up to 20.0 over the 25 drawn N-random-models points and up to 0.839
over the 25 held ones, almost all in $\gamma_t$; removing it costs
4-6% of cosmolike's time per evaluation.

The production cap is `lmax_nonlimber: 200`. Across the examples'
prior box with the amplitude cut (the N-random-models points), cap 150
differs from cap 200 by $\Delta\chi^2$ up to 2.43 over the 25 drawn
models (7 of 25 at or above 0.2; the largest blocks are $\gamma_t$ at
2.56 and $w(\theta)$ at 1.23) and up to 0.292 over the 25 held models
(1 of 25). The worst drawn models combine $A_s$ above
$4.6\times10^{-9}$ with NLA amplitudes or redshift powers of magnitude
up to 4.6: the non-Limber correction left above $\ell = 150$ grows
with the amplitudes while the covariance stays fiducial. The higher
cap costs 9% of cosmolike's time per evaluation (188 to 205 ms at 4
OpenMP threads).

`test_nonlimber.py::TestNonLimberTolerance` builds the `example2` (3x2pt, NLA) model
once and runs the shared checks of `nonlimber_tolerance_suite`
(`cosmolike_core/shared_test_units/suites.py`): the frozen $\chi^2$, the
documented defaults and a bit-for-bit tolerance round trip (tests 1-2);
the early exit at the core defaults moves only $\gamma_t$ and
$w(\theta)$, and by a bounded $\delta^T C^{-1} \delta$ (test 3); the
stencil noise of the $w_0$, $w_a$ and `LSST_B1_5` derivative columns
with and without the early exit (test 4); the FKEM hand-off at the caps
`lmax_nonlimber` = 150 and 200 (test 5: a step at the hand-off would
raise the noise at the lower cap, where the FKEM-Limber difference is
largest); the low-rank (SVD) engine next to FKEM at caps 150 and 200,
with the galaxy-shear cap matched between the engines in each pair
(test 6); that a negative or nonfinite tolerance is refused (test 7);
the accuracy-boost scaling of the tolerances in use (test 8); and that
the production state returns bit for bit (test 9). The noise is
$\sigma$ of `get_stencil_noise`
(`cosmolike_notebook_utils/fisher.py`): the whitened fourth difference
of five evaluations spaced $h = 0.025$ apart, in $\sqrt{\chi^2}$ units,
the jitter one evaluation adds to a derivative column.

Measured with 4 OpenMP threads, $\sigma$ in $\sqrt{\chi^2}$ units:

| stencil noise σ | w₀ | wₐ | `LSST_B1_5` |
|---|---|---|---|
| core default tolerances, cap 150 | 7.26e-3 | 6.54e-3 | 6.47e-3 |
| tolerance 0, cap 150 | 9.51e-4 | 3.76e-4 | 6e-13 |
| tolerance 0, cap 200 (production) | 9.51e-4 | 3.77e-4 | - |

Both tolerances act here (`adopt_limber_gs: 0`). The early exit at the
core defaults moves the fiducial vector by $\delta^T C^{-1} \delta$ =
4.10e-2 ($\gamma_t$ 3.41e-2, $w(\theta)$ 5.4e-3; test 3 bound 0.1),
and the largest $|C_\ell^{\rm FKEM}/C_\ell^{\rm Limber} - 1|$ over
the lens bins is 1.7e-3 / 6.5e-4 at $\ell$ = 149 / 199. Test 4 bounds
every tolerance-0 column by 2e-3; test 5 allows cap 150 at most 1.1
times cap 200; test 6 allows the SVD noise at most 1.15 times FKEM
(the matched-cap run is recorded in
`tests/nonlimber_matched_caps_20261119.json`).

Run it alone with

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance
```

## Hybrid-emulator accuracy test

**Mechanism.** Compare the candidate emulator's predictions with CAMB at
the same saved cosmologies and nuisance values. Score the prediction
differences using the benchmark mask and covariance.

CAMB supplies the reference distances and matter power. EMUL2 supplies
its own distances, matter power, sound horizon and σ₈. Both routes use
the H₀ values in the saved point tables.

[compare_emulator_camb.py](../compare_emulator_camb.py) reads the saved
[benchmark](../fisher_reference/) and its 50 broad and 25 focused cosmologies.
The selected examples disable HOD galaxy spectra and halo-model intrinsic
alignments, so the observables use total matter. Both routes use plain
`mead2020`. The prediction difference includes the emulated distances and
power, as well as differences in wavenumber coverage and extrapolation.

<!-- hybrid-emulator figure -->
### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison intersects the sampled priors with the analysis limits
below and the emulator support cuts. Archived points and plots retain the
ranges recorded when they were generated.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

Both benchmarks also carry the support caps of the EMUL2 examples, and
the test folds them into the same box:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

The Fisher matrix, its bounded samples, the contours and the focused
points therefore stay inside the emulator range. Other sampled
coordinates retain the project priors. A supplied point table with a row
outside the box, caps included, is refused. Rows outside the other EMUL2
support cuts, or with CAMB $`\sigma_8`$ outside $`[0.6, 1.0]`$, are listed
as not scored; random and focused draws outside them are drawn again.

### Saved comparison figures <a name="emulator_figures"></a>

The saved tables intersect this range with the benchmark priors. CAMB uses
one massive species with $\sum m_\nu=0.06$ eV. Both model routes evaluate
the same 50 broad points (open symbols) and 25 focused points (filled symbols).
The solid and dashed curves show the saved 68% and 95%
nuisance-marginalized Fisher regions.

CAMB uses `AccuracyBoost: 1.05` for both probes. Cosmic shear uses
`k_per_logint: 10` and `kmax: 5.0`. Full 3×2pt uses `k_per_logint: 15`
and `kmax: 7.5` from its evaluation configuration.

Both probes gave finite comparisons at every saved point. That result
and the figures below come from the saved tables, which E5 refuses until
they are regenerated (see the NOTE below); their rerun is pending
(regeneration).

![LSST Y1 - Cosmic Shear](figures/emulator_precision.png)

![LSST Y1 - 3×2pt](figures/emulator_precision_3x2pt.png)

<!-- end hybrid-emulator figure -->

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5, the pytest wrapper of this comparison in `test_emul2.py`, reads the
saved `benchmark.yaml` for [cosmic shear](../fisher_reference/)
or [full 3×2pt](../fisher_reference/3x2pt/).
The benchmark fixes the likelihood, data selection, sampled parameters,
fiducial and normal numerical controls.

**Physics guard.** Each benchmark carries the CAMB block of its example:
plain `mead2020` with `nnu: 3.046` and `standard_neutrino_neff: 3.046`.
Before any model is built, E5, the [FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block differs. E5 also refuses a saved reference, or a focused
table taken from one, whose recorded physics differs or is missing. The
error names the file, each difference and the regeneration command.

> [!NOTE]
> The saved references in `tests/fisher_reference/` record Halofit
> `takahashi` (cosmic shear) or no physics (3×2pt), and their broad
> tables hold points with $`n_s > 1.0625`$. E5 refuses them, with or
> without `--no-fisher`, until they are regenerated; see
> [Regenerating the saved reference](#fisher_reference_regeneration).

The full 3×2pt benchmark uses `EXAMPLE_EVALUATE2.yaml` and its own
959-row mask, covariance and fixed nuisance point. Its saved Fisher uses
the matching 29-coordinate notebook derivative archive. The likelihood
Fisher term agrees when rebuilt using the shipped masked covariance. The
frozen reference transforms the archive's `(w0, wa)` derivatives to
`(w, w0pwa)`, applies the benchmark priors and retains the galaxy-bias,
photo-redshift, intrinsic-alignment and shear-calibration nuisance columns.

The accuracy test evaluates CAMB and the candidate at the saved
[50 broad and 25 focused points](../fisher_reference/) and stores both
vectors, the covariance-weighted error, and point status under
`chains/matter_emulator_points/`. Nuisance inputs are
held at the evaluate fiducial. Missing CAMB predictions or a comparison
with no valid vectors fails E5. The E5 adapter treats large prediction errors
as advisory. The strict standalone command also checks the error threshold.

### Running the comparison <a name="emulator_running"></a>

Run from activated Cocoa. The installed emulator weights are the default.
To select another candidate, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`.
The model checkout must contain
`emulmps/w0wa_mead2020/emulator_mead2020.keras` and its `metadata.joblib`.

**Step :one:** Set four OpenMP threads and one BLAS thread per rank.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:** Choose a comparison command.

- Pytest

      python -m pytest projects/lsst_y1/tests/data_vector/test_emul2.py -k e5

- Serial

      python projects/lsst_y1/tests/compare_emulator_camb.py --advisory

- Linux MPI

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py \
        projects/lsst_y1/tests/compare_emulator_camb.py --mpi --advisory

- macOS (arm) MPI

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/compare_emulator_camb.py --mpi --advisory

Add `--probe 3x2pt` to the standalone or MPI command to select full 3×2pt.
Omit `--advisory` to enforce the standalone threshold of $`\Delta\chi^2 < 1`$.
Use `--limit` to set another threshold. A custom draw uses `--models`
and `--seed`.

The shared plot uses saved 68% and 95% bounded Fisher contours with
nuisance parameters marginalized. The reference records the matrix, priors,
fiducial and data selection. Use `--fisher-reference` to select a saved
reference directory or `--no-fisher` to show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

**Step :one:** From activated Cocoa, select the directory of a completed run.

```bash
python projects/lsst_y1/tests/compare_emulator_camb.py --plot-only /path/to/run
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` rebuilds the saved
reference of one benchmark. It runs the [quick FoM screen](#fom-convergence)
and then draws both point tables anew:

| Table | How the run draws it |
| --- | --- |
| `prior_50.txt` | 50 uniform draws, seed 137, inside the test box (support caps included), with $`\Omega_b h^2 < 0.035`$, inside the EMUL2 support cuts and with CAMB $`\sigma_8`$ in $`[0.6, 1.0]`$ |
| `focused_25.txt` | 25 draws from the bounded samples of the new Fisher matrix, seed 10137 |

`reference.json` records the physics of the run and how both tables were
drawn. The run refuses `--ladder` and does not use a `--points` or
`--local-points` table. E5 comparisons read the saved tables; only this
run replaces them.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The commands below use the macOS
launcher; on Linux, use the `mpirun` options of that section.

**Step :one:** Compute a candidate reference for one probe.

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

The run writes the candidate to `reference/` inside the output folder;
`tests/fisher_reference/` is not changed.

**Step :two:** Review the candidate's tables and contours, then replace
the files of the probe's folder under `tests/fisher_reference/` with them.

## CMB emulator accuracy <a name="cmb_emulator_accuracy"></a>

**Mechanism.** The acoustic-scale emulator calculates $`H_0`$ from
$`100\theta_*`$, and the spectrum emulator predicts the temperature and
polarization spectra. The comparison with CAMB includes both emulator
errors. Plik, the Planck TT, TE and EE likelihood over $`35\leq\ell\leq396`$,
supplies the covariance for the prediction-distance statistic
$`\Delta\chi^2`$. Foreground and calibration parameters stay fixed.

[compare_cmb_emulators_camb.py](../compare_cmb_emulators_camb.py) reads the
CMB theory blocks of [the ΛCDM sampler](../../mcmc/EXAMPLE_EMUL2_MCMC2.yaml).
It tests three cosmologies inside its priors, varying the densities,
primordial amplitude, spectral index and expansion rate together. Their
prediction distances range from **1.9 × 10⁻³ to 5.3 × 10⁻³**, below 0.2.
This checks the CMB contribution; the survey comparison is separate.

![CMB emulator residuals](figures/cmb_emulator_residuals.png)

The curves show emulator minus CAMB in percent. TT and EE use their
respective CAMB spectra as denominators; TE uses
$`\sqrt{C_\ell^{TT}C_\ell^{EE}}`$ to remain finite at its zero crossings.

<details>
<summary>The three tested cosmologies</summary>

| Input | Fiducial | Test A | Test B |
| --- | ---: | ---: | ---: |
| H₀ (km/s/Mpc), for the CAMB reference | 67.32 | 71 | 62 |
| Ωb h² | 0.022383 | 0.023 | 0.0215 |
| Ωc h² | 0.12011 | 0.1135 | 0.13 |
| 10⁹ Aₛ | 2.1 | 2.23 | 1.94 |
| nₛ | 0.966 | 0.98 | 0.95 |

All points fix τ = 0.055, w₀ = −1 and wₐ = 0, with neutrino mass 0.06 eV.
CAMB uses one massive neutrino and N_eff = 3.046. The emulator has no
N_eff input; its installed training metadata does not record that fixed
value. CAMB first supplies the acoustic scale
at the tabulated H₀. The emulator then receives that scale and predicts
its own H₀. Input coordinates retain their defining digits; results use
two significant figures. The [saved measurements](figures/cmb_emulator_accuracy.json)
and [paired spectra](figures/cmb_emulator_accuracy.npz) reproduce the figure.

</details>

### Running the CMB comparison

Use activated Cocoa in the main `Cocoa/` directory.

**Step :one:** Set the CPU environment.

- Linux

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=close \
        OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=4 OMP_DYNAMIC=FALSE OMP_PROC_BIND=disabled \
        OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 \
        MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:** Compute the three comparisons and save their spectra and figures.

```bash
python projects/lsst_y1/tests/compare_cmb_emulators_camb.py \
  --output projects/lsst_y1/chains/cmb_comparison/accuracy.json
```

The command returns a nonzero status if any prediction distance is not
finite or reaches 0.2. To redraw the saved figure without model evaluations,
run this alternative:

```bash
python projects/lsst_y1/tests/compare_cmb_emulators_camb.py \
  --redraw projects/lsst_y1/tests/data_vector/figures/cmb_emulator_accuracy.json
```

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Fisher matrices of this
project (figures of merit, MCMC proposal covariances) use the first
joint rung of the `--ladder` runs:

| Control | Examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 1 |
| CosmoLike `nonlimber_accuracyboost` (galaxy clustering) | 1 | 16 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` (cosmic shear) | 10 | 50 |
| CAMB `k_per_logint` (3×2pt) | 15 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 0, 0 (already off) | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike controls and CAMB together (CAMB `AccuracyBoost` 1.05 → 2 and
`k_per_logint` 10 or 15 → 50), and it keeps the non-Limber early exit
off for every derivative (the examples already set it off), because a
switch multipole that moves with the parameters puts steps into the
finite-difference derivatives ([non-Limber early-exit
checks](#nonlimber_tolerance)).

### Measured FoM changes along the ladder <a name="fom_ladder_results"></a>

The `--ladder` runs fill the table below. Each run gives three FoM
targets from one Fisher matrix: $`(w_0,w_a)`$; $`(10^9 A_s,\Omega_m)`$
with $`w_0,w_a`$ marginalized; and $`(10^9 A_s,\Omega_m)`$ in ΛCDM, with
$`w_0=-1`$, $`w_a=0`$ fixed. The column "MCMC settings as run (early
exit on) → Fisher setting" compares the full Fisher matrix at the MCMC
settings exactly as an MCMC uses them, early exit included, with the
Fisher setting: it is the test of whether the MCMC settings are enough
for Fisher. Every ladder rung, Default included, runs with the early
exit off, so the column "Examples (early exit off) → Fisher setting"
measures only the accuracy controls. The ladder raises CAMB and
CosmoLike together, so the table does not separate CAMB's own share. A
negative entry means the coarser setting overestimates the FoM. The last
step, between the two highest rungs, decides the pass (below 1%).

| Probe | FoM pair | MCMC settings as run (early exit on) → Fisher setting | Examples (early exit off) → Fisher setting | Fisher setting → next rung | Last step |
| --- | --- | ---: | ---: | ---: | ---: |
| shear | $`(w_0,w_a)`$ | | | | |
| shear | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | | | | |
| shear | $`(10^9 A_s,\Omega_m)`$, ΛCDM | | | | |
| 3×2pt | $`(w_0,w_a)`$ | | | | |
| 3×2pt | $`(10^9 A_s,\Omega_m)`$, $`w_0,w_a`$ free | | | | |
| 3×2pt | $`(10^9 A_s,\Omega_m)`$, ΛCDM | | | | |

> [!NOTE]
> Every value cell of this table awaits the rerun of the ladders on the
> HMCode2020 benchmark.

Fisher matrices never use the MCMC example settings as they are: the
early exit is off for every derivative and the accuracy controls, CAMB
included, are raised to the Fisher setting. How much the raised controls
change the FoM of this project, and how much it moves above the Fisher
setting, are pending: the ladders ran on a benchmark with Halofit
(`takahashi`) and are rerun on the HMCode2020 benchmark.

The ΛCDM rows need a separate `--lcdm` run, because the CPL fiducial of
these examples is $`w_0=-0.9`$; they are pending.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
$`w_0`$ and $`w_a`$ after the nuisance parameters are allowed to vary.
This CAMB test uses the ordinary accuracy and physical prescription of each
benchmark to build one full local Fisher matrix. The figure of merit is
$`1/\sqrt{\det C_{w_0,w_a}}`$, with nuisance parameters marginalized in the
Gaussian approximation. The sampled pair $`w_0,w_0+w_a`$ has the same ellipse
area. Gaussian prior curvature enters the Fisher matrix, and prior bounds
limit the stencil positions.

**Mechanism.** The test computes every derivative at the default
settings. To estimate numerical noise it takes fourth differences of the
five predictions used for each derivative. By default, the step is 2.5%
of a nonzero fiducial magnitude or one tenth of the proposal width at
zero. Both benchmarks use an absolute step of $`2\times10^{-4}`$ for the
source-bin 5 photo-z shift `LSST_DZ_S5`. All steps fit inside the priors.

### Why one full Fisher calculation is enough for this estimate <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and artificially tighten a forecast. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the default calculation gives $`F_0=D^{\mathsf T}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the dark-energy pair; taking its 2×2 block from the **full
inverse** $`S`$ includes the marginalization over the other parameters.

The noise model assigns an average diagonal Fisher contribution
$`a_j=\langle e_j^{\mathsf T}C^{-1}e_j\rangle`$ to derivative $`j`$, where
$`e_j`$ is the derivative error. To first order the FoM then changes by
$`\delta\ln\mathrm{FoM}\simeq\frac12\sum_j R_j^2\,a_j\,\sigma_j^2`$,
with $`\sigma_j^2=S_{jj}`$ the marginalized variance of parameter $`j`$ and
$`R_j^2=S_{j,w}S_{ww}^{-1}S_{w,j}/\sigma_j^2`$ the fraction of that variance
shared with the dark-energy pair. Noise therefore matters most in the
derivatives with large weights $`R_j^2\sigma_j^2`$; the test refines only
those selected derivatives at each higher setting.

The estimate treats the derivative errors as centered and uncorrelated.

```math
F_q \simeq F_0 + \operatorname{diag}(a_q), \qquad S_q = F_q^{-1}.
```

Here $`F_0`$ is the full default Fisher matrix, and each entry in
$`a_q`$ is a fourth-difference estimate of the noise for one selected
derivative at setting $`q`$, weighted by the inverse data covariance. The FoM
uses the dark-energy block of $`S_q`$. All refinements reevaluate the
same selected derivatives. Their noise estimates use the same selection
at the default and higher settings. The reported estimate evaluates these
small matrices directly, not the first-order formula above: the FoM ratio
of setting $`q`$ to the default is
$`\mathrm{FoM}[F_0+\operatorname{diag}(a_q)]/\mathrm{FoM}[F_0+\operatorname{diag}(a_0)]`$.

Only the default setting needs every derivative; the higher settings
reuse $`F_0`$ and measure the selected $`a_j`$. Both sides of the ratio
use the same selected derivatives, so $`F_0`$ itself need not be
noise-free. This estimates convergence under the diagonal-noise model;
it does not establish the absolute FoM accuracy. Noise in the other
derivatives and smooth shifts of any derivative remain unmeasured.

### Quick screen <a name="fom_quick_screen"></a>

Without `--ladder`, the check runs the four settings below and passes
when the estimated FoM change between the last two
(Highest → Highest+1) is below 1%. It keeps the non-Limber radial boost
at its example value, so it cannot find the Fisher setting for probes
with galaxy clustering; it is a quick check only. The Fisher setting
comes from the `--ladder` runs above.

Right after Default, the screen (and every `--ladder` run) computes
"MCMC (as run)": the full Fisher matrix at the example settings with the
yaml's non-Limber early exit, as an MCMC runs them. Its row in
`fom_accuracy.tsv` gives the exact FoM ratio to Default for each target
and has no verdict. The row is the Default calculation, not recomputed,
where the early exit cannot act: cosmic shear alone, Fourier-space
spectra, or a benchmark with both tolerances at 0 (both benchmarks here);
the row says which. The screen reports the three targets of the Result
block and passes only when every target passes.

| Control | Default | Higher | Highest | Highest+1 |
| --- | ---: | ---: | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 | 3 | 4 |
| CosmoLike `integration_accuracy` | 0 | 1 | 2 | 3 |
| CAMB `AccuracyBoost` | 1.05 | 2 | 3 | 4 |
| CAMB `k_per_logint` (Cosmic shear) | 10 | 50 | 75 | 100 |
| CAMB `k_per_logint` (3×2pt) | 15 | 50 | 75 | 100 |

The default is cosmic shear. Use `--probe 3x2pt` for 3×2pt.

### Running the FoM checks <a name="fom_running"></a>

Run from the main `Cocoa/` directory with the Cocoa environment activated.

**Step :one:** Set four OpenMP threads and one BLAS thread per rank.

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

**Step :two:** Run the check with two MPI ranks.

- Linux

      "${CONDA_PREFIX}"/bin/mpirun -n 2 --oversubscribe \
        --mca pml ob1 --mca btl vader,tcp,self \
        --bind-to core:overload-allowed --map-by numa:pe="${OMP_NUM_THREADS}" \
        python -m mpi4py projects/lsst_y1/tests/check_fom_convergence.py --mpi

- macOS (arm)

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi

The run directory contains `fisher/fom_accuracy.tsv`, the effective
settings, and the measured and omitted columns.

**Step :three:** Run the ladders behind the Result block, one per probe,
with fresh `--output` folders. Each run writes its rung table to
`fisher/fom_accuracy.tsv`. The commands below use the macOS launcher; on
Linux, use the `mpirun` options of Step :two:.

- shear

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe shear --ladder joint \
        --output projects/lsst_y1/chains/fom_ladder/shear

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt --ladder radial_then_joint \
        --output projects/lsst_y1/chains/fom_ladder/3x2pt

Add `--lcdm` and a new `--output` folder for the ΛCDM rows.

## Appendix <a name="appendix"></a>

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

The snapshot-protection mechanism is described in
[the shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen).
This project's `frozen/` holds:

| `frozen/` entry | holds |
|---|---|
| `frozen_config_example1.py` | cosmic shear: the complete cobaya configuration as a yaml string, plus the exact evaluation point |
| `frozen_config_example2.py` | 3x2pt: the complete cobaya configuration as a yaml string, plus the exact evaluation point |
| `frozen_config_example2_2x2pt.py` | 2x2pt: the complete cobaya configuration as a yaml string, plus the exact evaluation point |
| `frozen_config_emul2_example1.py` | cosmic shear with the hybrid emulators: the complete cobaya configuration as a yaml string, plus the exact evaluation point |
| `frozen_config_emul2_example2.py` | 3x2pt with the hybrid emulators: the complete cobaya configuration as a yaml string, plus the exact evaluation point |
| `data/` | the tests' own copy of the data vectors, covariance, n(z), and masks, plus the TATT and baryonic-feedback vectors the generator writes |
| `reference_chi2.json` | the reference χ² values, one per configuration and variant |
| `nmodels_example2.npz` | the stored points and high-accuracy vectors of the [N-random-models check](#nmodels_check), written by `--nmodels` |
| `emulator_precision/` | broad (`prior_50.txt`) and focused (`focused_25.txt`) cosmology tables; no test reads them (the hybrid-emulator test reads its tables from `fisher_reference/`) |
| `EXAMPLE_EVALUATE1.yaml` | snapshot of the cosmic-shear example, kept only so a human can diff how the live example drifted since the freeze |
| `EXAMPLE_EVALUATE2.yaml` | snapshot of the 3x2pt example, kept only so a human can diff how the live example drifted since the freeze |
| `EXAMPLE_EMUL2_EVALUATE1.yaml` | snapshot of the hybrid cosmic-shear example, kept only so a human can diff how the live example drifted since the freeze |
| `EXAMPLE_EMUL2_EVALUATE2.yaml` | snapshot of the hybrid 3x2pt example, kept only so a human can diff how the live example drifted since the freeze |

All TATT variants evaluate against `frozen/data/tatt_lsst_y1.dataset`,
the synthetic vector generated at freeze time
([why](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change to the data vectors, n(z), covariance, examples,
or likelihood defaults requires a re-freeze. The `_meta` block of
`frozen/reference_chi2.json` records when the current references were
generated.

We assume users are in the Conda cocoa environment from a previous
`conda activate cocoa` command, that the shell is bash, and that the
current folder is the cocoa main folder `cocoa/Cocoa`.

**Step :one:**: activate the private Python environment by sourcing
the script `start_cocoa.sh`

    source start_cocoa.sh

**Step :two:**: rebuild the snapshot

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --overwrite

It deletes and rebuilds `frozen/` from the current project, prints one
reference $\chi^2$ per configuration and variant (ten values), and
rewrites the manifest. This step does not write the baryonic-feedback
vectors of `test_matter_power.py`, and it keeps the stored vectors of the
[N-random-models check](#nmodels_check) (`frozen/nmodels_example2.npz`);
regenerate those with `--nmodels` when that check asks for it. No step
writes `frozen/emulator_precision/`, so `--overwrite` removes it.

**Step :three:**: write the baryonic-feedback vectors

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --baryons

It evaluates each feedback method once, writes its vector and dataset
file under `frozen/data/`, and re-pins the manifest. Review the
printed $\chi^2$ values of both steps before committing: they become
the new references the tests compare against.
