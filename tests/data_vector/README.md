# Data-vector and likelihood tests

The frozen snapshot `frozen/` and its manifest `manifest_sha256.json`
live in the parent `tests/` directory; the paths below are relative to
it.

The reference checks detect changes in predictions and $\chi^2$.
Evaluating several points in one process tests whether an earlier
cosmology leaves stale state. Repeated and multi-threaded evaluations
also test for results that depend on OpenMP thread scheduling.
Separate advisory comparisons measure hybrid-emulator accuracy against CAMB.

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
    4. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    5. [The EE2 modification tests](#ee2_tests)
    6. [Advisory checks](#advisory_checks)
    7. [Scale-cut diagnostics](#scale_cut_diagnostics)
    8. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Candidates and selection](#native_integration_selection)
        3. [Measured native integration results](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    9. [Accuracy checks](#accuracy_checks)
    10. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    11. [Baryonic feedback checks](#baryon_checks)
    12. [The photo-z convention checks](#photoz_conventions)
    13. [The non-Limber checks](#nonlimber_checks)
    14. [The sector-ladder cache check](#cache_ladder)
    15. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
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
  With SVD rank 5, SVD cap 200 and the ordinary FKEM cap of 225,
  the two predictions differ by $\Delta\chi^2=1.9\times10^{-3}$.
  [Settings and scores](figures/nonlimber_engine_fiducial.json) ·
  [Eight masked predictions and their precision](figures/nonlimber_engine_fiducial.npz)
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
50 Mpc⁻¹. The pushed likelihood requests power to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹, which sets the
effective CAMB transfer cutoff.

| Setting | Ordinary value |
| --- | ---: |
| `AccuracyBoost` | 1.05 |
| `k_per_logint` | 10 |
| `kmax` (Mpc⁻¹) | 10 |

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

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

At the ordinary CAMB and CosmoLike settings, the sweep varies the TATT
parameters at 30 common points. Each entry is the largest prediction
distance from CFASTPT over those points, with the frozen mask. The refined
calculation doubles both FAST-PT grid boosts.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 1.9×10⁻⁴ | 1.5×10⁻⁴ |
| 3×2pt | 2.0×10⁻⁴ | 1.8×10⁻⁴ |
| 2×2pt | 4.0×10⁻⁵ | 4.0×10⁻⁵ |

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

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

**Mechanism.** NL1 predicts cosmic shear and NL2 predicts the full 3×2pt
data vector at ten common cosmologies. At each point, the same linear
CAMB power, intrinsic alignments, redshift distributions and scale cuts
enter three calculations of the nonlinear matter power.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The squared distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the
survey precision for the selected mask. The feedback comparison includes
both the change of gravity-only prescription and the response to feedback.
These are physical model differences. The checks require finite,
nonnegative distances and verify that activating feedback changes the
predicted data vector. The median and range below cover the ten
cosmologies with the frozen survey mask.

| Probe | Gravity-only HMCode2020, median (range) | HMCode2020 with feedback, median (range) |
| --- | ---: | ---: |
| Cosmic shear | 44 (1.0–76) | 1.6×10² (28–2.3×10²) |
| 3×2pt | 46 (1.5–83) | 1.7×10² (29–2.4×10²) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt) ·
[PDF figure](figures/hmcode2020_vs_ee2.pdf)

**Step :one:** From the activated `Cocoa/` directory, run both probes with
the frozen survey mask.

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The two files in `projects/lsst_y1/chains/nonlinear_comparison/frozen/`
retain $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The `--mask=ones` option repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step :two:** Redraw the prediction distances from the two saved tables.

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py \
  --redraw projects/lsst_y1/chains/nonlinear_comparison/frozen
```

### The EE2 modification tests <a name="ee2_tests"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2):
test 18 pins the physics of Cocoa's EuclidEmulator2 modifications
against the pre-modification build (commit `ff59f66`); test 19 is the
race check with EE2 on. Measured values:

- Test 18: the largest prediction distance was
  $\Delta\chi^2=1.1\times10^{-5}$ over the ten cosmologies.
- Test 19: the fresh and 10th-in-a-row fiducial agree to all eight
  printed decimals.

### Frozen emulator checks (`test_emul2.py`, E1–E4) <a name="advisory_checks"></a>

E1 and E3 compute the observed-data χ² at the frozen cosmic-shear and
3×2pt EMUL2 fiducials. Each score must remain within 0.2 of the stored
score for the same emulator configuration. A change in emulator weights,
likelihood, or numerical implementation can move that score. The inputs
use CPU inference and the installed `external_modules/data/emultrf` weights.

E2 and E4 test repeatability by evaluating nine intervening cosmologies
before returning to the same fiducial. E5 measures emulator **prediction
accuracy** against CAMB using two model vectors at matched physical
inputs. [Emulator comparison and its settings](#emulator_benchmarks)

**Step :one:** Use the activated environment and thread settings in
[Running the tests](#run_tests).

**Step :two:** Run the four frozen checks.

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector/test_emul2.py \
    -k TestEmul2Advisory
```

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

### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy):
at each cosmology, evaluate the prediction with a candidate CosmoLike
integration setting and again with a higher-order reference
calculation, and score the difference with $`\Delta\chi^2`$ against the
masked covariance of the likelihood. Both calculations share the mask,
covariance, physical model and CAMB power spectra, so the distance
measures the integration error alone.

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2x2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3x2pt, each with NLA and with TATT
intrinsic alignments. The configurations retain the stored survey and IA
inputs, use ordinary CAMB settings (1.05/10/10, HMCode2020 and
$N_{\rm eff}=3.046$), and read the current FKEM cap and exits from each class.

`integration_accuracy` is the global integration-accuracy level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance; raising the level increases the number of
nodes of every radial integral. Level 0 still uses a nonzero number of
nodes:

    cosmic shear: 96 nodes
    galaxy-galaxy lensing: 64 nodes
    galaxy clustering: 128 nodes

On top of the global level, three keys multiply the node count of one
observable only:

| Observable | Key | Shipped | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **3** | **7** |
| Cosmic shear $`\xi_\pm`$ | `integration_accuracy_ss` | 1 | 1 |
| Galaxy–galaxy lensing $`\gamma_t`$ | `integration_accuracy_gs` | 1 | 1 |
| Galaxy clustering $`w(\theta)`$ | `integration_accuracy_gg` | 1 | 1 |

The reference uses level 7, where each of the three rules reaches its
cap of 8192 nodes, so its multipliers of 1 do not mean fewer nodes.

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The test ranks the 50 saved AX99 states by two physical quantities and keeps
ten. The table preserves the actual seeds, including the fresh seeds of
replacement draws. [Input coordinates and provenance](../nmodels_points_example2.npz)

- five drawn models with the largest clustering-amplitude ratio
  $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$;
- five held models ($`\Omega_m`$, $`A_s`$ and the lens biases at the
  fiducial) with the largest NLA redshift power $`\eta`$
  (`LSST_A1_2`).

The first group tests the galaxy-clustering and galaxy–galaxy lensing
integrals, whose error grows with the amplitude ratio. The second
group tests the alignment terms of cosmic shear, where the factor
$`((1+z)/1.62)^{\eta}`$ weights the high-redshift end of the source
n(z); the project README explains this aliasing in
[Which accuracy settings should I choose?](../../README.md#accuracy_choice).

| Seed | Group | $`\Omega_m`$ | $`10^9 A_s`$ | Amplitude ratio | $`\eta`$ |
| ---: | --- | ---: | ---: | ---: | ---: |
| 159 | drawn | 0.226 | 3.02 | 4.97 | −2.10 |
| 192 | drawn | 0.263 | 2.65 | 3.60 | −4.05 |
| 169 | drawn | 0.445 | 2.30 | 3.49 | 2.64 |
| 191 | drawn | 0.416 | 3.43 | 3.20 | −1.01 |
| 201 | drawn | 0.354 | 3.48 | 2.95 | 0.92 |
| 142 | held | 0.300 | 2.10 | 1 | 4.61 |
| 138 | held | 0.300 | 2.10 | 1 | 4.38 |
| 176 | held | 0.300 | 2.10 | 1 | 3.69 |
| 194 | held | 0.300 | 2.10 | 1 | 3.57 |
| 150 | held | 0.300 | 2.10 | 1 | 3.24 |

The test prints these values for every point. Cosmic shear uses the
same points restricted to its own parameters (it has no lens
parameters). TATT adds the fixed values

    LSST_A2_1: 0.05
    LSST_BTA_1: 0.05
    LSST_A2_2: -1.51541

One warm-up evaluation at the stored fiducial fills the caches before
the ten scored points.

#### Candidates and selection <a name="native_integration_selection"></a>

The check measures nine candidate settings, listed in the order that
breaks ties:

| Candidate | `integration_accuracy` | `_ss` | `_gs` | `_gg` |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1 | 1 | 1 |
| 2 | 0 | 1 | 4 | 2 |
| 3 | 0 | 1 | 2 | 2 |
| 4 | 0 | 1 | 4 | 4 |
| 5 | 0 | 2 | 4 | 2 |
| 6 | 1 | 1 | 1 | 1 |
| 7 | 1 | 1 | 2 | 2 |
| 8 | 2 | 1 | 1 | 1 |
| 9 (shipped) | 3 | 1 | 1 | 1 |

A candidate passes when $`\Delta\chi^2 < 0.2`$ at all 60 points (ten per
likelihood). Its cost is the CosmoLike time per evaluation (Cobaya's
likelihood timer, without CAMB, after the warm-up), summed over the six
likelihoods. The check selects the cheapest passing candidate; a
candidate whose cost is within 5% of the cheapest counts as equally
cheap, and the one listed first wins.

The check fails when no candidate passes, or when
`likelihood/cosmic_shear.yaml`, `likelihood/combo_2x2pt.yaml` or
`likelihood/combo_3x2pt.yaml` ships values other than the selected
ones. The failure message names the values to ship.

#### Measured native integration results <a name="native_integration_results"></a>

Level 3 with unit local factors was the only tested choice below
$\Delta\chi^2=0.2$ at all 60 family–cosmology combinations. Its largest
distance from level 7 was $2.5\times10^{-5}$ in 3x2pt with TATT at
seed 191. With unit local factors the largest distances at levels 0, 1
and 2 were 4.5, 2.5 and 0.86. Raising the lensing and clustering factors
alone did little for cosmic shear. [All nine candidates](figures/native_integration_selection.txt)

![Maximum covariance-weighted distance per probe and measured native cost for nine quadrature settings](figures/native_integration_candidates.png)

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa loaded
(`source start_cocoa.sh`). The check times the candidates with eight
OpenMP threads and one BLAS thread; at any other thread count it is
skipped.

**Step :one:** Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:** Run the native integration check.

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector/test_accuracy.py -k native_integration
```

The check writes one table per likelihood (`native_integration_<likelihood>.txt`),
the selection table `native_integration_selection.txt` and the figure
`native_integration_candidates.png` in `projects/lsst_y1/chains/native_integration`.

**Step :three:** Redraw the figure from a saved selection table.

```bash
python projects/lsst_y1/tests/data_vector/generate_native_integration_figure.py \
  projects/lsst_y1/chains/native_integration
```

Without an argument the script redraws the published figure from
`tests/data_vector/figures`.

### Accuracy checks (`test_accuracy.py`, A1-A6) <a name="accuracy_checks"></a>

At the frozen fiducial, let $`m_0`$ be the ordinary theory vector and
$`m_1`$ the prediction after changing numerical settings. A0 changes
one setting at a time for the 3×2pt NLA likelihood. A1–A6 change all
settings together for cosmic shear, 2×2pt and 3×2pt, each with NLA and
TATT. Each check reports the dimensionless prediction distance
$`(m_1-m_0)^T C^{-1}(m_1-m_0)`$ using the same masked survey precision
and the same nuisance parameters in both evaluations. A0 reuses its
ordinary vector across the scan. The all-settings comparison uses the
following values. [Accuracy settings and their meaning](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)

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

At the frozen fiducial the prediction distances are:

| Probe | NLA Δχ² | TATT Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 7.3×10⁻³ | 7.3×10⁻³ |
| 2×2pt | 3.6×10⁻³ | 3.6×10⁻³ |
| 3×2pt | 6.0×10⁻³ | 6.0×10⁻³ |

For 3×2pt NLA, raising only `accuracyboost` from 1 to 3 gave $\Delta\chi^2=5.1\times10^{-3}$.
Raising only `integration_accuracy` from 3 to 10 gave
$1.1\times10^{-7}$. The all-settings distance includes cross terms
between changes in the predicted vector.

Every likelihood yaml of this project and the notebook wrappers set
`internal_accuracyboost: 1.0`, the exact single-grid path; the C
library's own default, 0.5 (`structs.c`), applies only where no
caller sets it.

- The lsst_y1 scan measured
  $\Delta^T C^{-1} \Delta \le 10^{-9}$ against the single-grid path
  down to 0.27.

**Step :one:** Use the activated environment and OpenMP settings from
[Running the tests](#run_tests).

**Step :two:** Run the seven fiducial checks.

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector/test_accuracy.py \
    -k 'TestAccuracyAdvisory and not nmodels'
```

### The N-random-models check <a name="nmodels_check"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels):
The check uses 50 fixed 3×2pt NLA parameter points. It compares each
ordinary vector with a pushed prediction at the same coordinates using
the masked survey precision. The 50 pushed vectors, precision and resolved
model settings are stored in `tests/frozen/nmodels_example2.npz`.
Both routes read the coordinates from a separate [input table](../nmodels_points_example2.npz).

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

The original 50 points used seeds 137–186. The current table retains
32 eligible rows in their original slots and replaces the other 18
with independent seeds 187–204. It records both seeds, the original
row index and the original archive's Git revision and SHA-256. The
loader checks the table checksum and all current scalar and joint priors,
including $0.89\le n_s\le1.04$ and $\Omega_m<0.475$.

The 25 broad draws vary the cosmological parameters, NLA amplitude and
redshift slope, and five lens biases. Each lens bin satisfies
$(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2\le8$. The 25 held draws fix
$\Omega_m$, $A_s$ and all five biases at the evaluation point and vary
$H_0$, $\Omega_b$, $n_s$ and both NLA parameters. Shear calibration and
photo-z shifts have their fiducial values in all 50 rows. Both groups use
$w_0=-1$ and $w_a=0$. The three additional non-Limber boundary probes
belong to the [cap study](#nonlimber_tolerance).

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

All 50 ordinary predictions were within $\Delta\chi^2=0.2$ of their
pushed predictions. The ordinary model used global integration level 3,
unit local factors, cap 225 and both early exits at 0.0001. CAMB ran with
`AccuracyBoost=1.05`, `k_per_logint=10` and `kmax=10` Mpc⁻¹.
The pushed route used the [combined refinements](#accuracy_checks) at
the same cap. Its accuracy boost of 3 reduced both effective early-exit
tolerances to 0.00002.

| Points | Median Δχ² | Maximum Δχ² | At or above 0.2 |
|---|---:|---:|---:|
| All 50 | 0.0096 | 0.11 | 0 |
| 25 broad draws | 0.019 | 0.11 | 0 |
| 25 with Ωm, Aₛ and lens biases fixed | 0.0073 | 0.021 | 0 |

The largest broad-draw distance was at seed 191, $\Omega_m=0.416$ and
$10^9 A_s=3.43$. The largest held-draw distance was at seed 142,
with NLA redshift slope 4.61. [Full-precision distances](accuracy_nmodels_example2_seed137.txt)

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
convention, and the default again.

- The default reproduces the frozen likelihood score $\chi^2=5.6\times10^{-3}$.
- Changing the interpolation to linear or Steffen gives prediction
  distances of $5.5\times10^{-4}$ and $7.6\times10^{-7}$, respectively.
- Reading the redshift column as the bin midpoint instead of the lower
  edge moves each bin by half its width and gives $\Delta\chi^2=2.6$.

The figures below are regenerated by
`generate_photoz_convention_figure.py`:

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

### The non-Limber checks <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
`adopt_limber_gs` and `adopt_limber_gg` are both `0`. The ordinary model
starts with FKEM below its cap of 225. At the frozen 3×2pt fiducial,
replacing FKEM with Limber at every multipole gives the following
prediction distances, with one probe changed at a time.

- Galaxy-galaxy lensing gives $\Delta\chi^2=1.9$. The largest individual
  lens-source blocks are (0,0), (1,1), (3,3), (3,2) and (2,2), with
  distances 0.67, 0.66, 0.43, 0.39 and 0.38. For overlapping bins,
  intrinsic alignments couple the source shapes to the lens density.
- Galaxy clustering gives $\Delta\chi^2=1.4\times10^2$. Lens bins 0 through 4
  give distances of 4.1, 16, 27, 47 and 54 when varied separately.

Each individual distance uses only that bin or pair's vector difference.
The full-probe distances include the inverse-covariance cross terms.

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

The tolerance regression uses the [3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml)
at ordinary numerical precision. It varies physical $`w_0`$, $`w_a`$ and
the highest lens-bin bias about $`w_0=-0.9`$, $`w_a=0`$. The five-point
fourth difference responds to a switch within the stencil and to smooth
fourth-order curvature. At cap 225 with exits disabled, its whitened
norm divided by $`\sqrt{70}`$ is 0.00038 for $`w_0`$ and 0.0014 for $`w_a`$,
both below the 0.002 regression bound for these coordinates. The separate
rank-five SVD diagnostic exceeds its relative bound for $`w_0`$ at cap 200.
Its fourth-difference norm is 0.00049, compared with 0.00039 for FKEM at the
same cap; the allowed value is 0.00045. Ordinary predictions use FKEM.
The forecast has a [separate derivative-convergence check](#fom_noise_model).

Ordinary predictions use **cap 225 and tolerances 0.0001 for both probes**.
Fisher derivatives use the same cap with both exits disabled. The 50-point
comparison evaluated the two exits separately and together. With level 3
quadrature held fixed, the adopted pair had maximum $\Delta\chi^2=0.097$
against cap 400 with exits off. Keeping both exits off at cap 225 gave
a maximum $\Delta\chi^2=0.053$. With both tolerances at 0.0005, the
maximum $\Delta\chi^2=0.24$ exceeded the 0.2 criterion.
[All measured settings and timings](nonlimber_settings_scan.txt)

An independent calculation then refined the quadrature and cap together.
The shipped level 3, cap 225 and both exits at 0.0001 gave a maximum of
0.097 over the same 50 states and 0.17 over the three boundary probes
against level 7, cap 400 and both exits off. Raising only the quadrature
at the shipped cap and exits gave maxima of $5.4\times10^{-4}$ and
0.0032, respectively. [Per-point joint and separate differences](nonlimber_cap_reference.json)

Three supplementary states near the $\Omega_m=0.475$ boundary test
whether the finite reference changes the conclusion. At the most
sensitive state ($n_s=1.0399$), the adopted prediction gave 0.17
against cap 400, 0.16 against cap 500 and 0.17 against cap 600 with
ordinary radial sampling. Doubling the radial sampling at cap 600
raised the distance to **0.19**. Galaxy–galaxy lensing contributed
0.18, clustering 0.030 and their signed cross term −0.018. The
higher-cap references move nonmonotonically, and this state lies close
to the 0.2 criterion. The two most sensitive sampled states and all
three supplementary states are saved with their exact settings.
[Higher-cap checks](nonlimber_cap_reference.json) · [Scored vectors and precision](nonlimber_cap_reference.npz)

In Bash, start in the main `Cocoa/` directory with Cocoa activated.

**Step :one:** Set five OpenMP threads per MPI process and one BLAS thread.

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

**Step :two:** Reproduce the 50-state cap and tolerance comparison. Its
pass condition uses the shipped setting's $\Delta\chi^2$ against cap 400.
The output also includes timings for all measured settings.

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

**Step :three:** Run the separate setter and derivative checks. The test
compares the native masked quadratic with the live Evaluate likelihood,
changes and restores the tolerances, and varies the physical $`w_0`$, $`w_a`$
and `LSST_B1_5` across five-point stencils. It tests the FKEM hand-off
and the low-rank clustering engine at matched caps.

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance
```

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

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

Both current benchmark YAMLs set CAMB `AccuracyBoost: 1.05`,
`k_per_logint: 10` and `kmax: 10`. Their ordinary predictions use
native integration level 3, a non-Limber cap of 225 and early-exit
tolerances of 0.0001.

All 150 CAMB–EMUL2 prediction pairs were finite. Every focused point
satisfied the emulator support and the CAMB $\sigma_8$ window, so all 25
were retained for each probe. The table reports the distance in the full
survey precision matrix. E5 treats the thresholds as diagnostics.

| Probe | Points | Median Δχ² | Maximum Δχ² | Δχ² < 0.2 | Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Shear, broad | 50 | 0.074 | 1.4 | 39 | 49 |
| Shear, focused | 25 | 0.020 | 0.33 | 24 | 25 |
| 3×2pt, broad | 50 | 0.20 | 2.6 | 25 | 46 |
| 3×2pt, focused | 25 | 0.065 | 0.26 | 23 | 25 |

The broad sample exercises regions far from the fixed nuisance point's
best fit. The focused sample draws the cosmology from the marginalized
bounded Fisher region and keeps the nuisance parameters at the same
values. [All prediction distances, coordinates and source hashes](figures/emulator_precision.json)

**Cosmic shear**

![LSST Y1 cosmic-shear EMUL2 prediction distances](figures/emulator_precision.png)

**Full 3×2pt**

![LSST Y1 3×2pt EMUL2 prediction distances](figures/emulator_precision_3x2pt.png)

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

Both saved calibrations use HMCode2020 and the same effective
cosmological bounds as the installed YAMLs. Each calibration records
the hash of the original source YAML. The installed files state those
bounds explicitly. [Shear provenance](../fisher_reference/calibration_provenance.json)
and [3×2pt provenance](../fisher_reference/3x2pt/calibration_provenance.json).

The shear calibration uses 705 unmasked data rows and 19 differentiated
parameters. The full 3×2pt calibration uses 959 rows and 29 parameters.
Each uses its own precision matrix and nuisance priors. For clustering,
the bounded Fisher samples also enforce the five joint amplitude–bias
cuts of the 3×2pt example. The NLA model has no TATT-only response.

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

Default uses the ordinary native and CAMB integration settings. Every
Fisher stencil uses a non-Limber cap of 225 and disables both galaxy
early exits. Ordinary sampling and E5 use both tolerances at 0.0001.

| Derivative setting | Native boost / level | CAMB boost / k-per-log interval | 3×2pt radial boost |
| --- | ---: | ---: | ---: |
| Default | 1 / 3 | 1.05 / 10 | 1 |
| Radial only | 1 / 3 | 1.05 / 10 | 16, then 32 |
| Higher | 2 / 4 | 2 / 50 | 16 |
| Highest | 3 / 5 | 3 / 75 | 32 |
| Highest+1 | 4 / 6 | 4 / 100 | 64 |

All rows keep the native multipole-table limit fixed at 50,000 for
cosmic shear and 65,000 for 3×2pt. CAMB's effective transfer limit is
10, 10, 15 and 20 in inverse Mpc at Default, Higher, Highest and
Highest+1, respectively.

Cosmic shear uses the same joint settings and keeps its radial boost at
1 because it has no galaxy non-Limber projection. The radial-only rows
in the 3×2pt run isolate that projection at fixed native and CAMB
integration settings. [Non-Limber early-exit checks](#nonlimber_tolerance)

### Measured FoM changes along the ladder <a name="fom_ladder_results"></a>

The entries are estimated percentage changes from Default at the Evaluate
fiducial, $`(w_0,w_a)=(-1,0)`$. Each forecast builds the full Fisher
matrix once. It then recomputes selected five-point stencils at higher
accuracy and estimates how their numerical noise changes the FoM. The two
amplitude–matter columns allow dark energy to vary or fix it to ΛCDM.
Fixing dark energy removes its rows and columns from the Fisher matrix
before inversion.

| Probe and setting | DE pair | Amplitude–matter, DE free | Amplitude–matter, ΛCDM |
| --- | ---: | ---: | ---: |
| Shear Higher | +0.0032% | +0.0088% | +0.0081% |
| Shear Highest | +0.0036% | +0.012% | +0.011% |
| Shear Highest+1 | +0.0034% | +0.011% | +0.011% |
| 3×2pt Radial 16 | −0.02% | −0.021% | −0.0011% |
| 3×2pt Radial 32 | −0.02% | −0.021% | −0.0011% |
| 3×2pt Higher | −0.029% | −0.044% | −0.016% |
| 3×2pt Highest | −0.031% | −0.046% | −0.016% |
| 3×2pt Highest+1 | −0.031% | −0.046% | −0.016% |

The largest final-step change across the three targets was 0.00045%
for shear and 0.00021% for 3×2pt. The criterion compares each change in
magnitude with 1%. The estimate leaves smooth derivative shifts and
unmeasured columns unconstrained. The saved record gives the selected
columns, all intermediate changes and the native tolerance checks on each
MPI rank. [Forecast accuracy record](../fisher_reference/forecast_accuracy.json)

At fixed CAMB settings and native level 3, increasing the radial boost
from 1 to 16 lowers the 3×2pt $`\Omega_m`$ fourth-difference amplitude
from 0.0052 to 0.0019. It remains 0.0019 at radial boost 32. The implied
first-order contribution of that column to the dark-energy FoM drops
from 0.018% to 0.0023%. Smooth fourth-order curvature also contributes
to this diagnostic.

The two primary notebook forecasts use **Higher**. Their CAMB boost is 2
with 50 transfer samples per log interval. Both use native integration
level 4. On the five Ωm stencil points, the largest prediction distance
between the notebook and likelihood displacements from their respective
fiducials was below $`2.5\times10^{-7}`$ for either probe.
[Notebook checks in the forecast record](../fisher_reference/forecast_accuracy.json)

The standard forecast opens CPL at the Evaluate fiducial. It uses
$`(w,w_0+w_a)`$ coordinates; the notebooks use $`(w_0,w_a)`$. Their linear
transformation preserves the area of a dark-energy ellipse. A five-point
stencil follows different parameter directions in the two bases.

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

Without `--ladder`, the check runs Default, Higher, Highest and Highest+1
from the settings table with the radial boost fixed at 1. This supplies the
cosmic-shear result. For 3×2pt, use `--ladder radial_then_joint` to test
radial convergence as well. Standard forecasts vary dark energy at the
Evaluate fiducial. E5 contour calibration uses its own fiducial
$`(w_0,w_a)=(-0.9,0)`$ and reports the two targets with dark energy varied.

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
        --probe shear \
        --output projects/lsst_y1/chains/fom_ladder/shear

- 3×2pt

      mpirun -n 2 --bind-to none python -m mpi4py \
        projects/lsst_y1/tests/check_fom_convergence.py --mpi \
        --probe 3x2pt --ladder radial_then_joint \
        --output projects/lsst_y1/chains/fom_ladder/3x2pt

The standard forecast also reports the conditional ΛCDM target.
`--lcdm` explicitly builds a dark-energy-fixed model when requested.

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
