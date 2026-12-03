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
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Shear refinement for postprocessing](#native_integration_results)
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
    1. [Reading the FoM changes along the ladder](#fom_ladder_results)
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
  At ordinary integration level 0, the rank-5 SVD prediction with cap 200
  differs from FKEM with cap 225 by $\Delta\chi^2=1.9\times10^{-3}$.
  The saved level-3 vectors provide a separate refinement check.
  [Ordinary engine and stencil checks](figures/nonlimber_stencil_level0.json) ·
  [Level-3 settings](figures/nonlimber_engine_fiducial.json) ·
  [Level-3 masked predictions and precision](figures/nonlimber_engine_fiducial.npz)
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

The recorded FFT comparison holds the projection settings fixed and
varies the TATT parameters at 30 common points. Each entry is the largest prediction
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
| **All integrations** | `integration_accuracy` | **0** | **7** |
| Cosmic shear $`\xi_\pm`$ | `integration_accuracy_ss` | 1 | 1 |
| Galaxy–galaxy lensing $`\gamma_t`$ | `integration_accuracy_gs` | 1 | 1 |
| Galaxy clustering $`w(\theta)`$ | `integration_accuracy_gg` | 1 | 1 |

The reference uses level 7, where each of the three rules reaches its
cap of 8192 nodes, so its multipliers of 1 do not mean fewer nodes.

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The standard accuracy comparison uses **25 focused and 25 broad-prior
draws per configuration**, varying cosmology and nuisance parameters
together. Save the seed and reuse the rows across candidates. Compare
known failure points separately. The ordinary settings must give
$`\Delta\chi^2<0.2`$ at every focused point. For each probe, start from the 25 focused
cosmologies in its E5 table and recover the complete rows that supplied them
from the bounded NLA Fisher draws. This preserves correlations with alignment
amplitudes, photo-z shifts, shear calibration and, for 3×2pt, lens biases.
These draws approximate the forecast region. Samples from a posterior can
also supply points for this comparison.
[Shear inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

The largest level-0 distances over the 25 points were 1.2×10⁻³ (NLA) and
1.3×10⁻³ (TATT) for shear, and 2.0×10⁻³ (NLA) and 2.2×10⁻³ (TATT) for 3×2pt.
The four probe and IA combinations give 100 passing evaluations from 50
distinct draws. TATT reuses each probe's NLA draws and fixes its
three additional coefficients at `LSST_A2_1=0.05`, `LSST_BTA_1=0.05` and
`LSST_A2_2=-1.51541`. This checks the TATT response on those draws.
A separately sampled TATT posterior would also probe its additional
nuisance directions. The per-row measurements retain their original
Fisher row indices.
[Shear NLA](figures/focused_shear_nla.txt) ·
[Shear TATT](figures/focused_shear_tatt.txt) ·
[3×2pt NLA](figures/focused_3x2pt_nla.txt) ·
[3×2pt TATT](figures/focused_3x2pt_tatt.txt)

#### Broad-prior stress points <a name="native_integration_selection"></a>

The targeted tail check selects ten of the 50 saved AX99 rows. Its
selection deliberately emphasizes stress cases and complements the
standard 25 broad joint draws per configuration. Five maximize
$`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$ across the five lens bins.
Five hold $`\Omega_m`$, $`A_s`$ and the biases fixed and maximize the
alignment redshift slope `LSST_A1_2`. Each row is evaluated for shear,
2×2pt and 3×2pt with NLA and TATT. A warm-up at the fiducial fills the
caches before the ten measurements.
[Source coordinates and seeds](../nmodels_points_example2.npz)

Two of the high-amplitude rows illustrate why retaining the nuisances
matters. Seeds 191 and 192 have `LSST_A1_1` near −4.0 and −4.9. Both lie
outside the marginal 95% Fisher ellipses for alignment amplitude and
redshift slope in both probes.
[Alignment coordinates and marginal ellipses](figures/native_ia_fisher_ellipses.json)

At ordinary resolution, seed 191 gives
3×2pt distances of 3.4 (NLA) and 4.5 (TATT). Seed 192 gives 0.37 and
0.39 respectively.
[3×2pt NLA broad scan](figures/native_integration_3x2pt_nla.txt) ·
[3×2pt TATT broad scan](figures/native_integration_3x2pt_tatt.txt)

#### Shear refinement for postprocessing <a name="native_integration_results"></a>

To reevaluate a point in the alignment tails, keep global level 0 and
set `integration_accuracy_ss: 4` with `integration_accuracy_gs: 1` and
`integration_accuracy_gg: 1`. This raises the shear quadrature from 96 to 384 nodes while preserving
the two galaxy integration rules.
The largest distance to level 7 was below 0.0048 over the 40 shear and
3×2pt stress evaluations. The two 2×2pt families already gave distances
below 0.0032 with all three multipliers at 1. These results cover the
ten selected rows.
[Per-seed unit and shear-only refinement](figures/native_shear_refinement.json)

A direct 3×2pt comparison shows why doubling the
shear multiplier is insufficient: four rows failed in both IA models,
with maxima 0.91 (NLA) and 0.92 (TATT). The measured mean native
runtimes for multipliers 1, 2 and 4 were close on the same host.
Recheck a different tail when its contribution matters for inference.
[Per-seed distances and measured native cost](figures/native_postprocessing_ss_cost.txt)

Try the relevant local multiplier before raising the global level. To
choose among accuracy-qualified settings, warm each candidate once and
measure its mean over ten changing points in the same order with actual
OpenMP counts and BLAS fixed to one thread. Compare timings on the same
host. A test reports its recommendation for a reviewed settings change.

The nine-setting scan measures native cost with CAMB held fixed. It orders settings that cover the stress
sample by summed native cost across the six likelihoods, treating timings
within 5% of the minimum as tied. These are advisory measurements for
postprocessing. [Nine-setting scan](figures/native_integration_selection.txt)

![Maximum broad-prior prediction distance and native cost for nine quadrature settings](figures/native_integration_candidates.png)

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa loaded
(`source start_cocoa.sh`). The broad-prior timing comparison requires
eight OpenMP threads and one BLAS thread.

**Step :one:** Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step :two:** Check the ordinary settings on the four focused probe and IA combinations.

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step :three:** Compare the cost and accuracy of ordinary and postprocessing controls on the two joint samples.

```bash
COCOA_NATIVE_COST_SEARCH=1 python -m pytest -s \
  projects/lsst_y1/tests/data_vector/test_accuracy.py -k test_native_cost_search
```

Each probe times the first ten changing focused points after a warm-up.
Its `cost_shear.txt` or `cost_3x2pt.txt` report records the native
likelihood costs for NLA and TATT. The outputs go to
`projects/lsst_y1/chains/native_integration/`.

**Step :four:** Measure the targeted tail errors and native costs.

```bash
python -m pytest -s projects/lsst_y1/tests/data_vector/test_accuracy.py -k native_integration
```

The check writes one table per likelihood (`native_integration_<likelihood>.txt`),
the selection table `native_integration_selection.txt` and the figure
`native_integration_candidates.png` in `projects/lsst_y1/chains/native_integration`.

**Step :five:** Redraw the broad-prior figure from a saved selection table.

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

At the frozen fiducial, the combined distances for NLA and TATT were
0.0082 and 0.0083 for shear, 0.0035 for both 2×2pt models, and 0.0071
and 0.0072 for 3×2pt. A0 isolates individual controls for 3×2pt NLA. The
combined distance includes cross terms between changes in the vector.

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

At ordinary level 0, seven of the 25 broad draws exceeded 0.2, with median
0.044 and maximum 5.8. Two of the 25 draws that hold $`\Omega_m`$, $`A_s`$
and lens biases fixed exceeded 0.2, with median 0.022 and maximum 0.42.
The largest broad and held errors occur at seeds 175 and 174, with
alignment amplitudes `LSST_A1_1` of −4.3 and +4.2 respectively. This
comparison includes CAMB, table and quadrature refinements together. The
[focused native test](#native_integration_points) isolates quadrature by
holding CAMB fixed.
[Per-point distances](accuracy_nmodels_example2_seed137.txt) ·
[Coordinates and seeds](../nmodels_points_example2.npz)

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
fourth-order curvature. At ordinary level 0, with both exits disabled and cap 225, the FKEM
fourth-difference norm divided by $`\sqrt{70}`$ was
$`5.9\times10^{-4}`$ for $`w_0`$ and $`1.5\times10^{-3}`$ for $`w_a`$.
Both passed the absolute bound of 0.002.

At cap 200, rank-five SVD gave $`6.9\times10^{-4}`$ for $`w_0`$, about
8% above FKEM's $`6.4\times10^{-4}`$. The check allows 15% plus
$`10^{-6}`$ above FKEM at the same cap. At cap 150, the two $`w_0`$ norms
both round to $`6.4\times10^{-4}`$. All three tested coordinates passed
at both caps. Restoring ordinary FKEM reproduced the original vector bit
for bit. [Per-coordinate measurements, controls, command and hashes](figures/nonlimber_stencil_level0.json)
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
Level 3, cap 225 and both exits at 0.0001 gave a maximum of
0.097 over the same 50 states and 0.17 over the three boundary probes
against level 7, cap 400 and both exits off. Raising only the quadrature
at cap 225 and the same exits gave maxima of $5.4\times10^{-4}$ and
0.0032, respectively. [Per-point joint and separate differences](nonlimber_cap_reference.json)

Three supplementary states near the $\Omega_m=0.475$ boundary test
whether the finite reference changes the conclusion. At the most
sensitive state ($n_s=1.0399$), the level-3 prediction gave 0.17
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
[benchmark](../fisher_reference/) and the saved joint cosmology and
nuisance coordinates for 25 broad and 25 focused draws per probe.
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
as unscored. A supplied row keeps its coordinates and status. New draws
for a calibration can be screened before the sample is frozen.

### Saved comparison figures <a name="emulator_figures"></a>

The saved tables intersect this range with the benchmark priors. CAMB uses
one massive species with $\sum m_\nu=0.06$ eV. Both model routes evaluate
the same coordinates. Open symbols show broad draws and filled symbols
show focused draws.
The solid and dashed curves show the saved 68% and 95%
nuisance-marginalized Fisher regions.

Both current benchmark YAMLs set CAMB `AccuracyBoost: 1.05`,
`k_per_logint: 10` and `kmax: 10`. Their ordinary predictions use
native integration level 0, unit local factors, a non-Limber cap of 225
and early-exit tolerances of 0.0001. E5 reports the score distribution,
counts above the thresholds, and any rows outside emulator support. The
reported thresholds diagnose differences between the two theory routes.

All 100 paired predictions were finite, in emulator support and inside the
CAMB $`\sigma_8`$ window. Every sampled coordinate, including each nuisance
parameter, agrees with its saved input on both routes. The distances below
use the full survey precision. Each row contains 25 draws.

| Probe and draws | Median Δχ² | Maximum Δχ² | Δχ² < 0.2 | Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.19 | 7.5 | 13 | 21 |
| Shear, focused | 0.020 | 0.32 | 24 | 25 |
| 3×2pt, broad | 0.55 | 3.8 | 2 | 15 |
| 3×2pt, focused | 0.067 | 0.24 | 23 | 25 |

The broader draws exercise a wider range of cosmology and nuisances. The
largest focused discrepancies also exceed 0.2 for both probes. These are
EMUL2–CAMB differences at matched ordinary controls. The dedicated native
check instead changes only integration settings.
[Prediction distances, table hashes and figure inputs](figures/emulator_precision.json)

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

The ordinary comparison reads `prior_25_joint.txt` and `focused_25_joint.txt`
from each benchmark directory. The full rows differ between shear and 3×2pt,
which sample 19 and 29 varying coordinates respectively in the focused
tables. The NLA calibration fixes its three TATT-only coefficients. The seed and
original bounded-sample row for each draw are recorded for [shear](../fisher_reference/joint_points.json) and [3×2pt](../fisher_reference/3x2pt/joint_points.json). The
comparison stores the two survey vectors, prediction distance and point
status. Missing CAMB predictions or a run without any valid pairs is an
error. The advisory mode reports finite discrepancies at their measured
sizes.
[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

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

`check_fom_convergence.py --save-fisher-contours` prepares a contour
calibration for one benchmark. It runs the [quick FoM screen](#fom-convergence)
and draws bounded samples. At the standard count it writes new
`prior_25_joint.txt` and `focused_25_joint.txt` tables with full named
coordinates in the output directory. The supplied E5 tables retain the
point selection recorded in each probe's `joint_points.json`. Running
E5 on those rows requires no derivative or contour calculation.

`reference.json` records the physics of the run and how both tables were
drawn. The run refuses `--ladder` and does not use a `--points` or
`--local-points` table. E5 reads the saved rows without redrawing them.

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

**Step :two:** Review the candidate calibration against the probe's physics,
selection and priors before installing its contour files. Preserve the saved
joint comparison points and their provenance separately.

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

The full Fisher baseline uses the ordinary native and CAMB settings.
Every derivative disables both early exits and keeps the ordinary
non-Limber cap of 225. All local multipliers stay at 1. The native
multipole tables extend to 50,000 for shear and 65,000 for 3×2pt.
CAMB requests a maximum transfer wavenumber of 10 Mpc⁻¹ at every stage.
Its effective limits are 10, 10, 15 and 20 Mpc⁻¹ in table order.
[FoM driver](../check_fom_convergence.py) ·
[Non-Limber checks](#nonlimber_tolerance)

### Reading the FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks three parameter pairs individually at a 1% tolerance.
The pairs are $`(w_0,w_a)`$ and $`(A_s,\Omega_{\rm m})`$ with dark energy free, and
$`(A_s,\Omega_{\rm m})`$ with dark energy fixed to ΛCDM. The fixed case
removes the dark-energy rows and columns before Fisher inversion.

The CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change from the
preceding row across the three parameter pairs.

| Native global boost | Integration level | CAMB | Shear | 3×2pt |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | — | — |
| **2** | **4** | **2/50** | **8.7×10⁻³%** | **0.045%** |
| 3 | 5 | 3/75 | 3.1×10⁻³% | 3.5×10⁻³% |
| 4 | 6 | 4/100 | 4.5×10⁻⁴% | 2.0×10⁻⁴% |

Both probes select **native boost 2, integration level 4** for forecasts.
The next two refinements change every estimated FoM by less than 1%.
Shear refines seven of 14 numerical columns and handles five additional
calibration columns analytically. The 3×2pt check refines five of its
29 numerical columns. Smooth derivative shifts and noise in the omitted
columns remain unconstrained.

At the selected settings, the notebook and likelihood predictions
were checked at five $\Omega_{\rm m}$ values spaced by 0.0075. After
subtracting each implementation's central prediction, their largest
full-covariance distances were 2.3×10⁻⁷ for shear and 2.4×10⁻⁷ for 3×2pt.
Both notebook wrappers restored the ordinary level-0 predictions bit for
bit. The E5 bounded contours use a separate calibration.
[Forecast settings and per-target results](../fisher_reference/forecast_accuracy.json)

The standard forecast opens CPL at the Evaluate fiducial. It uses
$`(w,w_0+w_a)`$ coordinates; the notebooks use $`(w_0,w_a)`$. Their linear
transformation preserves the area of a dark-energy ellipse. A five-point
stencil follows different parameter directions in the two bases.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
$`w_0`$ and $`w_a`$ after the nuisance parameters are allowed to vary.
This CAMB test uses the physical prescription of each benchmark and the
ordinary level-0 derivative baseline to build one full local Fisher matrix. The figure of merit is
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

Run the default short global ladder for both probes. The radial boost
stays fixed and all three targets use the same full baseline Fisher
matrix. Standard forecasts vary dark energy at the Evaluate fiducial.
E5 contour calibration uses its own fiducial $`(w_0,w_a)=(-0.9,0)`$ and
reports the two targets with dark energy varied.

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

**Step :two:** Reproduce the shear forecast at the Evaluate fiducial.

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

**Step :three:** Reproduce the 3×2pt forecast with the same short global ladder.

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

Both commands open dark energy at the Evaluate fiducial
$`(w_0,w_a)=(-1,0)`$. Each run records its effective derivative controls,
selected columns and FoM estimates in `fisher/fom_accuracy.tsv` and the
accompanying settings files. The same baseline supplies the conditional
ΛCDM target. The separate `--save-fisher-contours` calibration uses the
benchmark center $`(-0.9,0)`$ to prepare the E5 comparison points.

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
regenerate those with `--nmodels` when the saved high-accuracy settings
or point coordinates change. E5 reads its benchmark and joint point tables
from the separate `tests/fisher_reference/` directories.

**Step :three:**: write the baryonic-feedback vectors

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --baryons

It evaluates each feedback method once, writes its vector and dataset
file under `frozen/data/`, and re-pins the manifest. Review the
printed $\chi^2$ values of both steps before committing: they become
the new references the tests compare against.
