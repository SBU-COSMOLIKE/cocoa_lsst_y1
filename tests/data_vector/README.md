# Data-vector and likelihood tests

[View all saved plots](FIGURES.md).

The tests compare against a saved snapshot of the project, the folder
`frozen/`. In this guide, "frozen" means "stored in that snapshot". The
snapshot and its checksum list `manifest_sha256.json` are in the parent
`tests/` directory. "Native" means the CosmoLike C library, as opposed
to CAMB and the Python wrappers.

The tests check three things:

- the LSST Y1 likelihood reads its inputs correctly;
- a change of a parameter or a setting updates the prediction;
- the numerical settings are accurate enough for the data vector.

Separate comparisons test the hybrid emulator pipeline against CAMB.
In this pipeline, called EMUL2, neural-network emulators replace CAMB
and CosmoLike still computes the projections.

The tests measure numerical accuracy with the prediction distance:

```math
\Delta\chi^2 = \delta d^{\mathsf T} C^{-1} \delta d .
```

Here $`\delta d`$ is the tested prediction minus the reference
prediction, on the data rows that the scale-cut mask keeps. $`C`$ is
the measurement covariance. A numerical setting passes when
$`\Delta\chi^2 < 0.2`$ at every tested point.

The frozen-reference checks also catch race conditions. A race
condition is a bug in which several evaluations in a row corrupt a
later result. The cause is leftover internal state or OpenMP threads
that write to the same memory.

Some checks are advisory: they report their distances and have no pass
limit. The advisory checks are the accuracy checks of
`test_accuracy.py`, the E1–E4 emulator checks and the E5
hybrid-emulator comparison. Every other check asserts its stated
condition.

The CosmoLike core describes how each shared check works, in
[the shared data-vector checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_checks).
This guide records what LSST Y1 runs and what it measured.

# Table of contents

1. [Running the tests](#run_tests)
    1. [Running the tests on a cluster](#hpc_mpi_accuracy)
2. [The tests](#the_tests)
    1. [CAMB settings of the checks](#camb_baseline)
    2. [The CFASTPT vs FASTPT comparison](#cfastpt_fastpt)
        1. [Accuracy of the FAST-PT grids](#fastpt_minimum)
    3. [HMCode2020 and EuclidEmulator2](#halofit_ee2)
    4. [The EE2 modification tests](#ee2_tests)
    5. [Frozen emulator checks](#advisory_checks)
    6. [Scale-cut diagnostics](#scale_cut_diagnostics)
    7. [Native integration accuracy](#native_integration_accuracy)
        1. [Cosmologies and nuisance parameters](#native_integration_points)
        2. [Broad-prior stress points](#native_integration_selection)
        3. [Shear refinement for postprocessing](#native_integration_results)
        4. [Running the native integration check](#native_integration_running)
    8. [Accuracy checks](#accuracy_checks)
        1. [Complete-model cost diagnostic](#accuracy_cost)
    9. [The N-random-models check](#nmodels_check)
        1. [Running the N-random-models check](#nmodels_running)
        2. [How the points are drawn](#nmodels_draw)
        3. [The N-random-models figure](#nmodels_figure)
        4. [Measured N-random-models results](#nmodels_results)
    10. [Accuracy requirement: ΛCDM vs w0wa](#lcdm_w0wa_accuracy)
    11. [Baryonic feedback checks](#baryon_checks)
    12. [The photo-z convention checks](#photoz_conventions)
        1. [Redshift-table state](#nz_cache_roundtrip)
    13. [The non-Limber checks](#nonlimber_checks)
    14. [The sector-ladder cache check](#cache_ladder)
    15. [Setting sequences](#setting_sequences)
    16. [The non-Limber early-exit tolerance checks](#nonlimber_tolerance)
3. [Hybrid-emulator accuracy test](#hybrid-emulator-accuracy-test)
    1. [Analysis and emulator bounds](#emulator_training_range)
    2. [Saved comparison figures](#emulator_figures)
    3. [Benchmarks and the physics guard](#emulator_benchmarks)
    4. [Running the comparison](#emulator_running)
    5. [Plot a saved comparison](#emulator_plot)
    6. [Regenerating the saved reference](#fisher_reference_regeneration)
4. [FoM convergence](#fom-convergence)
    1. [FoM changes along the ladder](#fom_ladder_results)
    2. [What the FoM measures](#fom_definition)
    3. [Why one full Fisher calculation is enough](#fom_noise_model)
    4. [Quick screen](#fom_quick_screen)
    5. [Running the FoM checks](#fom_running)
5. [Appendix](#appendix)
    1. [FAQ: What does this project's snapshot hold?](#frozen_copy)
    2. [FAQ: How can maintainers refresh the snapshot?](#refreeze)

## Running the tests <a name="run_tests"></a>

Use Bash in the main `cocoa/Cocoa/` directory with the Cocoa Conda
environment activated.

**Step 1:** Load Cocoa.

```bash
source start_cocoa.sh
```

**Step 2:** Set four OpenMP threads and one BLAS thread.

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

**Step 3:** Run the data-vector tests.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector
```

The standalone commands below use the same setup. The pytest options
do the following:

- `-s`: show the diagnostics that a check prints;
- `-v`: print the name and status of each test.

Some checks run in a child process. The parent test checks the exit
status and the assertions. An error message from the C library alone
proves nothing.

The command below runs only the unittest classes. The pytest command
above also runs the standalone and parameterized tests.

```bash
python -m unittest discover -s projects/lsst_y1/tests/data_vector -v
```


### Running the tests on a cluster <a name="hpc_mpi_accuracy"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). Submit one job:

```bash
sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch
```

The [SLURM script](run_uofa.sbatch) is an example for the UofA cluster.
It requests one exclusive 96-core node and runs these stages:

- the ordinary data-vector tests with four OpenMP threads, without the
  duplicate native integration class;
- the native integration scan with 12 MPI ranks × 8 threads;
- the timed cost grid with 12 ranks × 4 threads;
- the refinement with 2 ranks × 4 threads.

Every rank uses one BLAS thread. The 12-rank cost grid uses 48 of the
allocated cores. This placement is conservative until the core binding
on UofA is checked. The refinement uses the native selection saved by
the same job.

Results go to new folders under
`projects/lsst_y1/chains/mpi_accuracy/$SLURM_JOB_ID/`. The files
`core_suite.rc`, `cost_base/complete.rc` and `cost_refined/complete.rc`
mark completed stages. The SLURM log name contains the job ID.

> [!NOTE]
> A project lock file (an advisory lock) stops a second submission of
> this script while one runs. Ordinary pytest can write to the default
> project files, so do not run pytest by hand while this job runs.

The script redraws the native integration figure from
`$run_dir/native` and passes
`$run_dir/native/native_integration_selection.txt` to the refinement
stage. To redraw the figures after the job, replace `JOB_ID` in the
commands below with the ID that `sbatch` prints.

**Step 1:** Redraw the native integration figure.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py --redraw-native projects/lsst_y1/chains/mpi_accuracy/JOB_ID/native
```

**Step 2:** Redraw the refined cost figure.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose --replot projects/lsst_y1/chains/mpi_accuracy/JOB_ID/cost_refined
```

The script names no account or partition. If your cluster requires
them, pass them as `sbatch` options. The job requests four hours of
scheduler time. The goal is under one hour on a 96-core node. No run
has measured this runtime.

The job also runs the standard FoM screens and the bounded Fisher
contour calibrations for cosmic shear and 3×2pt. The FoM (figure of
merit) measures how tightly a forecast constrains a pair of parameters.
A bounded Fisher sample is a set of Gaussian draws from the Fisher
forecast, kept inside the prior bounds.

The FoM screens and the contour calibrations write to separate new
folders, because the standard FoM and the contour benchmark can use
different fiducials. Cosmic shear uses seven MPI ranks and 3×2pt uses
five, with four OpenMP threads per rank. These placements are examples
for UofA, not measured scaling results. At the end, the job redraws the
refined cost figure from its saved record.

> [!NOTE]
> The script does not run every standalone diagnostic in this guide.
> Run the E5 emulator comparison and the N-random-models regeneration
> separately, with the commands under [E5](#emulator_running) and
> [N-random-models plots](#nmodels_figure).

## The tests <a name="the_tests"></a>

Each standard configuration has four tests: the frozen-reference drift
check and the race check, each with NLA and with TATT
([mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).
NLA (nonlinear alignment) and TATT (tidal alignment and tidal torquing)
are the two intrinsic-alignment models. The TATT variants set these
parameters:

    IA_model: 1
    LSST_A2_1: 0.05
    LSST_BTA_1: 0.05
    LSST_A2_2: -1.51541

The frozen data and reference values are the inputs of the regression and numerical checks:

```mermaid
flowchart TD
  A["generate_frozen_reference.py"] --> B["frozen/: configurations, data, reference fit chi-squared"]
  B --> C["Regression: frozen fit and repeatability"]
  B --> D["Numerical: accuracy, power-model and emulator comparisons"]
```

Each test file groups related calculations. The configurations and test numbers are:

| file | data | configuration | tests |
|---|---|---|---|
| `test_examples.py` | LSST Y1 | cosmic shear | 1-4 |
| `test_examples.py` | LSST Y1 | 3×2pt | 5-8 |
| `test_examples.py` | LSST Y1 | 2×2pt | 11-14 |
| `test_matter_power.py` | LSST Y1 | frozen FAST-PT reference | 9-10 |
| `test_matter_power.py` | LSST Y1 | CFASTPT versus FASTPT sweep | 15-17 |
| `test_matter_power.py` | LSST Y1 | EE2 comparison and race condition | 18-19 |

The table below says what each file does.

| File | What it does |
| --- | --- |
| [test_examples.py](test_examples.py) | Evaluate the frozen cosmic-shear, 3×2pt and 2×2pt configurations and compare $`\chi^2`$ with the frozen references; repeat the fiducial after other points (race check). |
| [test_native_likelihood.py](test_native_likelihood.py) | Rebuild the masked data and covariance from the data files with numpy and compare the $`\chi^2`$ of a known residual with the compiled likelihood; score the returned data vector again and compare with the Cobaya log-likelihood. |
| [test_projection_quadrature.py](test_projection_quadrature.py) | Raise one probe's radial integration multiplier at a time; check that only that probe's prediction changes and that resetting the multiplier restores the vector. |
| [test_accuracy.py](test_accuracy.py) | Compare the default numerical settings with refined settings at focused and broad points, including the borrowed 2×2pt ΛCDM bank; score each difference with $`\Delta\chi^2`$ and check the accepted range of `integration_accuracy`. |
| [test_w0wa_accuracy.py](test_w0wa_accuracy.py) | Score the full MCMC settings against a stable refined calculation at 25 posterior-region and 50 wider-prior w0wa draws for shear and 3×2pt. |
| [score_w0wa_broad_baseline.py](score_w0wa_broad_baseline.py) | Score the ΛCDM MCMC settings on the same 50 wider-prior w0wa draws and compare them with the selected w0wa settings. |
| [test_matter_power.py](test_matter_power.py) | Compare the C and Python perturbation (FAST-PT) calculations. |
| [test_matter_power.py](test_matter_power.py) | Compare HMCode2020 with EuclidEmulator2 and the Cocoa EE2 build with the original. |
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
| [test_emul2.py](test_emul2.py) | Check that no EMUL2 yaml can call CAMB and that the E5 point tables hold 25 broad and 25 focused points inside the emulator box; run the E1–E5 emulator comparisons. |
| [test_fisher_noise.py](test_fisher_noise.py) | Check the shared Fisher-noise functions on a toy Fisher matrix. |

The checks fall into three groups:

- input and state-update checks catch implementation errors;
- numerical convergence checks test whether a calculation meets the
  $`\Delta\chi^2 < 0.2`$ target;
- comparisons between different physical models, such as HMCode2020
  against EuclidEmulator2, report the differences and do not require
  agreement within the numerical tolerance.


Run the twelve frozen regression tests for cosmic shear, 2×2pt and 3×2pt:

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_examples.py
```

The output shows two comparisons for each test:

- the frozen fit χ² and the fit χ² of this run at the same parameters,
  with an allowed drift $`\lvert\Delta\chi^2\rvert < 0.2`$;
- the fit χ² of the fiducial evaluated on its own and after nine other
  points, with an allowed drift $`\lvert\Delta\chi^2\rvert < 10^{-4}`$.

A failure of the second comparison means that the result depends on the
order of the evaluations. The next command checks the mask and the
likelihood calculation independently:

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_native_likelihood.py
```

The test reads the mask, the data vector and the covariance named in
the frozen 3×2pt `.dataset` file. It keeps the rows that pass the mask
and solves $`C\,x = r`$ with numpy for a known residual $`r`$. The
compiled likelihood must give the same
$`\chi^2 = r^{\mathsf T} C^{-1} r`$. A reader that inverts the full
covariance, instead of the block of kept rows, fails this test.

The covariance file has ten columns. The covariance value is the sum of
the last two columns (the Gaussian and non-Gaussian parts), as in the C
reader. A second check scores the theory vector returned by the
likelihood again and requires the same Cobaya log-likelihood at that
point.

### CAMB settings of the checks <a name="camb_baseline"></a>

These checks use the CAMB settings of the examples
(`EXAMPLE_EVALUATE1.yaml` for cosmic shear, `EXAMPLE_EVALUATE2.yaml`
for 3×2pt), listed in the table as the MCMC settings:

- the frozen configurations;
- the fiducial accuracy checks;
- the N-random-models check, which repeats the accuracy comparison at
  many saved random points of cosmology and nuisance parameters;
- the hybrid-emulator benchmark;
- the default row of the FoM convergence check.

The refined side of the accuracy and N-random-models checks raises
them to `AccuracyBoost: 2`, `k_per_logint: 50` and `kmax: 50` (Mpc⁻¹).
The refined likelihood requests matter power up to
`accuracyboost × kmax_boltzmann` = 3 × 40 = 120 Mpc⁻¹. This product
sets the effective CAMB transfer cutoff.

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

### The CFASTPT vs FASTPT comparison <a name="cfastpt_fastpt"></a>

CFASTPT is the C implementation of FAST-PT. FAST-PT is the code that
computes the one-loop perturbation-theory tables of TATT and of
nonlinear galaxy bias. FASTPT is the Python implementation.
[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_fastpt)
describe the sweep, the zero-baseline construction and the `--high`
and `--mask` options.

Test 15 runs the sweep on cosmic shear, test 16 on the 3×2pt likelihood
and test 17 on the 2×2pt likelihood. In test 16, the frozen
configuration fixes the one-loop bias amplitudes (`LSST_B2_*`) at zero.
The sweep therefore scores only the intrinsic-alignment tables, on the larger
data vector. In test 17, the sweep scores the TATT tables through
galaxy–galaxy lensing alone.

The frozen FAST-PT checks also compare the fit χ² with its own frozen
reference (allowed drift 0.2) and print the difference FAST-PT minus
CFASTPT.

`--mask` accepts these LSST Y1 scale-cut masks:

- `frozen` (default): the M1 mask of the frozen snapshot, which keeps
  959 of the 1,560 data points;
- `M2` to `M5`: masks that cut more points, keeping 854, 749, 659 and
  569 points in that order;
- `M6`: a mask that cuts fewer points, keeping 1,378;
- `ones`: keeps every point.

#### Accuracy of the FAST-PT grids <a name="fastpt_minimum"></a>

The saved comparison keeps the projection settings fixed and varies
the TATT parameters over 30 points shared by both implementations. Each
table entry is the largest prediction distance from CFASTPT over those
points, with the frozen mask. The refined calculation doubles both
FAST-PT grid boosts, the factors that multiply the sizes of the FAST-PT
FFT grids.

| Probe | Default FAST-PT grids, max Δχ² | Refined FAST-PT grids, max Δχ² |
| --- | ---: | ---: |
| Cosmic shear | 1.9×10⁻⁴ | 1.5×10⁻⁴ |
| 3×2pt | 2.1×10⁻⁴ | 1.9×10⁻⁴ |
| 2×2pt | 4.7×10⁻⁵ | 4.7×10⁻⁵ |

[Saved 30-point distances at both CAMB and CosmoLike settings](figures/fastpt_grid_comparison.json)

![CFASTPT versus the default and refined FAST-PT grids at 30 TATT points, under the MCMC and raised numerical settings](figures/fastpt_grid_comparison.png)

At both CAMB and CosmoLike settings, every recorded distance is below
the 0.2 accuracy threshold. Raising those settings and refining the
FAST-PT grid both reduce the largest cosmic-shear and 3×2pt distances.
Values printed as zero are shown at $`5\times10^{-7}`$ in the figure.

**Step 1:** Compare the two implementations at the default CAMB and CosmoLike settings.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep or TestFastptTatt"
```

**Step 2:** Repeat the comparison with the higher accuracy settings.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k "TestCfastptVsFastptSweep or TestFastptTatt" --high=1
```

**Step 3:** Redraw the saved comparison.

```bash
python external_modules/code/cosmolike_core/shared_test_units/plot_fastpt_sweep.py \
  projects/lsst_y1/tests/data_vector/figures/fastpt_grid_comparison.json \
  projects/lsst_y1/tests/data_vector/figures/fastpt_grid_comparison.png
```

### HMCode2020 and EuclidEmulator2 <a name="halofit_ee2"></a>

**Mechanism.** Test NL1 predicts cosmic shear and test NL2 predicts the
full 3×2pt data vector, at the same ten cosmologies. At each point,
three calculations of the nonlinear matter power use the same linear
CAMB power, intrinsic alignments, redshift distributions and scale
cuts.

| Nonlinear prescription | Matter power used in the prediction |
| --- | --- |
| EuclidEmulator2 (EE2) | Linear CAMB power times EE2's gravity-only boost at $`z<10`$. At $`z\geq10`$ the reference uses gravity-only HMCode2020. |
| HMCode2020 | CAMB with `halofit_version: mead2020` at every redshift. |
| HMCode2020 with feedback | CAMB with `halofit_version: mead2020_feedback` and $`\log_{10}(T_{\rm AGN}/{\rm K})=7.7`$. |

For either HMCode prediction, define $`\delta m=m_{\rm HMCode}-m_{\rm EE2}`$.
The distance $`\Delta\chi^2=\delta m^T C^{-1}\delta m`$ uses the survey
precision (the inverse covariance) for the selected mask. The feedback
comparison includes two effects: the change of gravity-only
prescription and the response to feedback.

These are differences between physical models. The checks require
finite, nonnegative distances. They also check that turning feedback on
changes the predicted data vector. The median and range in the table
run over the ten cosmologies, with the frozen survey mask.

| Probe | Gravity-only HMCode2020 Δχ², median (range) | HMCode2020 with feedback Δχ², median (range) |
| --- | ---: | ---: |
| Cosmic shear | 44 (1.0–76) | 1.6×10² (28–230) |
| 3×2pt | 46 (1.5–83) | 1.7×10² (29–240) |

![Distances from the EuclidEmulator2 prediction across ten cosmologies](figures/hmcode2020_vs_ee2.png)

[Cosmic shear values](figures/nonlinear_example1.txt) ·
[3×2pt values](figures/nonlinear_example2.txt) ·
[PDF figure](figures/hmcode2020_vs_ee2.pdf)

**Step 1:** From the activated `Cocoa/` directory, run both probes with
the frozen survey mask.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k TestHalofitVsEE2
```

The two files in `projects/lsst_y1/chains/nonlinear_comparison/frozen/`
store $`\Omega_m`$, $`n_s`$, $`10^9 A_s`$ and both distances for each
cosmology. The option `--mask=ones` repeats the check with every
data-vector element and writes a separate pair of tables under `ones/`.

**Step 2:** Redraw the prediction distances from the two saved tables.

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py \
  --redraw projects/lsst_y1/chains/nonlinear_comparison/frozen
```

### The EE2 modification tests <a name="ee2_tests"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_ee2).
EE2 multiplies the linear matter power by a nonlinear boost. Cocoa
loads the emulator and its trained coefficients once and reuses them
for every cosmology. The Cocoa C++ implementation interpolates the
redshift, wavenumber and principal-component entries in parallel, and
the threads share no interpolation state that they modify. Cocoa uses
bilinear interpolation where the original code uses bicubic
interpolation, so the test measures the agreement in the final shear
prediction.
[C++ implementation](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/emulator.cxx) ·
[Python interface](https://github.com/vivianmiranda/EuclidEmulator2/blob/77084311ef6ce94b44f731281b157be75260c8ad/src/euclidemu2.pyx)

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py::TestEE2Modifications
```

The first check prints the ten shear prediction distances to the
original EE2 build and their maximum (measured
$`\Delta\chi^2 = 1.1\times10^{-5}`$, limit 0.2). Pytest skips the check
if the local checkout lacks the original commit `ff59f66`. The second
check evaluates the fiducial on its own and again after nine other
evaluations. The two fit χ² values agree to eight printed decimals.

The timing covers only the boost that the likelihood receives, on the
same grid of 111 redshifts by 1,500 wavenumbers. CAMB and the survey
projection are outside the timer. Each implementation runs one warm-up
evaluation and then ten different cosmologies, with one BLAS thread.
The table gives the change in mean boost time relative to the original
serial implementation; negative values mean faster execution.

| EE2 implementation | OpenMP threads | Change in mean boost time |
| --- | ---: | ---: |
| Original | Serial | 0% |
| Cocoa | 1 | −86% |
| Cocoa | 4 | −93% |
| Cocoa | 8 | −94% |

Cocoa returned identical boost arrays at all these thread counts. On
this grid, the largest difference from the original boost was 0.64%. In
the figure, the color gives the shear prediction distance Δχ², computed
after the projection with the survey covariance.

![Ten shear comparisons against the original EE2 across matter density and primordial amplitude](figures/ee2_modifications/ee2_modifications.png)

**Repeat the matched comparison and timing** in a new directory:

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py \
  --ee2-benchmark /tmp/lsst_ee2
```

**Redraw without evaluating cosmologies** from that run's saved vectors
and timing record:

```bash
python projects/lsst_y1/tests/data_vector/test_matter_power.py --redraw-ee2 /tmp/lsst_ee2
```

[Matched timing table](figures/ee2_modifications/ee2_speed.tsv) ·
[Measured grids and revisions](figures/ee2_modifications/ee2_timing.json) ·
[Shear vectors and precision](figures/ee2_modifications/ee2_predictions.npz)

### Frozen emulator checks (`test_emul2.py`, E1–E4) <a name="advisory_checks"></a>

At the frozen NLA fiducials, E1 (cosmic shear) and E3 (3×2pt) compare
the EMUL2 likelihood score, the fit χ², with its frozen value. E2 and E4
evaluate the same point on its own and again after nine other
evaluations, with the configured OpenMP threads. They compare the two
scores. Run the four checks from the
[activated environment](#run_tests):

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
parameter changes in between leave behind. This check compares scores
at one thread setting. [E5](#hybrid-emulator-accuracy-test) answers a
different question: it compares the **EMUL2 and CAMB prediction
vectors** at the same cosmology and nuisance parameters, with the full
survey precision.

### Scale-cut diagnostics (`test_scale_cut_diagnostics.py`) <a name="scale_cut_diagnostics"></a>

**Which matter-power scales contribute to shear?** At the frozen TATT
cosmic-shear fiducial, a notebook can compute the response of a shear
spectrum $`C_\ell`$ or correlation function $`\xi_\pm(\theta)`$ to the
matter power at each wavenumber. The response is per logarithmic
wavenumber and normalized. The cumulative response is the fraction of
the *absolute* response below a chosen wavenumber. These diagnostics
describe the sensitivity of a measurement. Running them removes no
survey bins.

**Run the four shear checks.**

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_scale_cut_diagnostics.py
```

- `test_dlnC_ss_dlnk` and `test_dlnxi_dlnk` require finite responses in
  Fourier and real space, and compare single calculations with the
  matching entries of a batch calculation.
- `test_rf_C_ss` and `test_rf_xi` check the cumulative responses.

The EE and $`\xi_+`$ arrays must stay between $`-10^{-6}`$ and 1.01.
The margins allow for integration error near the endpoints. For the
nonempty EE entries, the result at the largest cutoff must be at least
the result at the smallest cutoff, within $`10^{-6}`$. The Fourier grid
includes $`\ell=3`$ and 10 to test the integration branch at low
multipoles.

**Plot the shear responses.** Evaluate the frozen shear model and save
the PNG, with an array file next to it:

```bash
python projects/lsst_y1/tests/data_vector/test_scale_cut_diagnostics.py \
  --plot /tmp/scale_cut_responses.png
```

To redraw from those arrays without evaluating a model:

```bash
python projects/lsst_y1/tests/data_vector/test_scale_cut_diagnostics.py \
  --redraw /tmp/scale_cut_responses.png
```

![Fourier and angular shear responses to matter-power scales](figures/scale_cut_responses.png)

The default grid has 497 logarithmically spaced wavenumbers plus the
three test nodes. Refining the grid from 252 to 500 samples in total
changed the interpolated signed curves by at most 0.4% of each peak.

The top panels show where each signed response peaks. Each curve is
divided by its largest absolute value over the plotted range. The lower
panels show the cumulative fraction of the absolute response, from low
to high wavenumber. For source bins 1 and 2 at 54 arcmin, modes up to
$`k=0.2\,h\,\mathrm{Mpc}^{-1}`$ give 77% of the absolute $`\xi_+`$
response and 0.41% of the $`\xi_-`$ response.
[Saved curves](figures/scale_cut_responses.npz)

**Clustering scale cuts.** The UV-fraction cut splits the power
spectrum of each lens bin at $`k_{\rm max}/D(z)`$ into a low-wavenumber
part (IR) and a high-wavenumber part (UV). Here $`D(z)`$ is the linear
growth factor normalized at zero redshift. The cut projects both parts
into angular bins and keeps angular bins, from large angles down, until
the UV fraction reaches 5%.

The test runs the cut with three projection methods:

- Limber: the Limber approximation, which uses the power at a single
  wavenumber for each multipole and distance;
- FKEM: an exact (non-Limber) projection of the linear power below a
  multipole cap, with the nonlinear correction added in Limber;
- low-rank SVD: an approximate non-Limber projection for clustering,
  built from a singular-value decomposition (SVD) truncated at a chosen
  rank.

[The non-Limber checks](#nonlimber_checks) give the details. Run the
three projections together:

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestWggScaleCut
```

The output lists the residual $`w_{\rm IR}+w_{\rm UV}-w`$, the maximum
UV fraction and the smallest kept angle of each lens bin. With the cut
off, the code must recover the unfiltered $`w(\theta)`$: exactly for
Limber, and within the test tolerances for the non-Limber engines. A
tighter cut must keep a subset of the angular bins of a looser cut.
Restoring the original settings must recover the initial data vector
bit for bit.

**Which modes contribute to clustering at a nonzero quadratic bias?**
The pytest command above only runs assertions. The next figure
evaluates FKEM and rank-16 SVD at the same fiducial with nonzero
quadratic bias, with both multipole caps at 250 and both early exits
off. The early exit switches a bin to Limber once the non-Limber result
agrees with Limber within a tolerance
([early-exit checks](#nonlimber_tolerance)). The panels show the third
lens bin. [Model and biases](#nonlimber_checks)

![High-wavenumber fraction of clustering power and angular correlation with matched non-Limber caps](figures/nonlimber_bias250/clustering_windows.png)

For each cutoff $`k_{\rm cut}`$, the native code splits the signal
into the low-wavenumber (IR) and high-wavenumber (UV) terms. The plotted
fraction is $`|{\rm UV}|/(|{\rm IR}|+|{\rm UV}|)`$. The curves use 513
logarithmically spaced cutoffs. The survey mask stays fixed.

Near $`k_{\rm cut}=0.199\,h\,\mathrm{Mpc}^{-1}`$, both engines give a UV
fraction of about 24% at 5.6 arcmin and 4.5% at 106 arcmin. At 5.6
arcmin and $`k_{\rm cut}=3.59\,h\,\mathrm{Mpc}^{-1}`$, the FKEM UV
fraction is 0.20%. Interpolation on a coarser grid of 129 nodes gives
5.2% at the same point. The denser grid is therefore needed to resolve
this minimum. Other extrema can still fall between its nodes.
[Arrays for all five lens bins](figures/nonlimber_bias250/clustering_windows.npz)

**Step 1:** Recompute the window curves and figure in a fresh directory.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study windows --samples 513 --output /tmp/lsst_bias250
```

**Step 2:** Redraw from the saved arrays without evaluating a model.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-windows --output /tmp/lsst_bias250
```

### Native integration accuracy (`test_accuracy.py`) <a name="native_integration_accuracy"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)
**How the three checks build on one another**

1. Choose the MCMC settings of the line-of-sight integration on the
   focused draws of cosmology and nuisance parameters.
2. Carry those settings into the [fiducial accuracy checks](#accuracy_checks),
   which change the CAMB and native grids one control at a time and then
   all together.
3. [Test the accepted settings at 75 saved points](#nmodels_check), which
   measures the combined error away from the fiducial.

Focused draws are random points inside the region allowed by the Fisher
forecast; broad draws cover the whole prior.

At each point, the check raises only the number of integration nodes.
It keeps CAMB, the input power, the physical parameters and the survey
precision fixed. The focused points set the accuracy needed for MCMC.
The points in the tails of the prior guide the settings for
postprocessing, which reweights a finished chain with another
likelihood setting.

The check runs on six likelihoods: cosmic shear ($`\xi_\pm`$), 2×2pt
($`\gamma_t`$ and $`w(\theta)`$) and 3×2pt, each with NLA and with TATT
intrinsic alignments. The configurations keep the frozen survey and
intrinsic-alignment inputs. They use the MCMC CAMB settings
(`AccuracyBoost`/`k_per_logint`/`kmax` = 1.05/10/10, HMCode2020 and
$`N_{\rm eff}=3.046`$). They read the FKEM cap and the early-exit
tolerances from each likelihood class.

`integration_accuracy` sets the global integration level. Each
$`C_\ell`$ is a weighted sum of its integrand at fixed Gauss–Legendre
nodes in comoving distance. Raising the level increases the number of
nodes in every radial integral. Level 0 uses these node counts:

    cosmic shear: 96 nodes
    galaxy-galaxy lensing: 64 nodes
    galaxy clustering: 128 nodes

On top of the global level, three keys multiply the node count of a
single observable:

| Observable | Key | MCMC setting | Reference |
| --- | --- | ---: | ---: |
| **All integrations** | `integration_accuracy` | **0** | **7** |
| Cosmic shear $`\xi_\pm`$ | `integration_accuracy_ss` | 1 | 2 |
| Galaxy–galaxy lensing $`\gamma_t`$ | `integration_accuracy_gs` | 1 | 2 |
| Galaxy clustering $`w(\theta)`$ | `integration_accuracy_gg` | 1 | 2 |

The scan uses level 7 with local multipliers of 2 as its reference,
with 16384 nodes per integral. A finer setting, level 7 with
multipliers of 4, checks that this reference is stable.

#### Cosmologies and nuisance parameters <a name="native_integration_points"></a>

The standard accuracy comparison uses **25 focused and 25 broad-prior
draws per configuration**. Each draw varies the cosmology and the
nuisance parameters together. The test saves the seed, and every
candidate setting uses the same rows. A separate comparison covers the
known failure points. The MCMC settings must give $`\Delta\chi^2<0.2`$ at every
focused point.

For cosmic shear and 3×2pt, the focused points are the 25 focused
cosmologies of each probe's E5 table. The points also keep the complete
rows of the bounded NLA Fisher draws that produced them. The complete rows keep the correlations with
the alignment amplitudes, photo-z shifts, shear calibration and, for
3×2pt, lens biases. These draws approximate the forecast region.
Samples from a posterior can also supply points for this comparison.
[Shear inputs](../fisher_reference/focused_nuisance_25.npz) ·
[3×2pt inputs](../fisher_reference/3x2pt/focused_nuisance_25.npz)

The 2×2pt diagnostic uses the existing 25-point **3×2pt ΛCDM** focused
bank and 25 new full-prior draws with all 27 sampled coordinates varied.
There is no separate live 2×2pt MCMC example or 2×2pt Fisher forecast;
the contours in its figures are labeled as borrowed 3×2pt contours.
[2×2pt broad coordinates and proposal history](borrowed_2x2_broad_seed5137.npz)

The largest level-0 distances over the 25 points were:

- cosmic shear: Δχ² = 1.2×10⁻³ (NLA) and 1.3×10⁻³ (TATT);
- 2×2pt: Δχ² = 2.66×10⁻³ with both alignment models;
- 3×2pt: Δχ² = 2.0×10⁻³ (NLA) and 2.2×10⁻³ (TATT).

The six combinations of probe and alignment model give 150 passing
evaluations from 75 distinct draws. TATT reuses the NLA draws of each
probe and fixes its three extra coefficients at `LSST_A2_1=0.05`,
`LSST_BTA_1=0.05` and `LSST_A2_2=-1.51541`. This tests the TATT
response on those draws. A separately sampled TATT posterior would also
test the extra nuisance directions. Each saved row keeps its original
row index in the Fisher sample.
[Shear NLA](figures/focused_shear_nla.txt) ·
[Shear TATT](figures/focused_shear_tatt.txt) ·
[3×2pt NLA](figures/focused_3x2pt_nla.txt) ·
[3×2pt TATT](figures/focused_3x2pt_tatt.txt)

#### Broad-prior stress points <a name="native_integration_selection"></a>

The tail check takes ten demanding points from the [50-point
numerical-accuracy check](#nmodels_check), in addition to the standard
25 broad draws per configuration. Here $`A_s`$ is the primordial
amplitude, $`b_i`$ the linear bias of lens bin $`i`$, and "fid" marks
the fiducial value.

- Five points maximize $`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2`$ over
  the five lens bins.
- Five points keep $`\Omega_m`$, $`A_s`$ and the biases fixed and
  maximize the redshift slope of the alignment amplitude, `LSST_A1_2`.

The check evaluates each point for cosmic shear, 2×2pt and 3×2pt, with
NLA and with TATT. A warm-up evaluation at the fiducial fills the caches before
the ten measurements.
[Source coordinates and seeds](../nmodels_points_example2.npz)

Two of the high-amplitude points show why the draws must keep the
nuisance parameters. Seeds 191 and 192 have alignment amplitudes
`LSST_A1_1` near −4.0 and −4.9. Both points lie outside the marginal
95% Fisher ellipses of alignment amplitude and redshift slope, for both
probes.
[Alignment coordinates and marginal ellipses](figures/native_ia_fisher_ellipses.json)

At level 0 with unit multipliers, seed 191 gives 3×2pt distances
Δχ² = 3.4 (NLA) and 4.5 (TATT); seed 192 gives Δχ² = 0.37 (NLA) and
0.39 (TATT).
[3×2pt NLA broad scan](figures/native_integration_3x2pt_nla.txt) ·
[3×2pt TATT broad scan](figures/native_integration_3x2pt_tatt.txt)

#### Shear refinement for postprocessing <a name="native_integration_results"></a>

For a minimal shear-only refinement of an alignment-tail point, keep the
global level 0 and set `integration_accuracy_ss: 4`,
`integration_accuracy_gs: 1` and `integration_accuracy_gg: 1`. This
raises the shear integral from 96 to 384 nodes and keeps the two galaxy
integrals as they are.

This shear-only table uses level 7 with unit local multipliers as its
reference. Over the 40 cosmic-shear and 3×2pt stress evaluations of the
ten selected points, the largest distance was below Δχ² = 0.0048. The
two 2×2pt likelihoods (NLA and TATT) gave distances below 0.0032 with
all three multipliers at 1.
[Per-seed unit and shear-only refinement](figures/native_shear_refinement.json)

A direct 3×2pt comparison shows that doubling the shear multiplier is
not enough. Four points failed with both alignment models, with maximum
Δχ² = 0.91 (NLA) and 0.92 (TATT). On the same machine, the mean native
runtimes with multipliers 1, 2 and 4 were close. Check other tail
regions again when they matter for an inference.
[Per-seed distances and measured native cost](figures/native_postprocessing_ss_cost.txt)

Raise the local multiplier of the affected observable before raising
the global level. Compare the runtimes of passing options on the same
machine. Use one warm-up evaluation, ten different points, the same
OpenMP thread count and one BLAS thread.

To test the per-observable multipliers themselves, double one multiplier at a time:

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_projection_quadrature.py
```

The test raises `integration_accuracy_ss`, `integration_accuracy_gs`
and `integration_accuracy_gg` to 2, one at a time, at the frozen 3×2pt
fiducial. Only the block of that observable may change; every other
entry must stay the same bit for bit. For gs and gg, both Limber inputs
of the FKEM split must change too.

Resetting the multiplier to 1 must restore the vector. Setting
`integration_accuracy_gs: 2` in the YAML and through the notebook
setter must give the same result. The values 0, −1, nan and inf must
stop the run with an error message. The message names the setting and
says that it must be finite and positive.

The 17-setting scan measures the native cost with CAMB fixed. It ranks
the settings that pass at every stress point by their native cost,
summed over the six likelihoods. Timings within 5% of the minimum count
as a tie; a componentwise stricter setting wins such a tie when its
largest measured error does not increase. These measurements are
advisory and apply to postprocessing.
[17-setting scan](figures/native_integration_selection.txt)

In the upper panel, each marker is the **largest error among the ten
selected broad-prior stress points**. The error is relative to level 7
with local multipliers of 2. A marker above the dashed $`\Delta\chi^2=0.2`$ line
means that at least one point fails, not that every point fails. These
stress points are separate from the focused MCMC checks.

The table separates the two point sets and the three numerical comparisons.
For both sets, **MCMC → reference** compares the MCMC
level 0, local (1, 1, 1) setting with level 7, local (2, 2, 2);
**MCMC → finer** compares that same MCMC setting with level 7, local
(4, 4, 4). **Reference → finer** tests convergence of the two refined
calculations. The focused and prior-tail point sets differ, so their maxima
must not be compared row by row.

**Maximum Δχ² at 25 focused points**

| Likelihood | MCMC → reference | MCMC → finer | Reference → finer |
| --- | ---: | ---: | ---: |
| Cosmic shear, NLA | 0.001183 | 0.001183 | 1.13×10⁻¹¹ |
| Cosmic shear, TATT | 0.001343 | 0.001343 | 1.29×10⁻¹¹ |
| 2×2pt, NLA (borrowed ΛCDM bank) | 0.002662 | 0.002662 | 2.45×10⁻¹⁵ |
| 2×2pt, TATT (borrowed ΛCDM bank) | 0.002662 | 0.002662 | 2.45×10⁻¹⁵ |
| 3×2pt, NLA | 0.002035 | 0.002035 | 1.21×10⁻¹¹ |
| 3×2pt, TATT | 0.002185 | 0.002185 | 1.41×10⁻¹¹ |

**Maximum Δχ² at ten prior-tail points**

| Likelihood | MCMC → reference | MCMC → finer | Reference → finer |
| --- | ---: | ---: | ---: |
| Cosmic shear, NLA | 3.217 | 3.217 | 6.81×10⁻⁹ |
| Cosmic shear, TATT | 4.227 | 4.227 | 6.84×10⁻⁹ |
| 2×2pt, NLA | 0.003129 | 0.003129 | 4.07×10⁻¹⁴ |
| 2×2pt, TATT | 0.003129 | 0.003129 | 4.11×10⁻¹⁴ |
| 3×2pt, NLA | 3.438 | 3.438 | 8.51×10⁻⁹ |
| 3×2pt, TATT | 4.462 | 4.463 | 8.54×10⁻⁹ |

The borrowed 2×2pt rows test the same numerical controls as 3×2pt on
ΛCDM focused points; they do not select settings for a separate 2×2pt
MCMC example. In the new 25-point 2×2pt broad banks, the largest
MCMC → finer distance is 0.0167144 for both NLA and TATT, with 0/25
failures. At the selected postprocessing native setting (level 0,
local 8, 2, 2), the largest postprocessing → finer distance is
0.001367. The ten-point prior-tail table above is a separate stress
selection. These values read from the saved [NLA](figures/borrowed_2x2pt_nla.txt)
and [TATT](figures/borrowed_2x2pt_tatt.txt) scores.

![LSST Y1 2×2pt NLA borrowed-bank accuracy](figures/borrowed_2x2pt_nla.png)

![LSST Y1 2×2pt TATT borrowed-bank accuracy](figures/borrowed_2x2pt_tatt.png)

The 2×2pt plots reuse the N-random-models layout. Circles show broad
draws, triangles show the borrowed ΛCDM focused draws, and the
solid/dashed contours are the 68%/95% **3×2pt ΛCDM** Fisher projections.
Colors encode MCMC → reference Δχ²; the dashed line marks 0.2.
The color scale saturates at 1, as in the 3×2pt N-random-models figure.

**Step 1: verify the 2×2pt configurations and precision.** From the
activated `Cocoa/` directory, run:

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py --borrowed-2x2-preflight
```

**Step 2: score the 25 focused and 25 broad points for both alignment models.**

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py -k borrowed_2x2_accuracy
```

**Step 3: redraw the NLA figure from its saved scores.**

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py --plot-borrowed-2x2 2x2pt_nla
```

**Step 4: redraw the TATT figure from its saved scores.**

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py --plot-borrowed-2x2 2x2pt_tatt
```

[Focused scores](figures/focused_3x2pt_nla.txt) ·
[Both-reference prior-tail scores](figures/native_reference_stability.tsv)

**Conclusion.** Nine of the 17 candidates pass all six likelihoods at
all ten stress points. The gray-band postprocessing choice is level 0
with local multipliers (8, 2, 2). Its largest distance is
Δχ² = 0.01115, and the sum of its six mean native times is 94.0% below
that of the level-7 (2, 2, 2) reference. The shear multiplier 8 costs
0.68% more than multiplier 4 on this paired workload; it lowers the
largest shear distance from 0.000405 to 0.00000919. Both settings pass,
but the measured cost difference is negligible and the stricter one
improves robustness.

The gray band marks the **native integration settings selected for
postprocessing**. These settings pass the ten tested points in all six
likelihoods, with CAMB and the other likelihood settings fixed. They
pass against both the level-7 (2, 2, 2) and the finer (4, 4, 4) references.
[Both-reference distances](figures/native_reference_stability.tsv).

The tested points do not cover the full prior. The
[complete-model cost check](#accuracy_checks) tests these settings
together at another broad point. The focused tests support the cheaper
MCMC settings, so this tail result does not require raising them.

<img src="figures/native_integration_candidates.png" width="900" alt="LSST Y1: 17 native settings, worst broad-prior errors, and runtime relative to level 7 with local multipliers of 2">

The lower panel shows the change, in percent, of the mean CosmoLike
evaluation time relative to the level-7 (2,2,2) reference of the same
likelihood. Zero means equal time; negative values mean faster
evaluation.

#### Running the native integration check <a name="native_integration_running"></a>

Use Bash in the main `cocoa/Cocoa/` directory with Cocoa activated
(`source start_cocoa.sh`). The broad-prior timing comparison uses eight
OpenMP threads and one BLAS thread.

**Step 1:** Set eight OpenMP threads and one BLAS thread.

- Linux

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

- macOS (arm)

      export OMP_NUM_THREADS=8 COCOA_TEST_OMP_THREADS=8 OMP_DYNAMIC=FALSE \
        OMP_PROC_BIND=disabled OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
        OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1

**Step 2:** Check the MCMC settings at the focused points of the four combinations of probe and alignment model.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py -k focused_native_accuracy
```

**Step 3:** Compare the cost and accuracy of the MCMC and postprocessing settings on the two joint samples (broad and focused).

```bash
COCOA_NATIVE_COST_SEARCH=1 python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_accuracy.py -k test_native_cost_search
```

Each probe uses its first ten focused points. The reports
`cost_shear.txt` and `cost_3x2pt.txt` record the native likelihood
costs for NLA and TATT, in `projects/lsst_y1/chains/native_integration/`.

**Step 4:** Measure the targeted tail errors and native costs.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py -k native_integration
```

The check writes one table per likelihood, `native_integration_selection.txt`
and `native_integration_candidates.png` to `projects/lsst_y1/chains/native_integration`.

**Step 5:** Redraw the broad-prior figure from a saved selection table.

```bash
python projects/lsst_y1/tests/data_vector/generate_native_integration_figure.py \
  projects/lsst_y1/chains/native_integration
```

Without an argument, the script redraws the published figure from
`tests/data_vector/figures`.

### Accuracy checks (`test_accuracy.py`) <a name="accuracy_checks"></a>

These checks start from the MCMC integration settings selected in the
[native check](#native_integration_accuracy). They read the frozen
configuration, report differences and do not change the project
settings.

At the frozen fiducial, let $`m_0`$ be the prediction at the MCMC
settings and $`m_1`$ the prediction after a change of numerical
settings. Each check reports the prediction distance
$`(m_1-m_0)^T C^{-1}(m_1-m_0)`$, with the same masked survey precision
and the same nuisance parameters in both evaluations. There are two
kinds of check:

- the single-setting scan raises one setting at a time, for 3×2pt with
  NLA, and reuses the same baseline prediction;
- the combined checks raise all settings together, for cosmic shear,
  2×2pt and 3×2pt, each with NLA and with TATT.

The combined checks use the values of the next table.
[Accuracy settings and their meaning](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_accuracy)

<a name="accuracy_raised_settings"></a>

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

At the frozen fiducial, the combined distances were:

- cosmic shear: Δχ² = 0.0082 (NLA) and 0.0083 (TATT);
- 2×2pt: Δχ² = 0.0035 with both alignment models;
- 3×2pt: Δχ² = 0.0071 (NLA) and 0.0072 (TATT).

The combined distance includes the cross terms between the changes of
all settings.

Every likelihood YAML of this project and the notebook wrappers set
`internal_accuracyboost: 1.0`, which selects the exact single-grid
calculation. The default of the C library, 0.5 (in `structs.c`),
applies only when no caller sets the value.

- The lsst_y1 scan measured
  $`\Delta^T C^{-1} \Delta \leq 10^{-9}`$ against the single-grid
  calculation for values down to 0.27.

**Step 1:** Use the activated environment and OpenMP settings from
[Running the tests](#run_tests).

**Step 2:** Run the seven fiducial checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py \
    -k 'TestAccuracyAdvisory and not nmodels'
```

**Accepted integration levels.** This check tests the accepted range of
`integration_accuracy`, the level that selects the number of
integration nodes, without evaluating a cosmology.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_accuracy.py::TestAccuracyBoundaries::test_integration_levels
```

Each trial runs in its own child process. Every tested level in
$`[-126,126]`$, endpoints included, must exit successfully. At
$`\pm127`$, the trial must exit with a nonzero status *and* print
`must be in [-126, 126]`. A crash for another reason fails the check.
The output lists the accepted and rejected levels.

#### Complete-model cost diagnostic <a name="accuracy_cost"></a>

**Diagnose a missed target.** The single-setting scan compares each
prediction with the MCMC baseline. To see whether a change moves the
prediction *toward* the reference, this diagnostic scores every
candidate against the same fully refined prediction. It uses the same
point, mask and covariance for every candidate.

**Step 1:** In [activated Cocoa](#run_tests), set **four OpenMP threads
and one BLAS thread** for this timing comparison. Choose your platform.

<details><summary>Linux</summary>

```bash
export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 \
  OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores \
  OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

<details><summary>macOS (arm)</summary>

```bash
export OMP_NUM_THREADS=4 COCOA_TEST_OMP_THREADS=4 \
  OMP_DYNAMIC=FALSE OMP_PROC_BIND=disabled OMP_PLACES=cores \
  OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
```

</details>

**Step 2:** Measure the saved 3×2pt point in the prior tail, seed 191,
against the high-controls vector with local multipliers ×1. The high
controls are the values of the [raised settings table](#accuracy_raised_settings).
Choose a new output directory.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose \
  --seed 191 --output /tmp/lsst_accuracy_seed191_base
```

**Step 3:** Score the saved vectors again against the high-controls
reference with local multipliers ×4. Check that reference independently
against ×8. Measure the setting selected by the native scan with the
other controls raised. This reproduces the published record without
rerunning the first control grid.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose \
  --seed 191 --refine-from /tmp/lsst_accuracy_seed191_base \
  --native-selection projects/lsst_y1/tests/data_vector/figures/native_integration_selection.txt \
  --output /tmp/lsst_accuracy_seed191_refined
```

**Step 4:** Redraw the published panels without evaluating any models.

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose \
  --replot projects/lsst_y1/tests/data_vector/figures/accuracy_diagnostic
```

<img src="figures/accuracy_diagnostic/accuracy_cost.png" width="900" alt="LSST Y1 seed 191: prediction distances against high-controls level 10 local ×4, independently checked against ×8, and relative full and CosmoLike costs for 32 measured configurations">

The level-10 local ×4 reference has 32,768 nodes per native integral.
It differs from the local ×8 result by only
$`\Delta\chi^2=5.09\times10^{-11}`$. This reference for the broad tail
is separate from the [75-point accuracy baseline](#nmodels_check).

For the saved **3×2pt NLA prior-tail draw at seed 191**, the ordinary
MCMC setting (global integration level 0; local shear, galaxy–shear and
clustering multipliers 1, 1, 1) gives $`\Delta\chi^2=3.501`$ against
the high-controls level-10 local ×4 reference. The native-scan setting,
global level 0 with local multipliers (8, 2, 2), gives
$`\Delta\chi^2=0.108094`$ against that reference and 0.108095 against
the independent high-controls local ×8 reference. The level-0 (8, 2, 2)
setting's measured full and CosmoLike times are 94.7% and 99.1% lower
than those of the local ×4 reference. For seed 191 alone, raising only
the shear multiplier to 4 is the fastest passing choice
($`\Delta\chi^2=0.108006`$ against local ×4). The native recommendation
above instead covers six likelihoods at ten points and chooses ×8
within the 5% native timing tie because it lowers the largest measured
error. The selected native setting with the other controls raised
reaches $`\Delta\chi^2=7.51\times10^{-6}`$ against both references.

In the figure, red crosses fail the 0.2 limit against at least one of
the two references, and blue circles pass. The gray reference has zero
distance by definition. Each timing is a mean over ten different
cosmology and nuisance points after a warm-up, with four OpenMP threads
and one BLAS thread.
[Scores and timings](figures/accuracy_diagnostic/diagnostic.json) ·
[Theory vectors and precision](figures/accuracy_diagnostic/vectors.npz) ·
[Finer reference vector](figures/accuracy_diagnostic/reference_stability.npz)

<details><summary>Run the same diagnostic for a different dark-energy model</summary>

The diagnostic needs a configured LSST Gaussian likelihood with a CAMB
model. It needs a YAML file that gives the value of every sampled
parameter at the target point. It also needs ten more rows with different
cosmologies and nuisance values inside the priors of that model. For a
runnable CPL example (dark energy with an equation of state linear in
the scale factor), take the first saved broad draw:

```bash
python - <<'PYPOINT'
from pathlib import Path
import numpy as np
import yaml

bank = Path("projects/lsst_y1/tests/fisher_reference/3x2pt")
row = np.genfromtxt(bank / "prior_25_joint.txt", names=True)[0]
point = {key: float(row[key]) for key in row.dtype.names}
Path("/tmp/lsst_cpl_point.yaml").write_text(yaml.safe_dump(point))
PYPOINT
```

Copy the header line and the first ten focused rows, which set the timing points:

```bash
head -n 11 projects/lsst_y1/tests/fisher_reference/3x2pt/focused_25_joint.txt \
  > /tmp/lsst_cpl_timing.txt
```

Print the resolved configuration, priors, coordinates and candidate settings without evaluating models:

```bash
python projects/lsst_y1/tests/data_vector/test_accuracy.py diagnose \
  --config projects/lsst_y1/tests/fisher_reference/3x2pt/benchmark.yaml \
  --point /tmp/lsst_cpl_point.yaml --timing-points /tmp/lsst_cpl_timing.txt --dry-run
```

Replace `--dry-run` with `--output /tmp/lsst_cpl_accuracy` to run the
measurements. For another dark-energy model in the code, supply its own
YAML and both sets of coordinates. Check that its refined reference
has converged. The frozen ΛCDM scores and the emulator training range
apply only to the physics and parameters they were made for.

</details>

### The N-random-models check <a name="nmodels_check"></a>

[**Mechanism.**](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nmodels)
The N-random-models check compares the MCMC prediction with a refined
prediction at many saved random points in parameter space, not only at
the fiducial.

**Carry the fiducial settings into the 75-point check.** The fiducial
checks read the [frozen 3×2pt configuration](../frozen/frozen_config_example2.py)
(`example2`). They only report distances; they never write the
settings of the next check.

1. Put the accepted MCMC settings for CosmoLike in the [3×2pt class
   YAML](../../likelihood/combo_3x2pt.yaml). Check the [Evaluate
   YAML](../../EXAMPLE_EVALUATE2.yaml) for likelihood overrides, and set
   its CAMB settings to the accepted values. In this project, the native
   global and internal boosts are 1, integration is level 0 with unit
   multipliers, and CAMB uses `AccuracyBoost=1.05`, `k_per_logint=10`,
   `kmax=10`. A deliberate change of these settings also requires
   [refreshing the affected fiducial snapshot](#refreeze).
2. The 75-point check reads that **live** Evaluate YAML together with
   the class defaults. Its refined prediction uses the
   [raised settings table](#accuracy_raised_settings), set by
   `HIGH_ACCURACY_LIKELIHOOD` in [the project test settings](../cocoa_test_utils.py)
   and by the shared high-accuracy CAMB settings. Keep these settings
   equal to the table.
3. Run the command below. Check the printed MCMC settings for CosmoLike,
   the CAMB boost and the requested and effective transfer limits
   (10/10 Mpc⁻¹). The reference generator prints the refined settings
   (50/120 Mpc⁻¹). The focused test checks the resolved baseline and
   refined configurations, the input coordinates, the archive hashes
   and the masked precision. If one of them does not match, inspect the
   changed input before regenerating references.

The combined comparison measures the total numerical error at many
points. It cannot tell which setting caused a discrepancy.

The first 50 points are 25 broad draws and 25 held draws. A held draw
keeps selected parameters fixed at the evaluation point. The other 25
points vary all 27 sampled cosmology and nuisance parameters together
inside the joint 95% Fisher region for ΛCDM. The integration and
emulator accuracy checks use their own sets of 25 broad and 25 focused
points.
[Original 50 inputs](../nmodels_points_example2.npz) ·
[25 focused inputs](../nmodels_focused_example2.npz)

#### Running the N-random-models check <a name="nmodels_running"></a>

Use the activated `Cocoa/` directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Compare predictions at the MCMC settings with the saved vectors.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_accuracy.py -k nmodels
```

To update the references on purpose, use the same environment and
record the accepted settings. The commands below evaluate the saved
input points. They do not draw new points or change the saved input
files. If you replace the broad reference or the saved scores, the
focused input file must also record the hashes of the new files.

**Refresh the saved vectors**

**Step 1:** Recompute and save the refined predictions.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py --nmodels
```

**Step 2:** Refresh the refined predictions for the 25 focused inputs.

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py --nmodels-focused example2
```

The environment variable `COCOA_ACCURACY_NMODELS_FIGURES` sets the
folder of the figure. If it is unset, the figure goes to the system
temporary folder. The run then changes no project file.

#### How the points are drawn <a name="nmodels_draw"></a>

The 50 points were first drawn with seeds 137–186. The table keeps the 32
rows that satisfy the priors in their positions and redraws the other
18 with independent seeds 187–204. For each row, it records both
seeds, the row index in the first draw, and the Git revision and
SHA-256 checksum of the first archive. The loader checks the table
checksum and all scalar and joint priors, including
$`0.89\leq n_s\leq1.04`$ and $`\Omega_m<0.475`$.

The 25 broad draws vary the cosmological parameters, the NLA amplitude
and redshift slope, and the five lens biases. Each lens bin satisfies
$`(A_s/A_s^{\rm fid})(b_i/b_i^{\rm fid})^2\leq8`$. The 25 held draws
keep $`\Omega_m`$, $`A_s`$ and the five biases fixed at the evaluation
point. They vary $`H_0`$, $`\Omega_b`$, $`n_s`$ and the two NLA
parameters. All 50 rows use the fiducial shear calibration and photo-z
shifts, with $`w_0=-1`$ and $`w_a=0`$. The three extra boundary points
of the non-Limber study belong to the [cap study](#nonlimber_tolerance).

The 25 focused rows come from a Fisher matrix at the same ΛCDM
fiducial. The draw fixes the two dark-energy parameters and inverts the
remaining 27-parameter Fisher matrix. It then draws the cosmology,
alignment, lens bias, photo-z and shear calibration parameters
together. Each row lies inside the joint 95% ellipsoid and the analysis
priors.
[Focused coordinates, precision and proposal indices](../nmodels_focused_example2.npz)

#### The N-random-models figure <a name="nmodels_figure"></a>

In the figure, circles mark broad draws, diamonds mark held draws and
triangles mark focused (joint Fisher) draws. The amplitude axis shows
the largest $`A_s b_i^2/(A_s b_i^2)_{\rm fid}`$ among the five lens
bins. The dashed line marks $`\Delta\chi^2=0.2`$, and the color scale
stops at 1.

The upper-middle panel overlays the 68% and 95% marginalized contours
in $`\Omega_m`$ and $`10^9 A_s`$. A point selected inside the
27-dimensional region can lie outside a two-dimensional 95% contour.
The upper-right panel shows the same contours with tighter axis
ranges.
[Conditional ΛCDM contours](../fisher_reference/3x2pt/lcdm_accuracy_contours.json)

![Distances for 50 prior and 25 focused LSST Y1 3×2pt predictions](accuracy_nmodels75_example2_seed137.png)

**Redraw the published figure from its saved measurements.** From the
activated `Cocoa/` directory, choose a new output path:

```bash
python projects/lsst_y1/tests/generate_frozen_reference.py \
  --plot-nmodels example2 --output /tmp/lsst_nmodels75.png
```

The command reads the [75 scores](accuracy_nmodels75_example2_seed137.txt),
the two point tables, the frozen fiducial and the conditional ΛCDM
contour. It does not run CAMB or CosmoLike. To measure other numerical
settings, run the [prediction comparison](#nmodels_running).


#### Measured N-random-models results <a name="nmodels_results"></a>

At the MCMC integration level 0, **25/25 focused predictions pass**
$`\Delta\chi^2<0.2`$, with median $`6.3\times10^{-3}`$ and maximum
$`8.5\times10^{-3}`$. Among the first 50 points, seven broad draws and
two held draws exceed 0.2; the saved record keeps all their distances.
The largest distances are Δχ² = 5.8 for the broad draws and 0.42 for the
held draws, at seeds 175 and 174, with alignment amplitudes −4.3 and
+4.2. These distances combine every numerical difference. The
[focused native test](#native_integration_points) isolates the
integration error at fixed CAMB.
[All 75 distances](accuracy_nmodels75_example2_seed137.txt) ·
[Focused vectors at MCMC settings](accuracy_nmodels75_example2_seed137_ordinary.npz) ·
[Refined focused vectors and precision](../frozen/nmodels_focused_example2.npz)

### Accuracy requirement: ΛCDM vs w0wa <a name="lcdm_w0wa_accuracy"></a>

The [N-random-models check](#nmodels_check) measures the full MCMC
setting at 50 broad and 25 focused points of ΛCDM: its example 2 fixes
$`w_0=-1`$ and $`w_a=0`$. The [native integration check](#native_integration_accuracy)
uses w0wa points but holds CAMB fixed, so it does not measure the full
MCMC setting there. Examples 3 and 4 must be tested with both dark-energy
coordinates varying before their numerical settings can be judged over
their w0wa parameter space. The w0wa Fisher region extends farther in
$`\Omega_m`$ than the ΛCDM region, so an accurate ΛCDM setting alone
does not establish accuracy throughout the w0wa focus.

The figure places the saved 25 ΛCDM focused points beside the 25 joint
w0wa Fisher-focused points used by the accuracy check. Every orange diamond
satisfies example 4's CAMB + HMCode2020 parameter ranges and its
baryon-density and alignment-amplitude prior cuts. The gray region shows the visible part of
its independent $`-2<w_0\leq-0.01`$ and $`-3\leq w_0+w_a<-0.4`$ ranges.
The points also obey the example's $`0.2<\Omega_m<0.475`$ prior.
Solid and dashed curves show 68%
and 95% two-dimensional Fisher covariance ellipses. The ΛCDM region is a point at
$`(w_0,w_a)=(-1,0)`$ in the right panel.

The [certified w0wa Fisher reference](../fisher_reference/mcmc_w0wa/3x2pt/reference.json)
was computed with CAMB + HMCode2020 at the common ΛCDM fiducial
$`(\Omega_m,10^9A_s,w_0,w_a)=(0.3,2.1,-1,0)`$. No contour has been
translated. The Gaussian contours extend beyond the analysis prior; the
[25 saved focused coordinates](../fisher_reference/mcmc_w0wa/3x2pt/focused_25_joint.txt)
are drawn from the joint 95% Fisher region subject to the exact example 4
prior. The [plotted coordinates](figures/lcdm_w0wa_space_focused_points.npz)
are the same rows.

![LSST Y1 ΛCDM and w0wa Fisher regions](figures/lcdm_w0wa_space.png)

**Redraw the figure and focused coordinates from saved inputs.** From the activated `Cocoa/`
directory, run:

```bash
python projects/lsst_y1/tests/data_vector/plot_lcdm_w0wa_space.py
```

The [full-setting comparison](test_w0wa_accuracy.py) uses separate
25-point focused banks inside the priors of examples 3 and 4. A
**focused point** is a joint cosmology and nuisance draw from the Fisher
approximation to the MCMC posterior, inside the example's actual priors;
these 25 points represent the region used to choose MCMC accuracy. A
**broad point** is a draw from the wider prior, used to check whether
postprocessing needs more accurate settings. Each candidate and its
refined reference have the same parameters, covariance,
CAMB route and HMCode2020 nonlinear model. The candidate list starts at
the ΛCDM MCMC setting and raises one numerical control at a time. The
high-accuracy reference raises the native and CAMB controls together.
The script calls its still more accurate cross-check `finer`: it doubles
the reference's local integration multipliers, raises CAMB
`AccuracyBoost` from 2 to 3, `k_per_logint` from 50 to 70 and `kmax`
from 50 to 70, and raises `kmax_boltzmann` from 40 to 60. All MCMC
candidate errors below use this same cross-check target. The accuracy
requirement is $`\Delta\chi^2<0.2`$ at every posterior-region draw. The
50 broad draws report errors
at the ΛCDM, selected w0wa and higher postprocessing settings.

The selected controls follow the fixed candidate order and the committed
paired timings for [shear](w0wa_accuracy/shear/timing.json) and
[3×2pt](w0wa_accuracy/3x2pt/timing.json): a stricter
passing candidate wins when it adds less than 10% or less than 0.01 s
per evaluation in **each** of CosmoLike and CAMB time, measured against
the first passing candidate. Scores and timings taken during the scoring
run do not choose the setting. The last column times the same ten
w0wa-bank rows with $`w_0=-1`$ and $`w_a=0`$ for both settings. It
adds the measured CosmoLike and CAMB times before comparing the settings;
the other coordinates stay fixed.

**Accuracy on 25 posterior-region w0wa draws; added time on ten ΛCDM rows**

| Likelihood | Largest $`\Delta\chi^2`$: ΛCDM setting vs cross-check target | Selected w0wa MCMC change from ΛCDM | Largest $`\Delta\chi^2`$: selected setting vs cross-check target | Added CosmoLike time | Added CAMB time | Added CosmoLike + CAMB time |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| Cosmic shear | 0.00910 | `kmax_boltzmann: 10` | 0.00910 | 5.95% | 0.35% | 0.45% |
| 3×2pt | 0.01166 | Turn off the non-Limber early exit for galaxy clustering and galaxy–shear: set `nonlimber_tolerance_gg=0` and `nonlimber_tolerance_gs=0` | 0.00719 | 8.08% | 0.25% | 0.66% |

The high-accuracy reference and its cross-check differ by at most
$`\Delta\chi^2=3.26\times10^{-6}`$ for shear and
$`2.71\times10^{-5}`$ for 3×2pt across the same 25 posterior-region
draws. These small differences check the stability of the target used
in both accuracy columns.

The ΛCDM setting passes the 0.2 limit at all 25 w0wa focused points
for both likelihoods. The stricter w0wa controls are chosen by
the low added cost rule, rather than changes needed to pass the wider
w0wa focused region. The saved per-point shear distance arrays are
identical at `kmax_boltzmann` 5 and 10; this bank shows no measured
shear accuracy gain from that increase.

`kmax_boltzmann` is a likelihood option that asks CAMB for a wider
$`P(k)`$ range. The CosmoLike timer measures the whole likelihood
call after CAMB, including receiving and interpolating $`P(k)`$; it does
not isolate the projection kernels. On the ten paired ΛCDM shear rows,
the likelihood mean changes from 0.02365 to 0.02505 s, while CAMB
changes from 1.381 to 1.386 s. The likelihood component rises by 5.95%
(about 0.00141 s), and CAMB rises by 0.35%. For 3×2pt, the component
changes are 8.08% and 0.25%. The timing record does not isolate the
operation responsible for the shear likelihood change.

The same w0wa banks include 50 broad-prior draws per likelihood. The
table compares the ΛCDM, selected w0wa and postprocessing settings at
the **same 50 broad points**, each against the cross-check target:

**Accuracy on 50 wider-prior w0wa draws.** The three setting columns
give the largest $`\Delta\chi^2`$ against the same cross-check target,
then the number of draws above 0.2 in parentheses. A positive reduction
means the selected w0wa setting lowers $`\Delta\chi^2`$ at the same draw.

| Likelihood | ΛCDM MCMC setting: maximum (failures/50) | Selected w0wa MCMC setting: maximum (failures/50) | Median per-point reduction | Largest per-point reduction | Higher postprocessing setting: maximum (failures/50) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cosmic shear | 28.83 (19/50) | 28.83 (19/50) | 0 | 0 | 0.00238 (0/50) |
| 3×2pt | 11.68 (19/50) | 11.63 (19/50) | 0.00417 | 0.169 | 0.00160 (0/50) |

[shear baseline scores](w0wa_accuracy/shear/base_broad_results.json)
and [3×2pt baseline scores](w0wa_accuracy/3x2pt/base_broad_results.json)
retain every distance. Raising the shear cutoff changes none of the 50
saved broad distances. Disabling the 3×2pt early exit lowers 48 of the
50 broad distances, by at most 0.169, while leaving the number above
0.2 unchanged. Two distances rise, by at most 0.00278. The
[selected and postprocessing records](w0wa_accuracy/3x2pt/results.json)
retain their distances on the same broad points.

The broad failures do not change the focused-point MCMC selection.
Postprocessing uses the higher setting to reweight a finished chain.

On the w0wa timing rows, the selected change adds 5.91% CosmoLike
time for shear and 9.76% for 3×2pt. Its CAMB-time change is below 1%
in both cases. Raising the 3×2pt non-Limber cap to 400 adds 45.7%
CosmoLike time against its first passing candidate, so the cost rule
keeps the cap at 225. All 25 focused points pass in each likelihood.

Both accuracy columns in the first table use the same cross-check
target and full retained-bin covariance. The
[shear scores](w0wa_accuracy/shear/results.json) and
[3×2pt scores](w0wa_accuracy/3x2pt/results.json) retain every focused
distance; the paired timing records retain ten changing points for each
candidate.

![LSST Y1 ΛCDM and w0wa 3×2pt accuracy](w0wa_accuracy/3x2pt/lcdm_w0wa_accuracy.png)

The upper row uses the ΛCDM example 2 points, including its broad and
held draws; the lower row uses the w0wa example 4 points. Circles show
the nonfocused draws at the MCMC setting, and triangles show the focused
draws. Squares in the lower row show the w0wa broad draws at the
postprocessing setting. The dashed line marks $`\Delta\chi^2=0.2`$;
colors saturate at 1. Solid and dashed contours mark the 68% and 95%
two-dimensional Fisher projections for each row's own model. Broad
draws are shown to diagnose tails of the prior; the focused draws set
the MCMC accuracy requirement.

The certified Fisher banks and paired timings are committed inputs. Use
the environment from [Running the tests](#run_tests), then reproduce the
numerical comparisons in this order. Each score command checks the
determinism record for its own probe before evaluating the 25 focused
and 50 broad points.

**Step 1: check shear settings and deterministic repeated evaluations.**

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe shear --preflight
```

**Step 2: score the shear candidate settings and broad prior.**

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe shear --run
```

**Step 3: score the ΛCDM shear setting on the same 50 broad w0wa points.**

```bash
python projects/lsst_y1/tests/data_vector/score_w0wa_broad_baseline.py --probe shear
```

**Step 4: check 3×2pt settings and deterministic repeated evaluations.**

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe 3x2pt --preflight
```

**Step 5: score the 3×2pt candidate settings and broad prior.**

```bash
python projects/lsst_y1/tests/data_vector/test_w0wa_accuracy.py --probe 3x2pt --run
```

**Step 6: score the ΛCDM 3×2pt setting on the same 50 broad w0wa points.**

```bash
python projects/lsst_y1/tests/data_vector/score_w0wa_broad_baseline.py --probe 3x2pt
```

**Step 7: draw the ΛCDM and w0wa scores from the saved records.**

```bash
python projects/lsst_y1/tests/data_vector/plot_lcdm_w0wa_accuracy.py
```

To plot a run in another output directory, pass its `results.json` to
`--w0wa-record` and give `--output` for the figure. The baseline broad
scorer accepts the same `--output` directory. The separate `--retime`
mode refreshes the paired costs; it is not part of the
reproduction order because the scoring run requires the committed
timing record.

### Baryonic feedback checks <a name="baryon_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_baryons):
the accuracy checks (BF) report the $`\Delta\chi^2`$ between the MCMC
and refined settings with each feedback model turned on. The drift
tests (BD) compare the prediction of each feedback model with its frozen
value.

**Step 1:** Compare the accuracy settings for each feedback model.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k TestBaryonAccuracyAdvisory
```

**Step 2:** Check the frozen feedback predictions and the external suppression table.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_matter_power.py \
  -k "TestBaryonDrift or test_emul2_applies_external_baryon_suppression"
```

An accuracy report measures the change under refinement. A drift
failure means that a feedback model gives a prediction different from
its frozen value. The suppression-table check applies an external
suppression table to the nonlinear power. It checks that the linear
power stays the same and that clearing the table restores the original
nonlinear power.

### The photo-z convention checks (`test_photoz_conventions.py`) <a name="photoz_conventions"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_photoz):
the test changes one convention for reading the source and lens
redshift distributions and compares the prediction with the default
using $`\Delta\chi^2`$. The cosmology and nuisance parameters stay
fixed. Restoring the default must recover the original vector bit for
bit in the same process.

| Setting | LSST Y1 default | Alternative tested |
| --- | --- | --- |
| `photoz_interpolation_type` | `0`, cubic spline | `1`, linear |
| `photoz_interpolation_type` | `0`, cubic spline | `2`, monotone Steffen |
| `photoz_zmid_convention` | `0`, left bin edges (`Z_LOW`) | `1`, sample points (`Z_MID`) |

By default, the code reads the z column of the n(z) files as left bin
edges. It therefore places each tabulated value at the center of its bin. The
sample-point alternative places each value at the listed redshift, half
a bin width lower.

The check evaluates the frozen cosmic-shear fiducial under the default,
each alternative and the default again.

| Convention | Result |
| --- | --- |
| default | $`\chi^2 = 6.8\times10^{-3}`$, the [frozen reference](../frozen/reference_chi2.json) |
| linear | $`\Delta\chi^2 = 6.57\times10^{-4}`$ |
| Steffen | $`\Delta\chi^2 = 1.66\times10^{-5}`$ |
| Z_MID | $`\Delta\chi^2 = 2.6`$ |

[Saved measured values](figures/photoz_conventions_example1.json)

Both interpolation changes are far below the statistical precision of
the survey. The half-bin shift of the z-column reading is the only
convention change that matters at this precision.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the convention and restoration assertions.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_photoz_conventions.py::TestPhotozConventions::test_photoz_conventions
```

**Step 2 (optional):** Regenerate both figures in a new output
directory, which keeps the published images intact.

```bash
python projects/lsst_y1/tests/data_vector/generate_photoz_convention_figure.py \
  --output-dir /tmp/lsst_photoz
```

The command builds four NLA cosmic-shear models at the same frozen
fiducial: the default cubic spline with left bin edges, the sample-point
(`Z_MID`) reading, linear interpolation and Steffen interpolation. Each
panel compares one pair of source bins with the default prediction.

The command writes
`/tmp/lsst_photoz/photoz_zmid_dxi.png` and
`/tmp/lsst_photoz/photoz_interp_dxi.png`. Without `--output-dir`, it
overwrites the two PNGs next to the script in `tests/data_vector/`.
The command does not save the prediction vectors. Each figure run
therefore evaluates the models again.

![The Z_LOW vs Z_MID reading of the n(z) z column](photoz_zmid_dxi.png)

![Linear and Steffen n(z) interpolation vs cubic spline](photoz_interp_dxi.png)

#### Redshift-table state (`test_nz_cache_roundtrip.py`) <a name="nz_cache_roundtrip"></a>

Run the synthetic histogram checks without CAMB:

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nz_cache_roundtrip.py
```

Each test name gives the reading convention, reconstruction or
interpolation under test. Changing a choice must update both the
sampled curves and their bin means. Restoring it must recover the
original values bit for bit. Each pass line names the restored
convention or interpolation. The next command runs only the
histogram-plus-Akima reconstruction on uniform and irregular redshift
bins:

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nz_cache_roundtrip.py::test_histogram_reader_refinement
```

Its six cases compare 2,001 evaluation points. Each pass line
gives the bin spacing and the preparation factor. A finer lookup table
must agree within relative and absolute tolerances of
$`2\times10^{-13}`$. Going from one OpenMP thread to the configured
thread count must give exactly equal arrays.

### The non-Limber checks <a name="nonlimber_checks"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_nonlimber):
the test keeps the cosmology, nuisance parameters and CAMB spectra
fixed. It changes one projection and measures $`\Delta\chi^2`$ on the
data rows that the mask keeps, with the full covariance. Only the
selected probe may change, and restoring the default must recover the
original prediction bit for bit.

The Limber approximation replaces the exact line-of-sight projection of
the three-dimensional power spectrum with the power at the single
wavenumber $`k=(\ell+1/2)/\chi`$, where $`\chi`$ is the comoving
distance. It is accurate at high multipoles $`\ell`$ and for broad
redshift kernels.

For either switch, `1` uses Limber at every multipole. `0` uses the
non-Limber calculation below the multipole cap `lmax_nonlimber`. There,
CosmoLike projects the linear power with spherical Bessel functions. It
adds the remaining nonlinear correction in Limber. This is the FKEM
method.

| Observable | Setting | LSST Y1 default |
| --- | --- | --- |
| Galaxy–galaxy lensing | `adopt_limber_gs` | `0` |
| Galaxy clustering | `adopt_limber_gg` | `0` |
| FKEM cap | `lmax_nonlimber` | `225` |
| Clustering engine | `nonlimber_lowrank_gg` | `0` (FKEM) |
| Radial grid boost | `nonlimber_accuracyboost` | `1` |
| Radial grid end (redshift) | `nonlimber_zmax` | `4.5` |

Both switches are `0` in this project, because the Limber errors
measured below are far above the $`\Delta\chi^2 < 0.2`$ target. At the
frozen 3×2pt fiducial, replacing FKEM with Limber at every multipole,
for one probe at a time, gives these prediction distances:

- Galaxy–galaxy lensing: $`\Delta\chi^2=1.886`$, which the test
  compares with its stored target of 1.888 within 5%. The largest single
  lens-source blocks are (0,0), (1,1), (3,3), (3,2) and (2,2), with
  distances 0.67, 0.66, 0.43, 0.39 and 0.38. In overlapping bins,
  intrinsic alignments couple the source shapes to the lens density.
- Galaxy clustering: $`\Delta\chi^2=144.12`$, which the test compares
  with its stored target of 148.97 within 5%. Changed one at a time,
  lens bins 0 through 4 give distances of 4.1, 16, 27, 47 and 54.

Read the total before inspecting the bin contributions, which omit the
cross terms between bins.
[Saved per-block measurements](figures/nonlimber_projection_contributions_example2.json)


Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the projection comparisons.

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGG \
  projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberGGL
```

**Low-rank clustering.** The low-rank SVD engine computes the
non-Limber clustering projection from a singular-value decomposition
truncated at a chosen rank. The test switches the frozen 3×2pt NLA
point from FKEM (cap 225) to rank-5 SVD (clustering cap 200), then
back to FKEM:

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nonlimber.py::TestNonLimberLowrankGG::test_nonlimber_lowrank_gg
```

The printed `delta^T C^-1 delta` line gives the difference between the
engines: $`1.9\times10^{-3}`$ at integration level 0. To pass, this
value must agree with the project reference within 10%, only clustering
entries may change, and switching back must recover the FKEM vector bit
for bit.
[Measurements at level 0](figures/nonlimber_stencil_level0.json) ·
[Level-3 settings](figures/nonlimber_engine_fiducial.json) ·
[Level-3 vectors and precision](figures/nonlimber_engine_fiducial.npz)

**Does the clustering-engine difference persist with quadratic galaxy bias?**
This study frees the quadratic bias $`b_2`$ independently in the five
lens bins, with $`-3<b_2<3`$, and keeps the linear-bias priors and
amplitude cuts. At integration level 0, it compares FKEM with SVD ranks
5 and 16, all with cap 250 and both early exits off. The MCMC setting
is cap 225.

All 32 sampled ΛCDM cosmology and nuisance parameters vary together,
at 25 broad draws and at 25 draws inside a joint 95% Fisher ellipsoid.
The Fisher matrix approximates the local curvature of the likelihood
around a fiducial with nonzero bias in every bin. Its derivatives use
native boost 2 and integration level 4. Only clustering changes, and
the distance uses the full survey precision.

![Clustering-engine distances for five independent quadratic biases](figures/nonlimber_bias250/bias_comparison.png)

In the figure, circles mark broad draws and diamonds mark focused
draws. The color gives the FKEM–rank-16 $`\Delta\chi^2`$. Solid and
dashed curves show the 68% and 95% regions, with the priors applied and
the other parameters marginalized.

Both FKEM–SVD comparisons gave $`\Delta\chi^2<0.2`$ at all 25 focused
points (maximum 0.0024) and at 24 of 25 broad points (maximum 0.26).
The largest rank-5–rank-16 distance was $`7.7\times10^{-4}`$. Doubling
the radial sampling at the worst broad point left the engine difference
at Δχ² = 0.25. Agreement between the engines measures their
consistency, not their absolute accuracy.
[Point coordinates](figures/nonlimber_bias250/bias_points.npz) ·
[Engine distances](figures/nonlimber_bias250/bias_comparison.json) ·
[Radial refinement](figures/nonlimber_bias250/radial_comparison.json)

<details><summary>Reproduce the engine comparison</summary>

Use the [activated Cocoa directory](#run_tests).

**Step 1:** Check the model and the priors, with output to a new directory.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study preflight --output /tmp/lsst_bias250
```

**Step 2:** Check the five quadratic-bias derivatives.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study steps --output /tmp/lsst_bias250
```

**Step 3:** Build the local Fisher matrix.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study fisher --output /tmp/lsst_bias250
```

**Step 4:** Draw the broad and focused points.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study points --output /tmp/lsst_bias250
```

**Step 5:** Draw the bounded, marginalized Fisher contours for the plot.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study contours --output /tmp/lsst_bias250
```

**Step 6:** Compare the engines on those same rows.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study compare --output /tmp/lsst_bias250
```

**Step 7:** Optionally double radial sampling at the two worst points.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study radial --output /tmp/lsst_bias250
```

**Step 8:** Redraw the point comparison from the saved scores without model evaluations.

```bash
python projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  --bias-study redraw-comparison --output /tmp/lsst_bias250
```

</details>

**Radial endpoint.** This check tests that moving the maximum redshift
of the non-Limber radial grid changes the radial range and not the
number of nodes:

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_nonlimber_endpoint.py::TestNonLimberEndpoint
```

The project sets $`z_{\max}=4.5`$; a native reset sets 4.0. The test
changes the endpoint in a running process. It compares each prediction
with one from a new process, for both alignment models and both
clustering engines. Endpoints must be finite and at least 4.0: each
invalid value must make the native code exit with an error and print
`must be finite and >= 4.0`. The notebook wrapper rejects invalid
values itself before applying the change.

### The sector-ladder cache check <a name="cache_ladder"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_cache_ladder):
CosmoLike keeps the tables computed for each group of parameters (a
"sector"). It rebuilds a table only when its group changes. The test
walks a "sector ladder" in one process. A sector ladder is a sequence of
parameter changes with three steps in each sector (cosmology, intrinsic
alignment, source photo-z shifts, lens photo-z shifts and shear
calibration). Each step must change the prediction.

A second model walks the ladder in reverse order and must reach the
same final vector bit for bit. After a step that changes every sector
at once, a return to the final point must reproduce the stored vector
and $`\chi^2`$.

Each shear-calibration step must rescale the prediction by the factor
$`(1+m_i)(1+m_j)`$, with a relative error of at most $`10^{-12}`$.
Here $`m_i`$ and $`m_j`$ are the multiplicative shear calibrations of
source bins $`i`$ and $`j`$. Setting the parameters to the values they
already have must keep the vector the same bit for bit.

| 3×2pt model | Configuration |
| --- | --- |
| NLA | frozen `example2` (`EXAMPLE_EVALUATE2.yaml`) |
| TATT | frozen `example2` with the TATT point |

The TATT ladder starts from nonzero tidal amplitudes. Its steps
therefore also test the FAST-PT tables, which NLA does not use.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the cache checks.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_cache_consistency.py \
  -k "TestCacheConsistency"
```

To run only the NLA case, use this alternative:

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_cache_consistency.py::TestCacheConsistency::test_cache_consistency_nla
```

### Setting sequences <a name="setting_sequences"></a>

[Mechanism](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_sequences):
the test changes settings in an initialized likelihood, as a notebook
does between evaluations. It compares the prediction bit for bit with
a new process that saw only the final settings. Some changes would
break the loaded data layout. For those, the test checks that the
native code refuses the change with a message that names the required
reinitialization.

The sequences start from the cosmic-shear example (five source bins)
and the 3×2pt example (five lens bins), with NLA and with TATT. They
change the number of redshift bins, the intrinsic alignment, the galaxy
bias, the choice of linear or nonlinear power and the `antilles-2`
baryonic-feedback scenario. They also rebuild the cosmic-shear model
and check that a second model in the same process starts from its own
settings.

Use the activated Cocoa directory and the thread settings in
[Running the tests](#run_tests).

**Step 1:** Run the setting sequences.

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

To list the exact pytest node IDs that can be selected, without evaluating a model:

```bash
python -m pytest --collect-only -q -o addopts='' \
  projects/lsst_y1/tests/data_vector/test_cache_consistency.py
```

The empty `addopts` turns off the default verbose options of the
project for this listing. To run one test, copy a printed
`file::class::method` after `pytest -s -v`, with the project path shown
above.

**Native table ownership.** Run the eight transitions, each in its own
worker process, for loaded survey data, angular bins, baryon principal
components and FAST-PT tables:

```bash
python -m pytest -s -v \
  projects/lsst_y1/tests/data_vector/test_cache_transitions.py::test_native_cache_transition
```

Each case name is printed in brackets. Valid round trips must exit
with status zero. Wrong bin edges, missing baryon components and
out-of-date FAST-PT tables must exit with status 1 and print the
message for that case. The pass line says which outcome the test checked.

### The non-Limber early-exit tolerance checks <a name="nonlimber_tolerance"></a>

The non-Limber clustering and galaxy–galaxy lensing engines compare
their result with Limber after each block of 16 multipoles. Once a bin
or bin pair agrees within its tolerance, the remaining blocks use
Limber. This is the early exit. A parameter change can move this switch
by one block and put a step into a Fisher derivative.

The ΛCDM 3×2pt example pins cap 225 and both early-exit tolerances
at 0.0001. The w0wa 3×2pt example inherits cap 225 and both
tolerances at zero from the likelihood class, as selected by the
[focused w0wa check](#lcdm_w0wa_accuracy). Fisher derivatives also
use cap 225 with both exits off. At native boosts above one, the
code divides each nonzero tolerance by $`1+2(\mathrm{boost}-1)`$.
Compare tolerances across configurations with this factor in mind.
Fourier data vectors always compute their full multipole range.

The tolerance test uses the [3×2pt CPL benchmark](../fisher_reference/3x2pt/benchmark.yaml)
at the MCMC grid resolution. It varies the physical $`w_0`$, $`w_a`$
and the bias of the highest lens bin around $`w_0=-0.9`$, $`w_a=0`$.
For each parameter, it evaluates a five-point stencil (the five
parameter values of a finite-difference derivative) and takes the
fourth difference of the five predictions. This fourth difference
responds both to an early-exit switch inside the stencil and to smooth
fourth-order curvature.

At integration level 0, with both exits off and cap 225, the FKEM
fourth-difference norm divided by $`\sqrt{70}`$ was
$`5.9\times10^{-4}`$ for $`w_0`$ and $`1.5\times10^{-3}`$ for $`w_a`$.
Both passed the absolute bound of 0.002.

At cap 200, rank-five SVD gave $`6.9\times10^{-4}`$ for $`w_0`$, about
8% above the FKEM value $`6.4\times10^{-4}`$. The check allows the SVD
norm to exceed FKEM by 15% plus $`10^{-6}`$ at the same cap. At cap 150,
both $`w_0`$ norms round to $`6.4\times10^{-4}`$. All three tested
parameters passed at both caps. Restoring the default FKEM settings
reproduced the original vector bit for bit.
[Per-coordinate measurements, controls, command and hashes](figures/nonlimber_stencil_level0.json)
The forecast has its own [derivative-convergence check](#fom_noise_model).

At fixed integration level 3, the comparison at the 50 points against
cap 400 with both exits off gave these maximum distances:

- ΛCDM example cap and tolerances: Δχ² = 0.097;
- cap 225 with both exits off: Δχ² = 0.053;
- both tolerances loosened to 0.0005: Δχ² = 0.24, above the 0.2 target.
[Per-setting comparison](nonlimber_settings_scan.txt)

A separate calculation refines the integration and the cap together,
with level 7, cap 400 and both exits off as its reference. Against this
reference, level 3 with cap 225 and both exits at 0.0001 gave a maximum
of 0.097 over the same 50 points. It gave 0.17 over the three boundary
points. Raising only the integration level, at cap 225 with the same
exits, gave maxima of $`5.4\times10^{-4}`$ and 0.0032 for the two
point sets. [Per-point joint and separate differences](nonlimber_cap_reference.json)

The three boundary points lie near $`\Omega_m=0.475`$ and test whether
the finite cap of the reference changes the conclusion. At the most
sensitive point ($`n_s=1.0399`$), the level-3 prediction gave
Δχ² = 0.17 against cap 400, 0.16 against cap 500 and 0.17 against cap
600. These values use the default radial sampling. Doubling the radial
sampling at cap 600 raised the distance to **0.19**: galaxy–galaxy
lensing contributed 0.18, clustering 0.030 and their signed cross term −0.018.

The references at higher caps do not move in one direction, and this
point lies close to the 0.2 limit. The saved record keeps the two most
sensitive sampled points and all three boundary points with their exact
settings.
[Higher-cap checks](nonlimber_cap_reference.json) · [Scored vectors and precision](nonlimber_cap_reference.npz)

Use Bash in the main `Cocoa/` directory with Cocoa activated.

**Step 1:** Set five OpenMP threads per MPI process and one BLAS thread.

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

**Step 2:** Reproduce the cap and tolerance comparison at the 50
points. It passes on the $`\Delta\chi^2`$ of the MCMC setting against
cap 400. The output also lists the timing of every measured setting.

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

**Step 3:** Test the native setters, the bit-for-bit restoration and
the five-point derivative statistic (the fourth-difference norm) for
$`w_0`$, $`w_a`$ and `LSST_B1_5`, with FKEM and rank-five SVD.

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_nonlimber.py \
  -k TestNonLimberTolerance
```

## Hybrid-emulator accuracy test <a name="hybrid-emulator-accuracy-test"></a>

**Mechanism.** [The driver](../compare_emulator_camb.py) compares a pure
EMUL2 prediction with a CAMB prediction at 25 broad and 25 focused
points per probe. Each point sets the cosmology and the nuisance
parameters together. Both predictions use the same $`H_0`$, HMCode2020
prescription, mask and survey precision. EMUL2 computes its own
distances, matter power, sound horizon and $`\sigma_8`$. The selected
likelihoods use the total matter power. Differences come from the
emulated physics, the wavenumber range and the extrapolation beyond
it.

<!-- hybrid-emulator figure -->
### Analysis and emulator bounds <a name="emulator_training_range"></a>

Each comparison keeps only points that satisfy the sampled priors, the
analysis limits below and the emulator support cuts (the parameter
range in which the emulators were trained). Saved points and plots
keep the ranges recorded when they were made.

| Parameter | Range |
| --- | --- |
| Total matter density | 0.2 < Ωm < 0.475 |
| Scalar spectral index | 0.89 ≤ nₛ ≤ 1.04, within the example prior |
| Primordial amplitude | 1 < 10⁹ Aₛ ≤ 3.5 |
| Hubble constant | H₀ < 85 km/s/Mpc |
| Present dark-energy equation of state in CPL | w₀ > −2 |
| Early-time dark-energy equation of state | w₀ + wₐ < −0.4 |
| Physical baryon density | Ωb (H₀ / 100)² < 0.035 |

Both benchmarks also include the support caps of the EMUL2 examples.
The test adds them to the same box of allowed values:

    emulator_ns_cap:     ns <= 1.0625
    emulator_w_cap:      w0 >= -1.35
    emulator_w0pwa_cap:  w0 + wa <= -0.7

So the Fisher matrix, its bounded samples, the contours and the focused
points stay inside the emulator range. The other sampled parameters
keep the project priors. The test refuses a supplied point table with a
row outside the box, caps included. The test lists rows outside the
other EMUL2 support cuts, or with CAMB $`\sigma_8`$ outside
$`[0.6, 1.0]`$, as unscored. A supplied row keeps its coordinates and
status. Users can check new draws for a calibration against these
limits before they save the sample.

### Saved comparison figures <a name="emulator_figures"></a>

In the figures, open symbols show broad draws and filled symbols show
focused draws. Solid and dashed curves show the 68% and 95% Fisher
regions, with the nuisance parameters marginalized.

Both benchmarks use one massive neutrino with total mass 0.06 eV and the
ΛCDM example CAMB settings (1.05/10/10). The native settings are level 0, unit
local multipliers, cap 225 and early-exit tolerances 0.0001. All 100 pairs of predictions
at matched coordinates were finite and inside the support cuts. Each
table row contains 25 draws.

| Probe and draws | Median Δχ² | Maximum Δχ² | Draws with Δχ² < 0.2 | Draws with Δχ² < 1 |
| --- | ---: | ---: | ---: | ---: |
| Shear, broad | 0.19 | 7.5 | 13 | 21 |
| Shear, focused | 0.020 | 0.32 | 24 | 25 |
| 3×2pt, broad | 0.55 | 3.8 | 2 | 15 |
| 3×2pt, focused | 0.067 | 0.24 | 23 | 25 |

For both probes, the largest focused distances exceed 0.2. These are
differences between EMUL2 and CAMB at the same MCMC settings. The
native check, by contrast, changes only the integration settings.
[Prediction distances, table hashes and figure inputs](figures/emulator_precision.json)

**Cosmic shear**

![LSST Y1 cosmic-shear EMUL2 prediction distances](figures/emulator_precision.png)

**Full 3×2pt**

![LSST Y1 3×2pt EMUL2 prediction distances](figures/emulator_precision_3x2pt.png)

<!-- end hybrid-emulator figure -->

### Benchmarks and the physics guard <a name="emulator_benchmarks"></a>

E5 is the pytest version of this comparison, in `test_emul2.py`. It
reads the saved `benchmark.yaml` for [cosmic shear](../fisher_reference/)
or [full 3×2pt](../fisher_reference/3x2pt/). The benchmark fixes the
likelihood, the data selection, the sampled parameters, the fiducial
and the MCMC numerical settings.

**Physics guard.** Each benchmark contains the CAMB block of its
example: plain `mead2020` with `nnu: 3.046` and
`standard_neutrino_neff: 3.046`. Before building any model, E5, the
[FoM screen](#fom-convergence) and the
[regeneration](#fisher_reference_regeneration) refuse a benchmark whose
CAMB block is different. E5 also refuses a saved reference, or a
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
one valid pair. It saves both vectors and reports the points above the
threshold.

[Shear broad draws](../fisher_reference/prior_25_joint.txt) ·
[Shear focused draws](../fisher_reference/focused_25_joint.txt) ·
[3×2pt broad draws](../fisher_reference/3x2pt/prior_25_joint.txt) ·
[3×2pt focused draws](../fisher_reference/3x2pt/focused_25_joint.txt)

To check the inputs before a comparison, run the YAML, provider and point-table checks:

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_emul2.py \
  -k 'TestEmul2YamlsUseOnlyEmulators or test_emul2_runtime_providers or TestBenchmarkTables'
```

The runtime check prints each YAML, the Cobaya theory block that
provides each quantity, a positive $`\sigma_8(0)`$ and the OpenMP
thread counts. Both evaluations must use the configured threads. A
provider failure names the theory connection to inspect; a table
failure names an invalid coordinate or sample count.

### Running the comparison <a name="emulator_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated. By
default, the comparison uses the installed emulator weights. To test
other weights, set `EMULATOR_CODE_DIR` and `EMULATOR_DATA_DIR`. That
checkout must contain `emulmps/w0wa_mead2020/emulator_mead2020.keras`
and its `metadata.joblib`.

Use the four OpenMP threads and single BLAS thread from
[Running the tests](#run_tests). Choose one of these commands:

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

- `--probe 3x2pt`: run the full 3×2pt comparison. In the serial
  command, also change the output directory from `emulator_check/shear`
  to `emulator_check/3x2pt`.
- `--advisory`: remove it to enforce the threshold $`\Delta\chi^2 < 1`$.
- `--limit`: set another threshold.
- `--models` and `--seed`: draw a custom set of points.

The plot shows the saved 68% and 95% bounded Fisher contours, with the
nuisance parameters marginalized. The saved reference records the
Fisher matrix, priors, fiducial and data selection.

- `--fisher-reference`: select another saved reference directory.
- `--no-fisher`: show only the comparison points.

### Plot a saved comparison <a name="emulator_plot"></a>

Redraw the serial run above from its saved points, distances and contours:

```bash
python projects/lsst_y1/tests/compare_emulator_camb.py --plot-only projects/lsst_y1/chains/emulator_check/shear
```

### Regenerating the saved reference <a name="fisher_reference_regeneration"></a>

`check_fom_convergence.py --save-fisher-contours` prepares the contour
calibration of one benchmark. It runs the [quick FoM screen](#fom-convergence)
and draws bounded Fisher samples. With the standard number of samples,
it writes new `prior_25_joint.txt` and `focused_25_joint.txt` tables,
with every coordinate named, to the output directory. The E5 tables in
the repository keep the point selection recorded in each probe's
`joint_points.json`. E5 reads these rows directly.

`reference.json` records the physics of the run and how the run drew
both tables. The calibration does not accept `--ladder`. It generates
its own tables.

Use the activated `Cocoa/` directory and the thread settings of
[FoM convergence](#fom-convergence). The commands below use the macOS
launcher. On Linux, use the `mpirun` options of that section.

**Step 1:** Compute a candidate reference for one probe.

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
It does not change `tests/fisher_reference/`.

**Step 2:** Before installing the contour files, check the candidate
calibration against the physics, data selection and priors of the
probe. Keep the saved joint comparison points and their provenance
records as they are.

## FoM convergence <a name="fom-convergence"></a>

**Result: which setting Fisher forecasts use.** Every Fisher forecast
of this project uses the row in bold of the
[ladder below](#fom_ladder_results). The ladder is a sequence of
increasingly accurate settings, one per table row, starting from the
ΛCDM example settings. The bold row gives:

| Control | ΛCDM examples (MCMC) | Fisher |
| --- | ---: | ---: |
| CosmoLike `accuracyboost` | 1 | 2 |
| CosmoLike `integration_accuracy` | 0 | 4 |
| CosmoLike `nonlimber_accuracyboost` | 1 | 1 |
| CAMB `AccuracyBoost` | 1.05 | 2 |
| CAMB `k_per_logint` | 10 | 50 |
| Non-Limber early exit (`nonlimber_tolerance_gg`, `_gs`) | 0.0001, 0.0001 | off (0, 0) |

**How it differs from the examples.** The Fisher setting raises the
CosmoLike and CAMB settings together (CAMB `AccuracyBoost` 1.05 → 2 and
`k_per_logint` 10 → 50). It also turns the non-Limber early exit off
for every derivative: a switch multipole that moves with the parameters
puts steps into the finite-difference derivatives
([non-Limber early-exit checks](#nonlimber_tolerance)).

The first row of the ladder, the full Fisher baseline, uses the MCMC
settings for CosmoLike and CAMB. Every derivative turns both early
exits off and keeps the non-Limber cap at 225. All local
multipliers stay at 1. The native multipole tables extend to 50,000 for
cosmic shear and 65,000 for 3×2pt. CAMB requests a maximum transfer
wavenumber of 10 Mpc⁻¹ in every row; the effective limits are 10, 10,
15 and 20 Mpc⁻¹, in table order.
[FoM driver](../check_fom_convergence.py) ·
[Non-Limber checks](#nonlimber_tolerance)

### FoM changes along the ladder <a name="fom_ladder_results"></a>

Each probe checks three parameter pairs separately, with a 1%
tolerance: $`(w_0,w_a)`$ and $`(A_s,\Omega_{\rm m})`$ with dark energy
free, and $`(A_s,\Omega_{\rm m})`$ with dark energy fixed to ΛCDM. The
ΛCDM case removes the dark-energy rows and columns before inverting the
Fisher matrix.

The CAMB column gives `AccuracyBoost` / `k_per_logint`. The last two
columns give the largest absolute estimated FoM change relative to the
previous row, over the three parameter pairs.

| Native global boost | Integration level | CAMB | Shear, largest FoM change | 3×2pt, largest FoM change |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 1.05/10 | — | — |
| **2** | **4** | **2/50** | **8.7×10⁻³%** | **0.045%** |
| 3 | 5 | 3/75 | 3.1×10⁻³% | 3.5×10⁻³% |
| 4 | 6 | 4/100 | 4.5×10⁻⁴% | 2.0×10⁻⁴% |

Both probes select **native boost 2, integration level 4** for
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
implementation. The largest
full-covariance distances were then Δχ² = 2.3×10⁻⁷ for cosmic shear and
2.4×10⁻⁷ for 3×2pt. Both notebook wrappers restored the MCMC level-0
predictions bit for bit. The E5 bounded contours use a separate
calibration.
[Forecast settings and per-target results](../fisher_reference/forecast_accuracy.json)

The forecast samples $`(w_0,w_0+w_a)`$, and the notebooks use
$`(w_0,w_a)`$. This change of coordinates keeps the ellipse area, but
the derivative stencils point in different directions in the two
coordinate systems.

### What the FoM measures <a name="fom_definition"></a>

The figure of merit (FoM) measures how tightly the forecast constrains
a chosen pair of parameters while the nuisance parameters
vary. It is the inverse area scale
$`1/\sqrt{\det C_{\mathrm{pair}}}`$. Here $`C_{\mathrm{pair}}`$ is the
$`2\times2`$ block of the inverse Fisher matrix for that pair, with
nuisance parameters marginalized in the Gaussian approximation. Each
run reports three targets from the same Fisher matrix:

| Target | Pair | Other dark-energy parameters |
| --- | --- | --- |
| CPL | $`(w_0, w_a)`$ | none |
| amplitude, CPL | $`(10^9 A_s, \Omega_m)`$ | $`w_0, w_a`$ marginalized |
| amplitude, ΛCDM | $`(10^9 A_s, \Omega_m)`$ | $`w_0=-1`$, $`w_a=0`$ fixed |

The sampled pair $`(w_0, w_0+w_a)`$ has the same ellipse area as
$`(w_0, w_a)`$. The ΛCDM target fixes the dark-energy pair at the
fiducial, so it needs a fiducial with $`w_0=-1`$, $`w_a=0`$. The
standard forecast runs at the Evaluate fiducial and removes the
dark-energy rows and columns before inverting the Fisher matrix. The E5
contour calibration uses its own fiducial, $`w_0=-0.9`$, $`w_a=0`$,
and reports only the first two targets.

Gaussian priors add their curvature to the Fisher matrix. Prior
bounds limit where the stencil points can go.

**Mechanism.** The test computes every derivative at the baseline
settings, with a five-point stencil. To estimate the numerical noise, it
takes the fourth difference of the five predictions of each derivative.
By default, the step is 2.5% of the fiducial value when that value is
nonzero, and one tenth of the proposal width when it is zero. Both
benchmarks use an absolute step of $`2\times10^{-4}`$ for the photo-z
shift of source bin 5, `LSST_DZ_S5`. All steps fit inside the priors.

### Why one full Fisher calculation is enough <a name="fom_noise_model"></a>

Numerical noise in a data-vector derivative can look like extra
information and make a forecast too tight. Let $`D`$ contain the derivatives of the
predicted data vector with respect to all cosmological and nuisance
parameters. With data covariance $`C`$ and Gaussian-prior precision $`P`$,
the baseline calculation gives $`F_0=D^{\mathrm{T}}C^{-1}D+P`$,
$`S=F_0^{-1}`$ and $`\mathrm{FoM}=[\det S_{ww}]^{-1/2}`$. Here $`w`$
denotes the dark-energy pair. Taking its 2×2 block from the **full
inverse** $`S`$ includes the marginalization over the other parameters.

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
the ratio shows convergence within this noise model. It does not
constrain smooth shifts or errors in the columns that the test did not
refine.

**Check the Fisher arithmetic without CAMB.** This test uses synthetic
matrices and data vectors:

```bash
python -m pytest -s -v projects/lsst_y1/tests/data_vector/test_fisher_noise.py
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

### Quick screen <a name="fom_quick_screen"></a>

The quick screen runs the default short global ladder for both probes.
The radial boost (`nonlimber_accuracyboost`) stays fixed. The three
targets use the same full baseline Fisher matrix. Standard forecasts
vary dark energy at the Evaluate fiducial $`(w_0,w_a)=(-1,0)`$. The E5
contour calibration uses its own fiducial $`(w_0,w_a)=(-0.9,0)`$ and
reports the two targets with dark energy varied.

### Running the FoM checks <a name="fom_running"></a>

Use Bash in the main `Cocoa/` directory with Cocoa activated.

**Step 1:** Set four OpenMP threads and one BLAS thread per rank.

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

**Step 2:** Reproduce the shear forecast at the Evaluate fiducial.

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

**Step 3:** Reproduce the 3×2pt forecast with the same short global ladder.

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

## Appendix <a name="appendix"></a>

## :interrobang: FAQ: What does this project's snapshot hold? <a name="frozen_copy"></a>

[The shared checks](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)
describe how the snapshot is protected. Each `frozen_config_*.py`
stores a complete resolved Cobaya configuration and its evaluation
point. The YAML copies let users compare the snapshot with the live
examples.

| Saved files under `frozen/` | Purpose |
| --- | --- |
| `frozen_config_example1.py`, `frozen_config_example2.py`, `frozen_config_example2_2x2pt.py` | Cosmic shear, 3×2pt and 2×2pt regressions |
| `frozen_config_emul2_example1.py`, `frozen_config_emul2_example2.py` | Hybrid-emulator shear and 3×2pt regressions |
| `data/` | Observed vectors, covariance, redshift distributions, masks and generated TATT and feedback vectors |
| `reference_chi2.json` | Reference fit χ² by model and variant |
| `nmodels_example2.npz`, `nmodels_focused_example2.npz` | Refined vectors and precision for [50 prior and 25 focused points](#nmodels_check) |
| `EXAMPLE_EVALUATE{1,2}.yaml`, `EXAMPLE_EMUL2_EVALUATE{1,2}.yaml` | Copies of the four example YAMLs |

All TATT variants evaluate against `frozen/data/tatt_lsst_y1.dataset`,
a synthetic data vector generated when the snapshot was made
([why](https://github.com/CosmoLike/cocoa-cosmolike-core/blob/main/README.md#dv_frozen)).

## :interrobang: FAQ: How can maintainers refresh the snapshot? <a name="refreeze"></a>

A deliberate change of the data vectors, n(z), covariance, examples or
likelihood defaults requires a new snapshot. The `_meta` block of
`frozen/reference_chi2.json` records when the references were
generated.

From the [activated Cocoa directory](#run_tests):

**Step 1:** Rebuild the snapshot.

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --overwrite

The command deletes `frozen/` and rebuilds it from the project files.
It prints one reference $`\chi^2`$ per configuration and variant (ten
values) and rewrites the manifest. It does not write the
baryonic-feedback vectors of `test_matter_power.py`. It keeps the
stored vectors of the [N-random-models check](#nmodels_check). Regenerate the [two reference
archives](#nmodels_running) when their refined settings or input coordinates change. E5 reads its benchmark and joint point tables
from the separate `tests/fisher_reference/` directories.

**Step 2:** Write the baryonic-feedback vectors.

    python ./projects/lsst_y1/tests/generate_frozen_reference.py --baryons

The command evaluates each feedback model once, writes its vector and
dataset file under `frozen/data/`, and updates the checksums in the
manifest. Review the printed $`\chi^2`$ values of both steps before
you commit them. They become the references of the tests.
