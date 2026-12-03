# Tests

The LSST Y1 tests and optional studies are organized as follows.

- [Data-vector and likelihood checks](data_vector/README.md) cover the project
  predictions, frozen inputs and numerical diagnostics.
- [Covariance checks](covariance/README.md) cover forecast assembly and its
  documented component checks. Covariance generation must be compiled.
- <a name="optional_studies"></a>[Optional studies](studies/README.md#optional_studies)
  compare n(z) reconstructions and numerical accuracy, with plots and
  $\Delta\chi^2$ results. Run them separately from the routine tests.

```mermaid
flowchart TB
  A["tests/README.md: run both sectors"] --> B["data_vector/README.md"]
  A --> C["covariance/README.md"]
  B --> D["frozen/ + manifest_sha256.json: pinned inputs"]
  D --> E["Asserted checks: Δχ² drift, race conditions, caches"]
  D --> F["Advisory reports: accuracy, HMCode2020 vs EE2, emulators"]
  C --> G["Covariance build enabled"]
  G --> H["Covariance checks: algebra, quadrature, production"]
```

The regression checks compare predictions with the saved inputs and
results in `frozen/`. Accuracy scans also read explicitly saved parameter
tables; the hybrid-example checks read the production YAMLs. The
data-vector guide identifies the inputs and pass condition of each check.

Regression failures identify changed predictions, thread-dependent
results or stale cached calculations. Numerical-accuracy checks measure
the prediction distance $\Delta\chi^2$ against a more precise calculation.
The HMCode2020 versus EuclidEmulator2 and hybrid-emulator comparisons
report model differences as advisory measurements.

The setting-sequence tests (`data_vector/test_cache_consistency.py::TestSettingSequences`)
change cosmolike settings in one process, as a notebook does between
evaluations, and compare every result bit for bit with a separate
process that saw only the final settings. A change the loaded data
layout cannot follow must stop with a clear message instead of
returning numbers computed from the earlier settings.

The covariance sector does not read `frozen/`; it builds its own small
inputs and needs the covariance build.

# Table of contents

1. [Running the tests](#running_tests)
2. [Checking the hybrid examples](#hybrid_example_checks)
3. [Slower numerical checks](#slower_checks)

## Running the tests <a name="running_tests"></a>

We assume Cocoa and this project are installed, the Cocoa Conda environment
is active, the shell is Bash, and the current folder is `cocoa/Cocoa/`.

Run the sectors in separate Python invocations: they initialize different
compiled-library state. Running one project at a time also avoids importing
another project's same-named test helpers.

**Step :one:**: activate Cocoa.

```bash
source start_cocoa.sh
```

**Step :two:**: run the data-vector sector.

```bash
python -m pytest ./projects/lsst_y1/tests/data_vector
```

**Step :three:**: enable covariance generation.

```bash
unset IGNORE_COSMOLIKE_LSST_Y1_COVARIANCE
```

**Step :four:**: compile the project.

```bash
source ./projects/lsst_y1/scripts/compile_lsst_y1.sh
```

**Step :five:**: run the covariance sector.

```bash
python -m pytest ./projects/lsst_y1/tests/covariance
```

The project must be enabled in `set_installation_options.sh` before
activation. A covariance skip in a deliberately disabled build is expected;
it is not a successful covariance check. Read the sector guide to distinguish
asserted regressions from advisory accuracy reports.

Frozen configurations and inputs are protected by `manifest_sha256.json`.
Do not regenerate references to silence an unexplained failure. The sector
guides document the deliberate reference-update procedure and its limits.

## Checking the hybrid examples <a name="hybrid_example_checks"></a>

Use the activated `Cocoa/` directory, as in [Running the tests](#running_tests).

Hybrid examples can be checked without sampling:

**Step :one:**: check configuration 1.

```bash
python ./projects/lsst_y1/min/EXAMPLE_EMUL2_MINIMIZE1.py --check
```

**Step :two:**: check configuration 2.

```bash
python ./projects/lsst_y1/min/EXAMPLE_EMUL2_MINIMIZE2.py --check
```

**Step :three:**: check configuration 3.

```bash
python ./projects/lsst_y1/min/EXAMPLE_EMUL2_MINIMIZE3.py --check
```

The emulator repository tests CMB temperature and polarization spectra against
CAMB using the cropped Planck likelihood.
[Run the CMB spectrum comparison](https://github.com/SBU-COSMOLIKE/emulators_code/blob/main/test/README.md).

## Slower numerical checks <a name="slower_checks"></a>

Two slower numerical checks have their own sections in the data-vector guide:

- [Hybrid-emulator accuracy test](data_vector/README.md#hybrid-emulator-accuracy-test)
  compares EMUL2 and CAMB at 50 broad and 25 focused cosmologies per
  probe. The guide gives the measurements, figures and procedure for
  [regenerating the Fisher references](data_vector/README.md#fisher_reference_regeneration).
- [FoM convergence](data_vector/README.md#fom-convergence)
  explains how the quick screen and radial ladder test finite differences
  with both early exits disabled. The standard forecast varies CPL at
  $w_0=-1,w_a=0$. Its full baseline supports three targets, including
  the amplitude–matter constraint with dark energy fixed.
