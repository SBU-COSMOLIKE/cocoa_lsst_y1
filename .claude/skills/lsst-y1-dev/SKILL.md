---
name: lsst-y1-dev
description: >-
  Use for any work in Cocoa/projects/lsst_y1: likelihoods, yamls, notebooks,
  tests, scripts, READMEs, emulators and FoM checks. LSST Y1 3x2pt forecast —
  the reference project every other Cosmolike project compares against.
---

# LSST Y1 (lsst_y1)

Synthetic LSST Y1 3x2pt forecast in real space: cosmic shear $\xi_\pm$,
galaxy-galaxy lensing $\gamma_t$ and galaxy clustering $w(\theta)$, with five
likelihood combinations over one dataset. The [README](../../../README.md)
gives the reading path through the examples, the Fisher section and the
accuracy appendices.

## lsst_y1 is the reference project

Every other Cosmolike project, and every project review, compares against
lsst_y1: its layout (file by file), its physics choices, its defaults and its
golden numbers. A change here is never local — weigh it against all projects
that copy it, and carry any project-side difference with its reason next to
it. The reference physics choices:

- Growth: D(z) from sqrt(P_lin(z,k)/P_lin(0,k)) at growth_k = 0.05/Mpc
  (`likelihood/_cosmolike_prototype_base.py`).
- EMUL2 cold (CDM+baryon) power from the emulmps `cold_power: eisenstein_hu`
  route (EXAMPLE_EMUL2 theory blocks); EMUL2 never calls CAMB.
- Distances: chi(z) = provider comoving radial distance times h on the shared
  z grid.
- IA_code: 0 (C FAST-PT) is the default; 1 (Python FAST-PT) only for accuracy
  comparisons.
- As_1e9 sampled, sigma8 derived; nuisance parameters prefixed `LSST_`.
- Intersect each analysis prior with 0.89 ≤ n_s ≤ 1.04 and Ω_m < 0.475.
  MCMC3–4 are CAMB + HMCode2020 w0wa examples and use the CAMB parameter
  box. EuclidEmulator2's narrower simulation box applies only to examples
  that use EuclidEmulator2.
- Real-space galaxy clustering and galaxy–galaxy lensing use a non-Limber
  cap of 225. Ordinary predictions use the class-yaml early-exit tolerances,
  0.001 for clustering (gg) and 0.0002 for galaxy–galaxy lensing (gs).
  Every Fisher stencil uses the same cap and disables all active
  non-Limber early exits, including ss when `adopt_limber_ss: 0`.

## Files an agent needs

- likelihood/: `_cosmolike_prototype_base.py` plus five combos
  (`cosmic_shear`, `combo_2x2pt`, `combo_3x2pt`, `combo_xi_gg`,
  `combo_xi_ggl`), each a .py + .yaml pair, with `params_lens.yaml` and
  `params_source.yaml` included via `!defaults`.
- EXAMPLE files at the project root: the `EXAMPLE_EVALUATE*` yamls and
  notebooks, the `EXAMPLE_EMUL_EVALUATE1-4.yaml` data-vector-emulator
  evaluates and the `EXAMPLE_EMUL2_EVALUATE1-3.yaml` hybrid evaluates
  (configuration 3 samples w0waCDM dark energy).
  `EXAMPLE_EVALUATE_COVARIANCE.*` pairs with covariance/. The samplers live
  in subfolders: mcmc/ (`EXAMPLE_MCMC1-4`, the EMUL and EMUL2 MCMC yamls,
  NAUTILUS, EMCEE), min/ (MINIMIZE), prof/ (PROFILE and SCAN) and poly/
  (`EXAMPLE_EMUL_POLY1-2.yaml`).
- interface/: `interface.cpp`, the compiled stub
  `cosmolike_lsst_y1_interface.py` and one wrappers module
  `cosmolike_lsst_y1_notebook_wrappers.py` — never a third wrapper file.
- [tests/README.md](../../../tests/README.md) routes the sectors: data_vector/
  (regressions read `frozen/` plus `manifest_sha256.json`; accuracy scans
  use named parameter tables and hybrid checks read production YAMLs),
  covariance/ (needs the covariance
  build) and the optional studies/. Run sectors in separate Python
  invocations, one project at a time.
- [covariance/README.md](../../../covariance/README.md) and
  `covariance/compute_covariance.py` build the production covariance.

## Shared guidance

- Keep test explanations direct: purpose, settings, result and command.
  Trim about 10% from verbose sections without losing equations or failure
  limits. The data-vector guide explains the progression from selected
  integration settings to fiducial checks and then parameter-space checks.
  Avoid `\operatorname` in README math; follow the main skill's rendering rules.
- The combined numerical-accuracy check retains 50 saved stress points and
  adds 25 joint Fisher-focused draws, varying every sampled coordinate.
  Require Δχ² < 0.2 for the focused points. CMB TT/TE/EE accuracy belongs in
  the emulator repository's `test/`; retain project sampler-wiring checks here.
- Emulator accuracy and cheap FoM tests follow Cocoa's
  [emulator accuracy and cheap FoM guidance](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#emulator-accuracy-and-cheap-fom-tests-keep-their-purposes-separate);
  the benchmark and FoM recipes live only there.
- For ordinary MCMC, evaluate, Nautilus, minimization and profiles, save
  25 focused and 25 broad draws per configuration. Vary cosmology and nuisance
  parameters together, reuse fixed-seed points and keep known failures as
  separate checks. Use posterior or Fisher draws for the focus. Keep every
  point, focused or broad, inside the emulator-friendly region (Cocoa
  maintenance skill, section "The emulator-friendly region for tests").
  Require $\Delta\chi^2<0.2$ there with the full retained covariance. Broad
  misses guide postprocessing. Broad-prior failures, however many, do not by
  themselves justify higher ordinary defaults. Select by golden rule 1 of the
  Cocoa maintenance skill (fixed scripted order, local controls first, 10%
  rule on committed times); timings taken during a run never select.
  Timings are descriptive across machines; apply YAML changes explicitly.
  Start the Fisher screen at those ordinary controls with the same cap and
  all active non-Limber early exits disabled (Cocoa maintenance golden
  rule 2). Use a short global High/Higher/Highest ladder and the
  approximate FoM from selected refined derivatives only.
- Check every change against the
  [golden rules](../../../../../../.claude/skills/cocoa-maintenance/SKILL.md#golden-rules-check-every-change-against-these).
- Before any expensive test run (FoM ladder, Fisher reference, E5, N-models,
  refreeze), check every configuration it reads twice against the current
  standard (golden rule 13): HMCode2020, N_eff 3.046, each example's pinned
  CAMB set,
  MCMC accuracy for route comparisons, Fisher settings only for derivatives.
- C, interface and performance work follows the core
  [cosmolike-dev skill](../../../../../external_modules/code/cosmolike_core/.claude/skills/cosmolike-dev/SKILL.md).

## LaTeX notes: check every build

Before installing a note's PDF (`notes/<note>/`), check the build:
- The log has no errors and no undefined references or citations, and
  it reports `Output written on <note>.pdf (N pages ...)`.
- The PDF text has no `??`. This command prints nothing:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=txtwrite -o - <note>.pdf | grep -n '??'`
  (`pdftotext <note>.pdf -` works too where poppler is installed).
- Render every page and look at them:
  `gs -q -dNOPAUSE -dBATCH -sDEVICE=png16m -r60 -o page-%03d.png <note>.pdf`.
  No page holds only a figure and white space, and each float sits near
  its first reference.
- The file starts with `%PDF` and ends with `%%EOF`; a build cut short
  leaves a truncated PDF.
