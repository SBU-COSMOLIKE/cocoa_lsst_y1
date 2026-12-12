#!/bin/bash
# ------------------------------------------------------------------------------
# check_end_to_end.sh: the cheap checks of the lsst_y1 end-to-end run,
# without building a model. Run it before a long run_end_to_end.sh job:
# every script of the run answers --help, the steps that have a no-model
# mode run it, and the plot scripts draw the committed records.
#
# Sourced, never executed, from the Cocoa/ folder after
# `source start_cocoa.sh`:
#
#   source projects/lsst_y1/tests/data_vector/check_end_to_end.sh
#
# It writes only into projects/lsst_y1/chains/mpi_accuracy/check-<date>/;
# each check writes logs/check-<n>.log there.
# ------------------------------------------------------------------------------

# Executed (bash check_end_to_end.sh), the return lines below would not
# stop the script: refuse to run. BASH_SOURCE[0] is this file; ${0} is the
# program that runs, which is this file only when it is executed.
if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  echo "SOURCE IT: source ${0}" >&2
  exit 1
fi

# Prologue, the same as in installation_scripts. The script needs the
# variables that start_cocoa.sh sets: ROOTDIR (the Cocoa/ folder) and the
# compiler and Python flags. An empty ROOTDIR means start_cocoa.sh has not
# run in this shell yet, so the script sources it now (pfail prints which
# variable is missing). flags_check.sh then confirms that every required
# flag is set. It runs inside ( ), a subshell (a copy of the shell), so
# nothing it defines stays behind; when a flag is missing it fails, and
# "|| return 1" stops this script.
if [ -z "${ROOTDIR:-}" ]; then
  source start_cocoa.sh || { pfail 'ROOTDIR'; return 1; }
fi

( source "${ROOTDIR:?}/installation_scripts/flags_check.sh" ) || return 1;

# unset_env_vars forgets every variable this script creates. The script
# is sourced, which means it runs inside the user's own shell instead of
# a new one. Without this cleanup its variables would stay in that shell
# after the run and could change the next command the user types.
# It takes no arguments.
unset_env_vars () {
  unset -v PYTHON TESTS_DIR DATA_VECTOR_DIR FIGURES_DIR CORE_DIR
  unset -v CHECK_DIR YAMLS CHECK_COUNT FAILURES SCRIPT PROBE TESTS
  unset -v LONG_CLASSES UNITS STORE_UNITS END_STATUS
}

# unset_env_funcs forgets every function this script defines, for the
# same reason: a sourced script leaves its functions in the user's shell.
# It takes no arguments.
unset_env_funcs () {
  unset -f error check unset_env_vars unset_env_funcs
}

# unset_all is the one cleanup the script calls when it ends, on success
# or on failure. It forgets the variables, then the functions, and last
# itself. Argument: STATUS, the number it returns (0 if none is given).
# In bash, 0 means success and any other number means failure.
unset_all () {
  unset_env_vars
  unset_env_funcs
  unset -f unset_all
  return "${1:-0}"
}

# error prints a message that says what failed, then cleans up. The
# message goes to the error stream (>&2), so it shows on the screen even
# when the normal output goes to a file. After the cleanup every variable
# and function of the script is gone, so the caller must stop at once:
# it writes `error "..."; return 1`.
# Argument: MESSAGE, the text to print.
error () {
  echo "check_end_to_end.sh: ${1}" >&2
  unset_all
}

# check runs one quick check and counts the result. It adds one to
# CHECK_COUNT, runs the command with a few test settings, and writes all
# of the command's output to its own log file, logs/check-N.log. When the
# command fails, check prints the log's path and adds one to FAILURES;
# the script goes on with the next check, and its last line reports the
# totals. The command runs in a subshell (a copy of the shell), so the
# settings exported for it disappear when it ends.
# Arguments: the command and its arguments, for example
#   check "${PYTHON:?}" script.py --help
check () {
  local LOG

  CHECK_COUNT=$((CHECK_COUNT + 1))

  LOG="${CHECK_DIR:?}/logs/check-${CHECK_COUNT}.log"

  if ( export OMP_NUM_THREADS=4 COBAYA_NOMPI=1 \
      COCOA_TEST_YAMLS="${YAMLS:?}"; "$@" ) > "${LOG:?}" 2>&1; then
    echo "   check ${CHECK_COUNT} ok: $*"
  else
    echo "   CHECK ${CHECK_COUNT} FAILED: $*"
    echo "     log: ${LOG}"
    FAILURES=$((FAILURES + 1))
  fi
}

# ------------------------------------------------------------------------------
# PLACEMENT AND CHECK FOLDER ---------------------------------------------------
# ------------------------------------------------------------------------------

unset_env_vars

# every path below is relative to Cocoa/
if [ ! -d projects/lsst_y1/tests ]; then
  error "NOT IN THE Cocoa/ FOLDER: ${PWD}"
  return 1
fi

PYTHON="${ROOTDIR:?}/.local/bin/python"

TESTS_DIR="projects/lsst_y1/tests"

DATA_VECTOR_DIR="${TESTS_DIR:?}/data_vector"

FIGURES_DIR="${DATA_VECTOR_DIR:?}/figures"

CORE_DIR="external_modules/code/cosmolike_core"

# a new folder for the logs and outputs of the checks ($$ is the number
# of this shell process, so two checks started together differ)
CHECK_DIR="projects/lsst_y1/chains/mpi_accuracy"
CHECK_DIR="${CHECK_DIR}/check-$(date +%Y%m%d-%H%M%S)-$$"

mkdir -p "${CHECK_DIR:?}/logs" || { error "MKDIR ${CHECK_DIR}"; return 1; }

# the checks read a copy of the baseline yamls (COCOA_TEST_YAMLS)
YAMLS="${CHECK_DIR:?}/yamls"

cp -R "${TESTS_DIR:?}/baseline_yamls" "${YAMLS:?}" \
  || { error "CP FOLDER baseline_yamls on ${YAMLS}"; return 1; }

CHECK_COUNT=0

FAILURES=0

echo "CHECK FOLDER: ${CHECK_DIR}"

# ------------------------------------------------------------------------------
# EVERY SCRIPT ANSWERS --help --------------------------------------------------
# ------------------------------------------------------------------------------
# --help shows that a script imports and reads its options.

for SCRIPT in fisher_region.py compare_emulator_camb.py \
    check_fom_convergence.py; do

  check "${PYTHON:?}" "${TESTS_DIR:?}/${SCRIPT:?}" \
    --help

done

for SCRIPT in test_accuracy.py test_w0wa_accuracy.py test_nonlimber.py \
    test_matter_power.py test_scale_cut_diagnostics.py \
    generate_photoz_convention_figure.py nonlimber_settings_scan.py \
    nonlimber_limber_scan.py nonlimber_joint_refinement.py \
    nonlimber_boost_scan.py accuracy_grid_scan.py \
    plot_accuracy_grid_scans.py score_w0wa_broad_baseline.py \
    score_w0wa_table1_post.py cost_diagnostic_table.py \
    apply_selected_settings.py; do

  check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/${SCRIPT:?}" \
    --help

done

# ------------------------------------------------------------------------------
# THE NO-MODEL MODES OF THE STEPS ----------------------------------------------
# ------------------------------------------------------------------------------

# stage 0: the baseline yamls, the unit tests, the w0wa replays
check "${PYTHON:?}" "${TESTS_DIR:?}/generate_frozen_reference.py" \
  --check-baseline-yamls \
  --report-output "${CHECK_DIR:?}/baseline_report.tsv"

UNITS="${CORE_DIR:?}/shared_test_units/tests/test_matter_emulator_draws.py"

STORE_UNITS="${CORE_DIR:?}/shared_test_units/tests/test_reference_store.py"

# env VAR=x COMMAND: COMMAND runs with VAR=x; -p no:cacheprovider: pytest
# writes no cache folder
check env PYTHONPATH="${PWD}/${CORE_DIR:?}:${PYTHONPATH:-}" \
  "${PYTHON:?}" -m pytest \
  -q \
  -p no:cacheprovider \
  "${UNITS:?}" "${STORE_UNITS:?}"

for PROBE in shear 3x2pt; do

  check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_w0wa_accuracy.py" \
    --probe "${PROBE:?}" \
    --replay

done

# stage 1: the joint points and the focused draws
check "${PYTHON:?}" "${TESTS_DIR:?}/fisher_region.py" joint-points \
  --output "${CHECK_DIR:?}/joint_points"

check "${PYTHON:?}" "${TESTS_DIR:?}/fisher_region.py" dry-run \
  --output "${CHECK_DIR:?}/fisher_region"

# stage 2: the unit tests of the scan reports, the Limber decision and the
# bias-cap comparison; the bias study's points and configurations
TESTS="scan_reference_stability or scan_postprocessing_fallback"
TESTS="${TESTS} or selected_settings_report or bias_compare_caps"
TESTS="${TESTS} or bias_cap_figures or limber_scan_decision"

check "${PYTHON:?}" -m pytest \
  -q \
  -p no:cacheprovider \
  "${DATA_VECTOR_DIR:?}/test_nonlimber.py" \
  -k "${TESTS:?}"

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_nonlimber.py" \
  --bias-study points \
  --output "${CHECK_DIR:?}/bias_points" \
  --seed-published

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_nonlimber.py" \
  --bias-study preflight \
  --output "${CHECK_DIR:?}/bias_preflight"

# stages 3 and 4: pytest finds the tests (--collect-only runs none)
LONG_CLASSES="not TestNativeIntegrationAccuracy"
LONG_CLASSES="${LONG_CLASSES} and not focused_native_accuracy"
LONG_CLASSES="${LONG_CLASSES} and not nmodels and not e5"

check "${PYTHON:?}" -m pytest \
  --collect-only \
  -q \
  "${DATA_VECTOR_DIR:?}" \
  -k "${LONG_CLASSES:?}"

check "${PYTHON:?}" -m pytest \
  --collect-only \
  -q \
  "${DATA_VECTOR_DIR:?}/test_fastpt.py" \
  --high=1 \
  --install-records

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_matter_power.py" \
  --ee2-benchmark "${CHECK_DIR:?}/ee2" \
  --dry-run

check "${PYTHON:?}" -m pytest \
  --collect-only \
  -q \
  "${DATA_VECTOR_DIR:?}/test_accuracy.py" \
  -k nmodels

# stage 5: the cost diagnostic without a model, and its table
check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_accuracy.py" diagnose \
  --cost-point largest \
  --native-selection "${FIGURES_DIR:?}/native_integration_selection.txt" \
  --dry-run

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/cost_diagnostic_table.py" \
  --record "${FIGURES_DIR:?}/accuracy_diagnostic/diagnostic.json"

# stage 6: the unit test of the postprocessing choice, the w0wa setup
TESTS="cosmolike_post_choice or ladder_postprocessing_fallback"

check "${PYTHON:?}" -m pytest \
  -q \
  -p no:cacheprovider \
  "${DATA_VECTOR_DIR:?}/test_w0wa_accuracy.py" \
  -k "${TESTS:?}"

for PROBE in shear 3x2pt; do

  check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/test_w0wa_accuracy.py" \
    --probe "${PROBE:?}" \
    --dry-run

done

# ------------------------------------------------------------------------------
# THE FIGURES FROM THE COMMITTED RECORDS ---------------------------------------
# ------------------------------------------------------------------------------

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/plot_test_points.py" \
  --output "${CHECK_DIR:?}/test_points"

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/plot_nmodels_points.py" \
  --output "${CHECK_DIR:?}/nmodels_points"

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/plot_nonlimber_points.py" \
  --output "${CHECK_DIR:?}/nonlimber_points"

check "${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/plot_fastpt_sweep.py" \
  "${FIGURES_DIR:?}/fastpt_grid_comparison.json" \
  "${CHECK_DIR:?}/fastpt_grid_comparison.png"

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/plot_lcdm_w0wa_space.py" \
  --output "${CHECK_DIR:?}/lcdm_w0wa_space.png"

check "${PYTHON:?}" "${DATA_VECTOR_DIR:?}/plot_cosmolike_postprocessing.py" \
  --output "${CHECK_DIR:?}/cosmolike_post"

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------

echo "CHECKS: ${CHECK_COUNT}, FAILED: ${FAILURES}"

END_STATUS=0

if [ "${FAILURES}" != 0 ]; then
  END_STATUS=1
fi

# The status of the last command is the status of the sourced script:
# unset_all forgets everything defined here and returns END_STATUS.
unset_all "${END_STATUS}"
