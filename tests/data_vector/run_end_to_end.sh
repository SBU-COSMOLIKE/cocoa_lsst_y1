#!/bin/bash
# ------------------------------------------------------------------------------
# run_end_to_end.sh: the lsst_y1 end-to-end test run. It runs every step of
# tests/data_vector/README.md in a fixed order and writes only into
# projects/lsst_y1/chains/mpi_accuracy/<run>/.
#
# Sourced, never executed, from the Cocoa/ folder, after
# `source start_cocoa.sh` and the thread exports of Step two of "Running
# the tests" in tests/data_vector/README.md:
#
#   source projects/lsst_y1/tests/data_vector/run_end_to_end.sh [options]
#
# check_end_to_end.sh runs the cheap checks of the run first (no model);
# publish_run.sh copies the records of a finished run into tests/.
#
# Options:
#   --resume DIR            continue run folder DIR (unfinished steps only)
#   --from-step NAME        with --resume: rerun NAME and every later step
#   --with-fisher           compute the Fisher summaries and FoM screens again
#   --recompute-references  recompute the stored reference vectors
#
# Environment:
#   OMP_NUM_THREADS OpenMP threads per rank of the steps that scale
#                   (required: README, Running the tests, Step two)
#   COCOA_RANKS     MPI ranks of those steps (2 when unset)
#   COCOA_RUN_NAME  name of a new run folder (local-<date>-<pid>)
#   LAST_STAGE      last stage to run (9)
#
# Stages:
#   0  checks: baseline yamls, unit tests, w0wa replays
#   1  samples: Fisher summaries, focused redraws and pins
#   2  selections: non-Limber, native, Limber, radial, bias study, grids
#   3  fiducial checks: pytest, FAST-PT, photo-z, HMCode2020 against EE2
#   4  the N-random-models check and its figure
#   5  the complete-model cost diagnostic and its table
#   6  LCDM against w0wa per probe, CosmoLike postprocessing, Table 1
#   7  E5: EMUL2 against CAMB, cosmic shear and 3x2pt
#   8  FoM convergence screens (only with --with-fisher)
#   9  the plot scripts on the new records
#
# A step of kind "stop" (setup steps and the writers of the working
# copies) stops the run when it fails; a step of kind "go" (a test) is
# recorded in summary.txt and the run goes on. On failure error() names
# the failing step and unsets everything defined here.
# ------------------------------------------------------------------------------

# Executed (bash run_end_to_end.sh), the return lines below would not stop
# the script: refuse to run. BASH_SOURCE[0] is this file; ${0} is the
# program that runs, which is this file only when it is executed.
if [ "${BASH_SOURCE[0]}" = "${0}" ]; then
  echo "SOURCE IT: source ${0}" >&2
  exit 1
fi

# unset_env_vars: forget every variable the script defines. A sourced
# script shares the caller's shell, so they would leak into it.
unset_env_vars () {
  unset -v RESUME FROM_STEP WITH_FISHER RECOMPUTE_OPTION
  unset -v PYTHON RANKS THREADS TIMING_THREADS CORES STOP_STAGE RUN_NAME
  unset -v COST_RANKS SYSTEM THREADS_SET TATT JOINT_MISSING
  unset -v TESTS_DIR DATA_VECTOR_DIR FIGURES_DIR CORE_DIR
  unset -v GENERATE REGION COMPARE FOM_SCRIPT ACCURACY W0WA_SCRIPT
  unset -v NONLIMBER POWER CUTS PHOTOZ SCAN LIMBER JOINT BOOST GRID
  unset -v GRID_PLOT BASELINE TABLE1 COST_TABLE SETTINGS SWEEP SPACE
  unset -v POST UNITS STORE_UNITS
  unset -v OUTPUT_ROOT RUN_DIR YAMLS SUMMARY WORKING_LOG SETTINGS_LOG
  unset -v RUN_TESTS_DIR RUN_DATA_VECTOR_DIR RUN_FIGURES_DIR FISHER_DIR
  unset -v RUN_W0WA_DIR ITEM RECOMPUTED
  unset -v STAGE_NUMBER STEP_THREADS REACHED_FROM MPIRUN
  unset -v PROBE EFFECT EXAMPLE BIAS LIMBER_OUT GRID_OUT LONG_CLASSES
  unset -v TESTS SELECTION DIAGNOSTIC LAUNCHER_TEXT COST_POINT
  unset -v STAGE STEP STATUS SECONDS FAILED END_STATUS
}

# unset_env_funcs: forget every function defined below (functions leak
# into the caller's shell exactly like variables).
unset_env_funcs () {
  unset -f error warning cdfolder read_options revision
  unset -f set_launcher run_mpi step_environment skip_step run_step
  unset -f begin_stage
  unset -f unset_env_vars unset_env_funcs
}

# unset_all STATUS: the single cleanup entry point: variables, functions,
# then itself. It returns STATUS (0 when none is given).
unset_all () {
  unset_env_vars
  unset_env_funcs
  unset -f unset_all
  return "${1:-0}"
}

# error MESSAGE: print which step failed (>&2: on the error stream) and run
# the full cleanup. The caller then returns a non-zero status.
error () {
  echo "run_end_to_end.sh: ${1}" >&2
  unset_all
}

# warning MESSAGE: print a failure that does not stop the run.
warning () {
  echo "run_end_to_end.sh: ${1}" >&2
}

# ------------------------------------------------------------------------------
# HELPERS ----------------------------------------------------------------------
# ------------------------------------------------------------------------------

# read_options ARGS...: read the options into RESUME, FROM_STEP,
# WITH_FISHER and RECOMPUTE_OPTION. shift drops the words already read; it
# acts on the arguments of this function only, never on the caller's.
read_options () {
  RESUME=""
  FROM_STEP=""
  WITH_FISHER=0

  # empty or --recompute-references; unquoted, it is zero or one word
  RECOMPUTE_OPTION=""

  # ${#} is the number of words left
  while [ "${#}" -gt 0 ]; do

    case "${1}" in
      --resume)
        RESUME="${2:-}"
        shift 2
        ;;
      --from-step)
        FROM_STEP="${2:-}"
        shift 2
        ;;
      --with-fisher)
        WITH_FISHER=1
        shift
        ;;
      --recompute-references)
        RECOMPUTE_OPTION="--recompute-references"
        shift
        ;;
      *)
        error "UNKNOWN OPTION: ${1}"
        return 1
        ;;
    esac

  done
}

# revision FOLDER: print the git commit of FOLDER, with +dirty when a file
# changed ("unknown" outside a git checkout).
revision () {
  local COMMIT

  # rev-parse HEAD prints the commit; 2>/dev/null hides git's own error,
  # and "|| echo unknown" prints unknown when git fails
  COMMIT="$(git -C "${1:?}" rev-parse HEAD 2>/dev/null || echo unknown)"

  if [ "${COMMIT}" != "unknown" ]; then
    # git diff --quiet fails when a tracked file has uncommitted changes
    if ! git -C "${1:?}" diff --quiet HEAD 2>/dev/null; then
      COMMIT="${COMMIT}+dirty"
    fi
  fi

  echo "${COMMIT}"
}

# set_launcher R: put the mpirun command of R ranks in MPIRUN, with the
# binding of this system and -x for every variable the ranks need.
set_launcher () {
  # --oversubscribe: allow more ranks than cores
  MPIRUN="${CONDA_PREFIX:?}/bin/mpirun -n ${1:?} --oversubscribe"

  # macOS: no binding. Linux: the shared-memory and tcp transports, and
  # each rank bound to STEP_THREADS cores of one NUMA domain.
  if [ "${SYSTEM}" = "Darwin" ]; then
    MPIRUN="${MPIRUN} --bind-to none"
  else
    MPIRUN="${MPIRUN} --mca pml ob1 --mca btl vader,tcp,self"
    MPIRUN="${MPIRUN} --mca mpi_yield_when_idle 1 --bind-to core"
    MPIRUN="${MPIRUN} --map-by numa:pe=${STEP_THREADS}"
  fi

  # -x VAR passes the variable VAR to every rank
  MPIRUN="${MPIRUN} -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH"
  MPIRUN="${MPIRUN} -x CONDA_PREFIX -x ROOTDIR -x COBAYA_NOMPI"
  MPIRUN="${MPIRUN} -x OMP_NUM_THREADS -x OMP_THREAD_LIMIT"
  MPIRUN="${MPIRUN} -x OMP_DYNAMIC -x OMP_PROC_BIND"
  MPIRUN="${MPIRUN} -x OMP_PLACES -x OPENBLAS_NUM_THREADS"
  MPIRUN="${MPIRUN} -x OPENBLAS_DEFAULT_NUM_THREADS -x MKL_NUM_THREADS"
  MPIRUN="${MPIRUN} -x VECLIB_MAXIMUM_THREADS -x BLIS_NUM_THREADS"
  MPIRUN="${MPIRUN} -x NUMEXPR_NUM_THREADS -x TF_NUM_INTRAOP_THREADS"
  MPIRUN="${MPIRUN} -x TF_NUM_INTEROP_THREADS -x COCOA_TEST_YAMLS"
  MPIRUN="${MPIRUN} -x COCOA_TEST_RUN"
}

# run_mpi R SCRIPT ARGS...: run the script under mpi4py on R ranks.
run_mpi () {
  set_launcher "${1:?}"

  # drop R; "$@" is now the script and its arguments
  shift

  # MPIRUN is unquoted on purpose: its words become separate arguments
  ${MPIRUN} "${PYTHON:?}" -m mpi4py "$@"
}

# step_environment: export the settings of one step: its OpenMP threads,
# the working copies, COBAYA_NOMPI. Called only inside the step's own
# subshell, so nothing reaches the caller's shell.
step_environment () {
  export OMP_NUM_THREADS="${STEP_THREADS:?}"
  export OMP_THREAD_LIMIT="${STEP_THREADS:?}"

  # the scripts read the yamls from COCOA_TEST_YAMLS and the published
  # records from COCOA_TEST_RUN (the run folder)
  export COCOA_TEST_YAMLS="${YAMLS:?}"

  export COCOA_TEST_RUN="${RUN_DIR:?}"

  # Cobaya runs without its own MPI (mpi4py drives the MPI steps)
  export COBAYA_NOMPI=1

  # a site setting of the OpenMPI network interfaces would break the run
  unset OMPI_MCA_btl_tcp_if_include
}

# skip_step NAME: true when the step does not run: before the step named
# by --from-step, or (with --resume) when its marker says it succeeded.
skip_step () {
  if [ -n "${FROM_STEP}" ]; then

    if [ "${REACHED_FROM}" = 0 ]; then

      if [ "${1:?}" != "${FROM_STEP}" ]; then
        echo "-- [${STAGE_NUMBER}] ${1} (before --from-step)"
        return 0
      fi

      REACHED_FROM=1

    fi

    # NAME and every later step run
    return 1

  fi

  if [ -f "${RUN_DIR:?}/markers/${1:?}" ]; then
    echo "-- [${STAGE_NUMBER}] ${1} (done)"
    return 0
  fi

  return 1
}

# run_step KIND NAME [--fresh FOLDER] COMMAND...: run one step. Its output
# goes to the screen and to logs/NAME.log, its status to summary.txt;
# success writes markers/NAME. --fresh removes the step's own output
# FOLDER first. KIND stop: a failure stops the run.
run_step () {
  local KIND="${1:?}"
  local NAME="${2:?}"
  local FOLDER=""
  local SHOWN
  local WORD
  local COUNT=0
  local START
  local STATUS

  shift 2

  if [ "${1:?}" = "--fresh" ]; then
    FOLDER="${2:?}"
    shift 2
  fi

  if skip_step "${NAME}"; then
    return 0
  fi

  # the command to print; for run_mpi the mpirun line that runs, followed
  # by the words after "run_mpi R"
  SHOWN="$*"

  if [ "${1}" = "run_mpi" ]; then

    set_launcher "${2:?}"

    SHOWN="${MPIRUN} ${PYTHON} -m mpi4py"

    for WORD in "$@"; do
      COUNT=$((COUNT + 1))
      if [ "${COUNT}" -gt 2 ]; then
        SHOWN="${SHOWN} ${WORD}"
      fi
    done

  fi

  echo "-- [${STAGE_NUMBER}] ${NAME}: ${SHOWN}"

  # the step runs: its old marker and its own old output folder go first
  rm -f "${RUN_DIR:?}/markers/${NAME:?}"

  if [ -n "${FOLDER}" ]; then
    rm -rf "${FOLDER:?}"
  fi

  # date +%s: the time in seconds (counted from 1970)
  START="$(date +%s)"

  # ( ) runs the step in a subshell with its settings; 2>&1 adds the error
  # stream to the output; tee -a shows it and appends it to the log
  ( step_environment; "$@" ) 2>&1 | tee -a "${RUN_DIR:?}/logs/${NAME:?}.log"

  # PIPESTATUS[0]: the status of the step itself, not of tee
  STATUS="${PIPESTATUS[0]}"

  # one summary line: stage, step, status, seconds (\t is a tab)
  printf '%s\t%s\t%s\t%s\n' "${STAGE_NUMBER}" "${NAME}" "${STATUS}" \
    "$(($(date +%s) - START))" >> "${SUMMARY:?}" \
    || { error "WRITE ${SUMMARY}"; return 1; }

  if [ "${STATUS}" = 0 ]; then
    # : > FILE creates the empty marker file
    : > "${RUN_DIR:?}/markers/${NAME:?}" \
      || { error "WRITE MARKER ${NAME}"; return 1; }
    return 0
  fi

  if [ "${KIND}" = "stop" ]; then
    error "STEP FAILED: ${NAME} (STATUS ${STATUS})"
    return "${STATUS}"
  fi

  warning "TEST FAILED: ${NAME} (STATUS ${STATUS})"

  return 0
}

# begin_stage N TITLE: print the stage title; true when stage N is at most
# LAST_STAGE, so the stage runs.
begin_stage () {
  STAGE_NUMBER="${1:?}"

  if [ "${1:?}" -gt "${STOP_STAGE:?}" ]; then
    echo "== stage ${1}: ${2} (after LAST_STAGE)"
    return 1
  fi

  echo "== stage ${1}: ${2}"
}

# ------------------------------------------------------------------------------
# OPTIONS, PLACEMENT AND THREADS -----------------------------------------------
# ------------------------------------------------------------------------------

unset_env_vars

read_options "$@" || return 1;

# --from-step reruns steps of an earlier run, so it needs its folder
if [ -n "${FROM_STEP}" ]; then
  if [ -z "${RESUME}" ]; then
    error "--from-step WITHOUT --resume"
    return 1
  fi
fi

if [ -z "${ROOTDIR:-}" ]; then
  error "ROOTDIR NOT SET (source start_cocoa.sh)"
  return 1
fi

if [ -z "${CONDA_PREFIX:-}" ]; then
  error "CONDA_PREFIX NOT SET (activate the Cocoa environment)"
  return 1
fi

# every path below is relative to Cocoa/
if [ ! -d projects/lsst_y1/tests ]; then
  error "NOT IN THE Cocoa/ FOLDER: ${PWD}"
  return 1
fi

# The thread settings are the user's step (README, Running the tests, Step
# two): OMP_NUM_THREADS, every BLAS library on one thread,
# OMP_DYNAMIC=FALSE. THREADS_SET turns empty when one of them is missing.
THREADS_SET=1

if [ -z "${OMP_NUM_THREADS:-}" ]; then
  THREADS_SET=""
fi

if [ "${OPENBLAS_NUM_THREADS:-}" != 1 ]; then
  THREADS_SET=""
fi

if [ "${OPENBLAS_DEFAULT_NUM_THREADS:-}" != 1 ]; then
  THREADS_SET=""
fi

if [ "${MKL_NUM_THREADS:-}" != 1 ]; then
  THREADS_SET=""
fi

if [ "${VECLIB_MAXIMUM_THREADS:-}" != 1 ]; then
  THREADS_SET=""
fi

if [ "${NUMEXPR_NUM_THREADS:-}" != 1 ]; then
  THREADS_SET=""
fi

if [ "${OMP_DYNAMIC:-}" != "FALSE" ]; then
  THREADS_SET=""
fi

if [ -z "${THREADS_SET}" ]; then

  # uname -s prints the system: Darwin (macOS) or Linux
  if [ "$(uname -s)" = "Darwin" ]; then
    echo "export OMP_NUM_THREADS=4 COCOA_RANKS=2 \\" >&2
    echo "  OMP_DYNAMIC=FALSE OMP_PROC_BIND=disabled OMP_PLACES=cores \\" >&2
  else
    echo "export OMP_NUM_THREADS=4 COCOA_RANKS=2 \\" >&2
    echo "  OMP_DYNAMIC=FALSE OMP_PROC_BIND=close OMP_PLACES=cores \\" >&2
  fi

  echo "  OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1 \\" >&2
  echo "  MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1" >&2

  error "THREADS NOT EXPORTED (the block above)"
  return 1

fi

# Python of the .local environment (it finds Cobaya); mpirun of Conda
PYTHON="${ROOTDIR:?}/.local/bin/python"

RANKS="${COCOA_RANKS:-2}"

# the OpenMP threads per rank of the steps that scale: the user's
# OMP_NUM_THREADS (each step sets its own count inside its subshell)
THREADS="${OMP_NUM_THREADS:?}"

# steps that measure run times use 5 OpenMP threads (fewer on a small
# machine); getconf _NPROCESSORS_ONLN prints the number of cores online
TIMING_THREADS=5

CORES="$(getconf _NPROCESSORS_ONLN)"

if [ "${CORES}" -lt 5 ]; then
  TIMING_THREADS="${CORES}"
fi

# the refined cost search measures run times on at most 2 ranks: more
# ranks would compete for the CPUs while it measures
COST_RANKS="${RANKS}"

if [ "${RANKS}" -gt 2 ]; then
  COST_RANKS=2
fi

# $$ is the number of this shell process, so two runs differ
RUN_NAME="${COCOA_RUN_NAME:-local-$(date +%Y%m%d-%H%M%S)-$$}"

STOP_STAGE="${LAST_STAGE:-9}"

SYSTEM="$(uname -s)"

# the folders of the tests and the scripts the steps run
TESTS_DIR="projects/lsst_y1/tests"

DATA_VECTOR_DIR="${TESTS_DIR:?}/data_vector"

FIGURES_DIR="${DATA_VECTOR_DIR:?}/figures"

CORE_DIR="external_modules/code/cosmolike_core"

GENERATE="${TESTS_DIR:?}/generate_frozen_reference.py"
REGION="${TESTS_DIR:?}/fisher_region.py"
COMPARE="${TESTS_DIR:?}/compare_emulator_camb.py"
FOM_SCRIPT="${TESTS_DIR:?}/check_fom_convergence.py"
ACCURACY="${DATA_VECTOR_DIR:?}/test_accuracy.py"
W0WA_SCRIPT="${DATA_VECTOR_DIR:?}/test_w0wa_accuracy.py"
NONLIMBER="${DATA_VECTOR_DIR:?}/test_nonlimber.py"
POWER="${DATA_VECTOR_DIR:?}/test_matter_power.py"
CUTS="${DATA_VECTOR_DIR:?}/test_scale_cut_diagnostics.py"
PHOTOZ="${DATA_VECTOR_DIR:?}/generate_photoz_convention_figure.py"
SCAN="${DATA_VECTOR_DIR:?}/nonlimber_settings_scan.py"
LIMBER="${DATA_VECTOR_DIR:?}/nonlimber_limber_scan.py"
JOINT="${DATA_VECTOR_DIR:?}/nonlimber_joint_refinement.py"
BOOST="${DATA_VECTOR_DIR:?}/nonlimber_boost_scan.py"
GRID="${DATA_VECTOR_DIR:?}/accuracy_grid_scan.py"
GRID_PLOT="${DATA_VECTOR_DIR:?}/plot_accuracy_grid_scans.py"
BASELINE="${DATA_VECTOR_DIR:?}/score_w0wa_broad_baseline.py"
TABLE1="${DATA_VECTOR_DIR:?}/score_w0wa_table1_post.py"
COST_TABLE="${DATA_VECTOR_DIR:?}/cost_diagnostic_table.py"
SETTINGS="${DATA_VECTOR_DIR:?}/apply_selected_settings.py"
SWEEP="${CORE_DIR:?}/shared_test_units/plot_fastpt_sweep.py"
SPACE="${DATA_VECTOR_DIR:?}/plot_lcdm_w0wa_space.py"
POST="${DATA_VECTOR_DIR:?}/plot_cosmolike_postprocessing.py"

# ------------------------------------------------------------------------------
# RUN FOLDER -------------------------------------------------------------------
# ------------------------------------------------------------------------------

# A new run gets a new folder with logs/ and markers/; --resume continues
# an existing one.
OUTPUT_ROOT="projects/lsst_y1/chains/mpi_accuracy"

mkdir -p "${OUTPUT_ROOT:?}" || { error "MKDIR ${OUTPUT_ROOT}"; return 1; }

if [ -n "${RESUME}" ]; then

  RUN_DIR="${RESUME}"

else

  RUN_DIR="${OUTPUT_ROOT:?}/${RUN_NAME:?}"

  mkdir "${RUN_DIR:?}" "${RUN_DIR:?}/logs" "${RUN_DIR:?}/markers" \
    || { error "MKDIR ${RUN_DIR}"; return 1; }

fi

if [ ! -d "${RUN_DIR:?}/markers" ]; then
  error "NOT A RUN FOLDER: ${RUN_DIR}"
  return 1
fi

# The working copies of the yamls, made once per run folder: the
# selections write their choice into them and later steps read it.
YAMLS="${RUN_DIR:?}/yamls"

if [ ! -d "${YAMLS:?}" ]; then
  # cp -R copies the folder and everything in it
  cp -R "${TESTS_DIR:?}/baseline_yamls" "${YAMLS:?}" \
    || { error "CP FOLDER baseline_yamls on ${YAMLS}"; return 1; }
fi

# The run's copy of the published files (tests/), made once per run
# folder: the steps rewrite the copy, never the repository.
RUN_TESTS_DIR="${RUN_DIR:?}/tests"

if [ ! -d "${RUN_TESTS_DIR:?}" ]; then

  mkdir -p "${RUN_TESTS_DIR:?}/data_vector" \
    || { error "MKDIR ${RUN_TESTS_DIR}"; return 1; }

  for ITEM in frozen manifest_sha256.json fisher_reference \
      nmodels_focused_example2.npz data_vector/figures \
      data_vector/w0wa_accuracy; do

    # -e: the file or folder exists
    if [ -e "${TESTS_DIR:?}/${ITEM:?}" ]; then
      cp -R "${TESTS_DIR:?}/${ITEM:?}" "${RUN_TESTS_DIR:?}/${ITEM:?}" \
        || { error "CP ${ITEM} on ${RUN_TESTS_DIR}"; return 1; }
    fi

  done

fi

RUN_DATA_VECTOR_DIR="${RUN_TESTS_DIR:?}/data_vector"

RUN_FIGURES_DIR="${RUN_DATA_VECTOR_DIR:?}/figures"

RUN_W0WA_DIR="${RUN_DATA_VECTOR_DIR:?}/w0wa_accuracy"

FISHER_DIR="${RUN_TESTS_DIR:?}/fisher_reference"

# summary.txt: one line per step; each invocation first writes the date,
# the git commits of the project and of CosmoLike, and whether it
# recomputes the stored references
SUMMARY="${RUN_DIR:?}/summary.txt"

WORKING_LOG="${RUN_DIR:?}/working_changes.tsv"

SETTINGS_LOG="${RUN_DIR:?}/recommended_settings.tsv"

if [ ! -f "${SUMMARY:?}" ]; then
  # \t is a tab, \n a new line
  printf 'stage\tstep\tstatus\tseconds\n' > "${SUMMARY:?}" \
    || { error "WRITE ${SUMMARY}"; return 1; }
fi

RECOMPUTED="no"

if [ -n "${RECOMPUTE_OPTION}" ]; then
  RECOMPUTED="yes"
fi

# date +%Y-%m-%dT%H:%M:%S prints the date and time, e.g. 2026-12-11T23:10:05
printf '# %s project %s core %s recompute-references %s\n' \
  "$(date +%Y-%m-%dT%H:%M:%S)" "$(revision projects/lsst_y1)" \
  "$(revision "${CORE_DIR:?}")" "${RECOMPUTED}" >> "${SUMMARY:?}" \
  || { error "WRITE ${SUMMARY}"; return 1; }

echo "RUN FOLDER: ${RUN_DIR}"

# The steps run with STEP_THREADS OpenMP threads; each stage sets it.
STAGE_NUMBER=0
STEP_THREADS=4
REACHED_FROM=0

# ------------------------------------------------------------------------------
# STAGE 0: CHECKS --------------------------------------------------------------
# ------------------------------------------------------------------------------
# The checks every later stage relies on: the baseline yamls, the unit
# tests of the emulator draws and of the reference store, the w0wa replays.

if begin_stage 0 "checks"; then

  STEP_THREADS=4

  # a missing yaml or pinned key stops the run; differences from the
  # user's examples are only reported
  run_step stop baseline_yamls "${PYTHON:?}" "${GENERATE:?}" \
    --check-baseline-yamls \
    --report-output "${RUN_DIR:?}/baseline_report.tsv" || return;

  # the unit tests import shared_test_units from cosmolike_core
  UNITS="${CORE_DIR:?}/shared_test_units/tests/test_matter_emulator_draws.py"

  STORE_UNITS="${CORE_DIR:?}/shared_test_units/tests/test_reference_store.py"

  # env VAR=x COMMAND: COMMAND runs with VAR=x; -p no:cacheprovider: pytest
  # writes no cache folder
  run_step stop unit_tests \
    env PYTHONPATH="${PWD}/${CORE_DIR:?}:${PYTHONPATH:-}" \
    "${PYTHON:?}" -m pytest -q -p no:cacheprovider \
    "${UNITS:?}" "${STORE_UNITS:?}" || return;

  # the stored w0wa points of each probe come out of the stored Fisher
  # matrices again
  for PROBE in shear 3x2pt; do

    run_step stop "w0wa_replay_${PROBE:?}" "${PYTHON:?}" "${W0WA_SCRIPT:?}" \
      --probe "${PROBE:?}" --replay || return;

  done

fi

# ------------------------------------------------------------------------------
# STAGE 1: SAMPLES -------------------------------------------------------------
# ------------------------------------------------------------------------------
# The test points: the Fisher summaries (with --with-fisher, or when one
# is missing), then the focused points drawn from them, written into the
# run's copy of tests/.

if begin_stage 1 "samples"; then

  STEP_THREADS="${THREADS:?}"

  # --launcher passes the mpirun line to fisher_region.py as one text
  set_launcher "${RANKS:?}"

  LAUNCHER_TEXT="${MPIRUN}"

  # the N-models and E5 summaries; --install replaces the summaries in the
  # run's copy and writes their pins
  if [ "${WITH_FISHER}" = 1 ]; then

    run_step stop fisher_summary_nmodels \
      --fresh "${RUN_DIR:?}/fisher_nmodels" \
      "${PYTHON:?}" "${REGION:?}" compute --kind nmodels --probe 3x2pt \
      --output "${RUN_DIR:?}/fisher_nmodels" \
      --launcher "${LAUNCHER_TEXT:?}" --install || return;

    for PROBE in shear 3x2pt; do

      run_step stop "fisher_summary_e5_${PROBE:?}" \
        --fresh "${RUN_DIR:?}/fisher_e5_${PROBE:?}" \
        "${PYTHON:?}" "${REGION:?}" compute --kind e5 --probe "${PROBE:?}" \
        --output "${RUN_DIR:?}/fisher_e5_${PROBE:?}" \
        --launcher "${LAUNCHER_TEXT:?}" --install || return;

    done

  fi

  # the TATT summary of each probe (the TATT focused points), with
  # --with-fisher or when it is missing
  for PROBE in shear 3x2pt; do

    TATT="${WITH_FISHER}"

    if [ ! -f "${FISHER_DIR:?}/lcdm_forecast/${PROBE:?}_tatt.json" ]; then
      TATT=1
    fi

    if [ "${TATT}" = 1 ]; then

      run_step stop "fisher_summary_tatt_${PROBE:?}" \
        --fresh "${RUN_DIR:?}/fisher_tatt_${PROBE:?}" \
        "${PYTHON:?}" "${REGION:?}" compute --kind nmodels --model tatt \
        --probe "${PROBE:?}" --output "${RUN_DIR:?}/fisher_tatt_${PROBE:?}" \
        --launcher "${LAUNCHER_TEXT:?}" --install || return;

    fi

  done

  # joint_points.json of each E5 folder, built when missing (no model)
  JOINT_MISSING=0

  if [ ! -f "${FISHER_DIR:?}/joint_points.json" ]; then
    JOINT_MISSING=1
  fi

  if [ ! -f "${FISHER_DIR:?}/3x2pt/joint_points.json" ]; then
    JOINT_MISSING=1
  fi

  if [ "${JOINT_MISSING}" = 1 ]; then

    run_step stop joint_points "${PYTHON:?}" "${REGION:?}" joint-points \
      --install || return;

  fi

  # the focused redraws (E5: one CAMB model per probe; N-models: none)
  run_step stop focused_draws "${PYTHON:?}" "${REGION:?}" draw \
    --tables e5,nmodels --install || return;

  # the frozen N-models state must follow from the new focused draws
  run_step stop nmodels_replay "${PYTHON:?}" "${GENERATE:?}" \
    --replay-focused-draws example2 || return;

  # the native focused tables (no model): NLA rows from the LCDM summaries,
  # TATT rows from the TATT summaries, same seed
  run_step stop integration_draws "${PYTHON:?}" "${REGION:?}" draw \
    --tables native --install || return;

fi

# ------------------------------------------------------------------------------
# STAGE 2: SELECTIONS ----------------------------------------------------------
# ------------------------------------------------------------------------------
# The accuracy settings. The MCMC defaults come first (non-Limber, then
# native per probe); each choice goes into the working copies before the
# next selection runs. Then the postprocessing scans, the Limber,
# radial-grid and bias studies and the grid checks.

if begin_stage 2 "selections"; then

  STEP_THREADS="${THREADS:?}"

  # the non-Limber MCMC setting on the 25 focused N-models points
  run_step stop nonlimber_focused run_mpi "${RANKS:?}" "${SCAN:?}" --mpi \
    --bank focused \
    --record "${RUN_DIR:?}/nonlimber_settings_scan_focused.txt" \
    ${RECOMPUTE_OPTION} || return;

  run_step stop nonlimber_default "${PYTHON:?}" "${SCAN:?}" \
    --apply-selection "${RUN_DIR:?}/nonlimber_settings_scan_focused.txt" \
    --yamls "${YAMLS:?}" --change-log "${WORKING_LOG:?}" || return;

  # the native MCMC setting of each probe on its 25 focused E5 points
  for PROBE in shear 3x2pt; do

    run_step stop "integration_focused_${PROBE:?}" \
      --fresh "${RUN_DIR:?}/integration_focused_${PROBE:?}" \
      "${PYTHON:?}" "${ACCURACY:?}" --select-focused-native \
      --probe "${PROBE:?}" --output "${RUN_DIR:?}/integration_focused_${PROBE:?}" \
      ${RECOMPUTE_OPTION} || return;

    run_step stop "integration_default_${PROBE:?}" "${PYTHON:?}" "${ACCURACY:?}" \
      --apply-focused-native "${RUN_DIR:?}/integration_focused_${PROBE:?}" \
      --probe "${PROBE:?}" \
      --yamls "${YAMLS:?}" --change-log "${WORKING_LOG:?}" || return;

  done

  # The working copies now hold the MCMC non-Limber and native settings.

  # the native scan: the postprocessing setting at the broad points (timed)
  STEP_THREADS="${TIMING_THREADS:?}"

  run_step go integration_scan --fresh "${RUN_DIR:?}/native" \
    run_mpi "${RANKS:?}" "${ACCURACY:?}" \
    --native-mpi --native-output "${RUN_DIR:?}/native" \
    ${RECOMPUTE_OPTION} || return;

  run_step stop integration_install "${PYTHON:?}" "${ACCURACY:?}" \
    --install-native "${RUN_DIR:?}/native" || return;

  # the non-Limber scan at the broad points: the postprocessing choice
  # among the rows at least as strict as the MCMC default
  run_step go nonlimber_scan run_mpi "${RANKS:?}" "${SCAN:?}" --mpi \
    --bank broad --record "${RUN_DIR:?}/nonlimber_settings_scan.txt" \
    ${RECOMPUTE_OPTION} || return;

  run_step stop nonlimber_install "${PYTHON:?}" "${SCAN:?}" \
    --install-record "${RUN_DIR:?}/nonlimber_settings_scan.txt" \
    --record "${RUN_FIGURES_DIR:?}/nonlimber_settings_scan.txt" || return;

  # Limber at every multipole, per observable, on the focused then the
  # broad points; --install copies both records into the run's figures/
  STEP_THREADS="${THREADS:?}"

  LIMBER_OUT="${RUN_DIR:?}/nonlimber_limber_scan"

  run_step go nonlimber_limber_focused run_mpi "${RANKS:?}" "${LIMBER:?}" --mpi \
    --bank focused --output-dir "${LIMBER_OUT:?}" || return;

  run_step go nonlimber_limber_broad run_mpi "${RANKS:?}" "${LIMBER:?}" --mpi \
    --bank broad --output-dir "${LIMBER_OUT:?}" || return;

  run_step stop nonlimber_limber_install "${PYTHON:?}" "${LIMBER:?}" --install \
    --output-dir "${LIMBER_OUT:?}" || return;

  # the joint refinement of the cap and the integration level (Tables 6
  # and 7): records only, written into the run's figures/
  run_step go nonlimber_joint run_mpi "${RANKS:?}" "${JOINT:?}" --mpi \
    --output-dir "${RUN_FIGURES_DIR:?}" ${RECOMPUTE_OPTION} || return;

  # the radial grid density scan (Table 10, timed): the focused choice
  # goes into the working copies, then the broad points
  STEP_THREADS="${TIMING_THREADS:?}"

  run_step go nonlimber_boost_focused run_mpi "${RANKS:?}" "${BOOST:?}" --mpi \
    --bank focused --output-dir "${RUN_FIGURES_DIR:?}" \
    ${RECOMPUTE_OPTION} || return;

  run_step stop nonlimber_boost_default "${PYTHON:?}" "${BOOST:?}" \
    --apply-selection "${RUN_FIGURES_DIR:?}/nonlimber_boost_scan_focused.txt" \
    --yamls "${YAMLS:?}" --change-log "${WORKING_LOG:?}" || return;

  run_step go nonlimber_boost_broad run_mpi "${RANKS:?}" "${BOOST:?}" --mpi \
    --bank broad --output-dir "${RUN_FIGURES_DIR:?}" \
    ${RECOMPUTE_OPTION} || return;

  # The quadratic-bias engine study: FKEM against SVD at the study cap,
  # the MCMC cap, 600 and 800, installed into the run's figures/.
  STEP_THREADS="${THREADS:?}"

  BIAS="${RUN_DIR:?}/nonlimber_bias250"

  if [ "${WITH_FISHER}" = 1 ]; then

    # the study's Fisher matrix again, then new points drawn from it and
    # their contours
    run_step go bias_preflight --fresh "${BIAS:?}" \
      "${PYTHON:?}" "${NONLIMBER:?}" \
      --bias-study preflight --output "${BIAS:?}" || return;

    run_step go bias_steps "${PYTHON:?}" "${NONLIMBER:?}" \
      --bias-study steps --output "${BIAS:?}" || return;

    run_step go bias_fisher run_mpi "${RANKS:?}" "${NONLIMBER:?}" \
      --bias-study fisher --output "${BIAS:?}" --mpi || return;

    run_step go bias_points "${PYTHON:?}" "${NONLIMBER:?}" \
      --bias-study points --output "${BIAS:?}" || return;

    run_step go bias_contours "${PYTHON:?}" "${NONLIMBER:?}" \
      --bias-study contours --output "${BIAS:?}" || return;

  else

    # without --with-fisher the points come from the published Fisher
    # matrix
    run_step go bias_points --fresh "${BIAS:?}" \
      "${PYTHON:?}" "${NONLIMBER:?}" \
      --bias-study points --output "${BIAS:?}" --seed-published || return;

  fi

  # the clustering windows of the study (Figure 17), at its fiducial
  run_step go bias_windows "${PYTHON:?}" "${NONLIMBER:?}" \
    --bias-study windows --samples 513 --output "${BIAS:?}" || return;

  run_step go bias_compare run_mpi "${RANKS:?}" "${NONLIMBER:?}" \
    --bias-study compare --output "${BIAS:?}" --mpi || return;

  # the radial grid doubled at two points; records stay in the run folder
  run_step go bias_radial "${PYTHON:?}" "${NONLIMBER:?}" \
    --bias-study radial --output "${BIAS:?}" || return;

  run_step stop bias_install "${PYTHON:?}" "${NONLIMBER:?}" \
    --bias-study redraw-comparison --output "${BIAS:?}" --install \
    || return;

  # The grid checks (timed): per grid and probe the MCMC setting on the
  # focused points, into the working copies; then the broad points.
  STEP_THREADS="${TIMING_THREADS:?}"

  GRID_OUT="${RUN_DIR:?}/accuracy_grid_scan"

  for EFFECT in pk_z pk_k lensing_efficiency fastpt; do

    for PROBE in shear 3x2pt; do

      run_step stop "grid_focused_${EFFECT:?}_${PROBE:?}" \
        run_mpi "${RANKS:?}" "${GRID:?}" --mpi \
        --effect "${EFFECT:?}" --likelihood "${PROBE:?}" --bank focused \
        --output-dir "${GRID_OUT:?}" || return;

      run_step stop "grid_default_${EFFECT:?}_${PROBE:?}" \
        "${PYTHON:?}" "${GRID:?}" \
        --apply-selection "${GRID_OUT:?}/${EFFECT:?}_${PROBE:?}_focused.txt" \
        --yamls "${YAMLS:?}" --change-log "${WORKING_LOG:?}" || return;

    done

  done

  for EFFECT in pk_z pk_k lensing_efficiency fastpt; do

    for PROBE in shear 3x2pt; do

      run_step go "grid_broad_${EFFECT:?}_${PROBE:?}" \
        run_mpi "${RANKS:?}" "${GRID:?}" --mpi \
        --effect "${EFFECT:?}" --likelihood "${PROBE:?}" --bank broad \
        --output-dir "${GRID_OUT:?}" || return;

    done

  done

  # the records and their figure go to the run's figures/
  run_step stop grid_install "${PYTHON:?}" "${GRID:?}" \
    --install "${GRID_OUT:?}" || return;

  run_step go grid_plot "${PYTHON:?}" "${GRID_PLOT:?}" \
    --input "${RUN_FIGURES_DIR:?}" --prefix accuracy_grid_ \
    --output "${RUN_FIGURES_DIR:?}" || return;

  # The working copies now hold every MCMC default this stage selects.

fi

# ------------------------------------------------------------------------------
# STAGE 3: FIDUCIAL CHECKS -----------------------------------------------------
# ------------------------------------------------------------------------------
# The checks at the fiducial point (pytest, FAST-PT, photo-z, scale cuts,
# HMCode2020 against EE2); records and figures go to the run's figures/.

# the pytest classes of the later stages are left out here
LONG_CLASSES="not TestNativeIntegrationAccuracy"
LONG_CLASSES="${LONG_CLASSES} and not focused_native_accuracy"
LONG_CLASSES="${LONG_CLASSES} and not nmodels and not e5"

if begin_stage 3 "fiducial checks"; then

  STEP_THREADS=4

  run_step go fiducial_pytest "${PYTHON:?}" -m pytest -s -v \
    "${DATA_VECTOR_DIR:?}" -k "${LONG_CLASSES:?}" --install-records \
    || return;

  # the FAST-PT comparison again at raised CAMB and CosmoLike settings
  run_step go fastpt_high "${PYTHON:?}" -m pytest -s -v \
    "${DATA_VECTOR_DIR:?}/test_fastpt.py" --high=1 --install-records \
    || return;

  # the photo-z figures and the shear responses at the frozen fiducial
  run_step go photoz_figures "${PYTHON:?}" "${PHOTOZ:?}" \
    --output-dir "${RUN_FIGURES_DIR:?}" || return;

  run_step go scale_cut_figure "${PYTHON:?}" "${CUTS:?}" \
    --plot "${RUN_FIGURES_DIR:?}/scale_cut_responses.png" || return;

  # the HMCode2020 against EE2 figure, from the tables of fiducial_pytest
  run_step go nonlinear_figure "${PYTHON:?}" "${POWER:?}" \
    --redraw "${RUN_FIGURES_DIR:?}" || return;

  # the EE2 modification benchmark against the unmodified EE2 code (boost
  # timing at 1, 4 and 8 threads), installed into figures/
  run_step go ee2_benchmark --fresh "${RUN_DIR:?}/ee2_modifications" \
    "${PYTHON:?}" "${POWER:?}" \
    --ee2-benchmark "${RUN_DIR:?}/ee2_modifications" --install || return;

fi

# ------------------------------------------------------------------------------
# STAGE 4: N-RANDOM-MODELS CHECK -----------------------------------------------
# ------------------------------------------------------------------------------
# The frozen vectors take the defaults that stage 2 wrote into the working
# copies, so they are recomputed first (broad and held rows, then focused
# rows); then the scores and Figure 8.

if begin_stage 4 "N-random-models check"; then

  STEP_THREADS=4

  run_step stop nmodels_frozen_broad "${PYTHON:?}" "${GENERATE:?}" \
    --nmodels example2 || return;

  run_step stop nmodels_frozen run_mpi "${RANKS:?}" "${GENERATE:?}" \
    --nmodels-focused example2 --mpi || return;

  run_step go nmodels \
    env COCOA_ACCURACY_NMODELS_FIGURES="${RUN_FIGURES_DIR:?}" \
    "${PYTHON:?}" -m pytest -s -v "${ACCURACY:?}" -k nmodels || return;

fi

# ------------------------------------------------------------------------------
# STAGE 5: ACCURACY CHECKS -----------------------------------------------------
# ------------------------------------------------------------------------------
# The complete-model cost diagnostic: a base search on every rank, a
# refined search from it, its figure, the install and Table 17 (timed).

if begin_stage 5 "accuracy checks"; then

  STEP_THREADS="${TIMING_THREADS:?}"

  COST_POINT=largest

  SELECTION="${RUN_FIGURES_DIR:?}/native_integration_selection.txt"

  DIAGNOSTIC="${RUN_FIGURES_DIR:?}/accuracy_diagnostic"

  run_step go cost_dry_run "${PYTHON:?}" "${ACCURACY:?}" diagnose \
    --cost-point "${COST_POINT:?}" --native-selection "${SELECTION:?}" \
    --dry-run || return;

  run_step go cost_base --fresh "${RUN_DIR:?}/cost_base" \
    run_mpi "${RANKS:?}" "${ACCURACY:?}" diagnose --mpi \
    --cost-point "${COST_POINT:?}" --native-selection "${SELECTION:?}" \
    --output "${RUN_DIR:?}/cost_base" || return;

  run_step go cost_refined --fresh "${RUN_DIR:?}/cost_refined" \
    run_mpi "${COST_RANKS:?}" "${ACCURACY:?}" diagnose --mpi \
    --cost-point "${COST_POINT:?}" --refine-from "${RUN_DIR:?}/cost_base" \
    --native-selection "${SELECTION:?}" \
    --output "${RUN_DIR:?}/cost_refined" ${RECOMPUTE_OPTION} || return;

  run_step go cost_plot "${PYTHON:?}" "${ACCURACY:?}" diagnose \
    --replot "${RUN_DIR:?}/cost_refined" || return;

  run_step stop cost_install "${PYTHON:?}" "${ACCURACY:?}" diagnose \
    --install "${RUN_DIR:?}/cost_refined" --cost-point "${COST_POINT:?}" \
    --native-selection "${SELECTION:?}" || return;

  # the table of the search (Table 17), from the installed record
  run_step go cost_table "${PYTHON:?}" "${COST_TABLE:?}" \
    --record "${DIAGNOSTIC:?}/diagnostic.json" || return;

fi

# ------------------------------------------------------------------------------
# STAGE 6: LCDM VS W0WA --------------------------------------------------------
# ------------------------------------------------------------------------------
# Per probe: the w0wa check (preflight, timing, run), its setting written
# into the working copy of the w0wa example, the CosmoLike postprocessing
# scan, the LCDM baseline and the Table 1 column.

if begin_stage 6 "LCDM vs w0wa"; then

  # --retime requires the timing thread count
  STEP_THREADS="${TIMING_THREADS:?}"

  for PROBE in shear 3x2pt; do

    # the working copy of the w0wa example of the probe
    EXAMPLE="${YAMLS:?}/mcmc/EXAMPLE_MCMC3.yaml"

    if [ "${PROBE}" = "3x2pt" ]; then
      EXAMPLE="${YAMLS:?}/mcmc/EXAMPLE_MCMC4.yaml"
    fi

    run_step go "w0wa_preflight_${PROBE:?}" \
      run_mpi "${RANKS:?}" "${W0WA_SCRIPT:?}" \
      --probe "${PROBE:?}" --preflight --mpi \
      --output "${RUN_W0WA_DIR:?}" || return;

    run_step go "w0wa_retime_${PROBE:?}" "${PYTHON:?}" "${W0WA_SCRIPT:?}" \
      --probe "${PROBE:?}" --retime --output "${RUN_W0WA_DIR:?}" || return;

    run_step go "w0wa_run_${PROBE:?}" \
      run_mpi "${RANKS:?}" "${W0WA_SCRIPT:?}" \
      --probe "${PROBE:?}" --run --mpi --output "${RUN_W0WA_DIR:?}" \
      ${RECOMPUTE_OPTION} || return;

    run_step stop "w0wa_apply_${PROBE:?}" "${PYTHON:?}" "${W0WA_SCRIPT:?}" \
      --probe "${PROBE:?}" --apply-selection --output "${RUN_W0WA_DIR:?}" \
      --yaml "${EXAMPLE:?}" --write-yamls --change-log "${WORKING_LOG:?}" \
      || return;

    # the CosmoLike postprocessing scan at the 25 broad points (CAMB at the
    # MCMC setting), on the working copy written by w0wa_apply
    run_step go "w0wa_cosmolike_post_${PROBE:?}" \
      run_mpi "${RANKS:?}" "${W0WA_SCRIPT:?}" \
      --probe "${PROBE:?}" --cosmolike-postprocessing --mpi \
      --output "${RUN_W0WA_DIR:?}" ${RECOMPUTE_OPTION} || return;

    # the LCDM baseline on the broad w0wa points
    run_step go "w0wa_lcdm_baseline_${PROBE:?}" \
      "${PYTHON:?}" "${BASELINE:?}" \
      --probe "${PROBE:?}" --output "${RUN_W0WA_DIR:?}" --install || return;

    # the w0waCDM postprocessing column of Table 1 (timed)
    run_step go "w0wa_table1_${PROBE:?}" "${PYTHON:?}" "${TABLE1:?}" \
      --probe "${PROBE:?}" --output "${RUN_W0WA_DIR:?}" || return;

  done

fi

# ------------------------------------------------------------------------------
# STAGE 7: E5 ------------------------------------------------------------------
# ------------------------------------------------------------------------------
# EMUL2 against CAMB at the E5 points of each probe, on the working
# copies; the text records go to the run's figures/e5_<probe>/.

if begin_stage 7 "E5 EMUL2 versus CAMB"; then

  STEP_THREADS=4

  for PROBE in shear 3x2pt; do

    run_step go "e5_${PROBE:?}" --fresh "${RUN_DIR:?}/e5_${PROBE:?}" \
      run_mpi "${RANKS:?}" "${COMPARE:?}" \
      --probe "${PROBE:?}" --mpi --advisory \
      --output "${RUN_DIR:?}/e5_${PROBE:?}" || return;

    run_step stop "e5_publish_${PROBE:?}" "${PYTHON:?}" "${REGION:?}" \
      publish --kind e5 --probe "${PROBE:?}" \
      --run "${RUN_DIR:?}/e5_${PROBE:?}" || return;

  done

fi

# ------------------------------------------------------------------------------
# STAGE 8: FOM CONVERGENCE -----------------------------------------------------
# ------------------------------------------------------------------------------
# The FoM convergence screens at the Evaluate fiducial, only with
# --with-fisher; the text records go to fisher_reference/forecast_<probe>/.

if begin_stage 8 "FoM convergence"; then

  if [ "${WITH_FISHER}" = 1 ]; then

    STEP_THREADS=4

    for PROBE in shear 3x2pt; do

      run_step go "fom_${PROBE:?}" --fresh "${RUN_DIR:?}/fom_${PROBE:?}" \
        run_mpi "${RANKS:?}" "${FOM_SCRIPT:?}" --mpi \
        --probe "${PROBE:?}" --output "${RUN_DIR:?}/fom_${PROBE:?}" \
        || return;

      run_step stop "fom_publish_${PROBE:?}" "${PYTHON:?}" "${REGION:?}" \
        publish --kind fom --probe "${PROBE:?}" \
        --run "${RUN_DIR:?}/fom_${PROBE:?}" || return;

    done

  else

    echo "-- [8] the saved FoM records are used (--with-fisher recomputes)"

  fi

fi

# ------------------------------------------------------------------------------
# STAGE 9: PLOTS ---------------------------------------------------------------
# ------------------------------------------------------------------------------
# The figures drawn from the records of the earlier stages, written into
# the run's figures/ and w0wa_accuracy/.

if begin_stage 9 "plots"; then

  STEP_THREADS=4

  # the points of the native, w0wa, N-models and non-Limber checks
  run_step go plot_test_points "${PYTHON:?}" \
    "${DATA_VECTOR_DIR:?}/plot_test_points.py" \
    --output "${RUN_FIGURES_DIR:?}" || return;

  run_step go plot_nmodels_points "${PYTHON:?}" \
    "${DATA_VECTOR_DIR:?}/plot_nmodels_points.py" \
    --output "${RUN_FIGURES_DIR:?}" || return;

  run_step go plot_nonlimber_points "${PYTHON:?}" \
    "${DATA_VECTOR_DIR:?}/plot_nonlimber_points.py" \
    --output "${RUN_FIGURES_DIR:?}" || return;

  # the FAST-PT figure, drawn from its record
  run_step go plot_fastpt "${PYTHON:?}" "${SWEEP:?}" \
    "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.json" \
    "${RUN_FIGURES_DIR:?}/fastpt_grid_comparison.png" || return;

  # the LCDM points and contours and the w0wa Fisher of the run's copies
  run_step go plot_space "${PYTHON:?}" "${SPACE:?}" \
    --output "${RUN_FIGURES_DIR:?}/lcdm_w0wa_space.png" \
    --lcdm-points "${RUN_TESTS_DIR:?}/nmodels_focused_example2.npz" \
    --lcdm-contours "${FISHER_DIR:?}/3x2pt/lcdm_accuracy_contours.json" \
    --fisher "${FISHER_DIR:?}/mcmc_w0wa/3x2pt" || return;

  # the w0wa record of stage 6, with the N-models scores of stage 4
  run_step go plot_w0wa_record "${PYTHON:?}" "${W0WA_SCRIPT:?}" \
    --probe 3x2pt --plot --output "${RUN_W0WA_DIR:?}" || return;

  run_step go plot_lcdm_w0wa "${PYTHON:?}" \
    "${DATA_VECTOR_DIR:?}/plot_lcdm_w0wa_accuracy.py" \
    --w0wa-record "${RUN_W0WA_DIR:?}/3x2pt/results.json" \
    --output "${RUN_W0WA_DIR:?}/3x2pt/lcdm_w0wa_accuracy.png" || return;

  # the CosmoLike postprocessing figure from the stage 6 records
  run_step go plot_cosmolike_post "${PYTHON:?}" "${POST:?}" \
    --records "${RUN_W0WA_DIR:?}" --output "${RUN_W0WA_DIR:?}" || return;

fi

# A NAME given to --from-step that no step matched reran nothing.
if [ -n "${FROM_STEP}" ]; then
  if [ "${REACHED_FROM}" = 0 ]; then
    error "NO STEP NAMED ${FROM_STEP}"
    return 1
  fi
fi

# ------------------------------------------------------------------------------
# END OF A RUN -----------------------------------------------------------------
# ------------------------------------------------------------------------------
# The settings in which the working copies differ from the baseline yamls
# go to recommended_settings.tsv; the failed steps are those with a
# non-zero status in summary.txt and no marker.

END_STATUS=0

# --compare-yamls writes the differences into recommended_settings.tsv;
# ( ) runs it in a subshell with the step settings
( step_environment; "${PYTHON:?}" "${SETTINGS:?}" \
  --compare-yamls "${YAMLS:?}" --output "${SETTINGS_LOG:?}" \
  --change-log "${WORKING_LOG:?}" ) \
  || { error "PYTHON ${SETTINGS} --compare-yamls"; return 1; }

FAILED=""

# IFS=tab: read splits each summary line at the tabs (-r keeps a \ as it
# is); the header line and the lines that start with # are skipped
while IFS="	" read -r STAGE STEP STATUS SECONDS; do

  case "${STAGE}" in
    stage|"#"*)
      continue
      ;;
  esac

  if [ "${STATUS}" != 0 ]; then
    if [ ! -f "${RUN_DIR:?}/markers/${STEP}" ]; then
      FAILED="${FAILED} ${STEP}"
    fi
  fi

done < "${SUMMARY:?}"

echo "RUN FOLDER: ${RUN_DIR}"
echo "SUMMARY: ${SUMMARY}"
echo "SETTINGS: ${SETTINGS_LOG}"

if [ -n "${FAILED}" ]; then
  echo "FAILED STEPS:${FAILED}"
  END_STATUS=1
fi

# The records of a run go into tests/ with publish_run.sh (README).

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------

# The status of the last command is the status of the sourced script:
# unset_all forgets everything defined here and returns END_STATUS.
unset_all "${END_STATUS}"
