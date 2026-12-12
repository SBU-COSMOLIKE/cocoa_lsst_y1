#!/bin/bash
# ------------------------------------------------------------------------------
# run_end_to_end.sh: the lsst_y1 end-to-end test run. It runs every step of
# tests/data_vector/README.md in a fixed order, with committed scripts only.
# It writes only into projects/lsst_y1/chains/mpi_accuracy/<run>/.
# Run it locally or under SLURM from the activated Cocoa/ folder
# (source start_cocoa.sh first):
#
#   bash projects/lsst_y1/tests/data_vector/run_end_to_end.sh [options]
#   sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch [options]
#
# Options:
#   --dry-run               build no model; check every step, count failures
#   --resume DIR            continue run folder DIR (unfinished steps only)
#   --from-step NAME        with --resume: rerun step NAME even if it succeeded
#   --with-fisher           compute the Fisher matrices and FoM screens again
#   --recompute-references  recompute every stored reference and receipt stage
#
# Environment (all optional):
#   COCOA_RANKS, COCOA_THREADS  MPI ranks, OpenMP threads per rank (2, 5)
#   COCOA_NATIVE_RANKS          native-scan ranks (COCOA_RANKS, at least 2)
#   COCOA_RUN_NAME              name of a new run folder (local-<date>-<pid>)
#   LAST_STAGE                  last stage to run (9)
#   DRY_RUN, RUN_FISHER, RECOMPUTE_REFERENCES  =1: the options above
#   RECOMPUTE_FISHER_SUMMARIES  =1: recompute the N-models, E5, TATT summaries
#
# Stages:
#   0  checks: baseline yamls, unit tests, w0wa replays, reference store
#   1  samples: missing TATT Fisher summaries, focused redraws and pins
#   2  selections: non-Limber, native, Limber, radial, bias study, grids
#   3  fiducial checks: pytest, FAST-PT, photo-z, HMCode2020 against EE2
#   4  the N-random-models check and its figure
#   5  the complete-model cost diagnostic and its table
#   6  LCDM against w0wa per probe, CosmoLike postprocessing, Table 1
#   7  E5: EMUL2 against CAMB, cosmic shear and 3x2pt
#   8  FoM convergence screens (only with --with-fisher)
#   9  the plot scripts on the new records
#
# A failing step of stages 0-1 or a failing writer stops the run; a failing
# test is recorded and the run goes on. The run never commits. Working
# copies, published files, the reference store, receipts, resume, dry run:
# tests/data_vector/README.md, "Running the tests" and the cluster FAQs.
#
# Errors are handled the Cocoa way: every command that must succeed carries
# its own `|| { error "..."; return 1; }`, and the script sets no shell
# option. The run itself is a subshell (last lines of this file), so
# sourcing the script never closes or changes the caller's shell.
# ------------------------------------------------------------------------------

# unset_env_funcs: forget every function defined below. A sourced script
# shares the caller's shell, so its functions would leak into it. The run's
# variables need no unset: they live only in the run's subshell.
unset_env_funcs () {
  unset -f error cdfolder
  unset -f read_options read_placement make_run_folder
  unset -f take_lock take_project_lock
  unset -f set_threads_and_mpi use_threads at_most set_launcher run_mpi
  unset -f marker_get revision write_marker
  unset -f begin_stage fisher_on needs fresh force writes inputs check
  unset -f must_run run_step dry_only
  unset -f receipt_state receipts_state pack_yamls unpack_yamls
  unset -f stage_checks stage_samples stage_selections stage_fiducial_checks
  unset -f stage_nmodels stage_accuracy_checks stage_lcdm_w0wa stage_e5
  unset -f stage_fom_convergence stage_plots
  unset -f finish_run run_end_to_end
  unset -f unset_env_funcs
}

# unset_all: the single cleanup entry point: functions, then itself. It
# returns its argument (the run's status), so the script ends with it.
unset_all () {
  unset_env_funcs
  unset -f unset_all
  return "${1:-0}"
}

# error MESSAGE...: print the failing step on stderr, one line per argument.
# The caller then returns a non-zero status.
error () {
  printf '%s\n' "$@" >&2
}

# cdfolder: cd that reports the target on failure.
cdfolder () {
  cd "${1:?}" 2>"/dev/null" || { error "CD FOLDER: ${1}"; return 1; }
}

# Every helper that can stop the run returns non-zero, and its caller hands
# that status up with `|| return;`. A return without a number returns the
# status of the command that just failed: 2 for a usage error, the step's
# own status for a failed writer.

# ------------------------------------------------------------------------------
# OPTIONS AND PLACEMENT --------------------------------------------------------
# ------------------------------------------------------------------------------

# read_options ARGS...: the options of the command line and the environment.
read_options () {
  USAGE="Usage: run_end_to_end.sh [--dry-run] [--resume RUN_FOLDER [--from-step NAME]] [--recompute-references] [--with-fisher]"

  DRY_RUN="${DRY_RUN:-0}"

  RESUME=""

  FROM_STEP=""

  # empty or --recompute-references; unquoted, it expands to zero or one word
  RECOMPUTE_OPTION=""

  case "${RECOMPUTE_REFERENCES:-0}" in
    0)
      ;;
    1)
      RECOMPUTE_OPTION="--recompute-references"
      ;;
    *)
      error "RECOMPUTE_REFERENCES=${RECOMPUTE_REFERENCES} is not 0 or 1"
      return 2
      ;;
  esac

  # 1 recomputes the Fisher matrices and FoMs; 0 reuses the saved records
  WITH_FISHER="${RUN_FISHER:-0}"

  case "${WITH_FISHER}" in
    0|1)
      ;;
    *)
      error "RUN_FISHER=${RUN_FISHER} is not 0 or 1"
      return 2
      ;;
  esac

  # The run writes no project yaml, so APPLY_SELECTED_SETTINGS is refused.
  if [ -n "${APPLY_SELECTED_SETTINGS:-}" ] && [ "${APPLY_SELECTED_SETTINGS}" != 0 ]; then
    error "APPLY_SELECTED_SETTINGS is not an option: the run writes no yaml; apply its" \
      "recommended_settings.tsv with apply_selected_settings.py --from-report"
    return 2
  fi

  while [ "${#}" -gt 0 ]; do
    case "${1}" in
      --dry-run)
        DRY_RUN=1
        shift
        ;;
      --resume)
        RESUME="${2:?${USAGE}}"
        shift 2
        ;;
      --from-step)
        FROM_STEP="${2:?${USAGE}}"
        shift 2
        ;;
      --recompute-references)
        RECOMPUTE_OPTION="--recompute-references"
        shift
        ;;
      --with-fisher)
        WITH_FISHER=1
        shift
        ;;
      *)
        error "${USAGE}"
        return 2
        ;;
    esac
  done

  if [ -n "${FROM_STEP}" ] && [ -z "${RESUME}" ]; then
    error "--from-step needs --resume RUN_FOLDER"
    return 2
  fi
}

# read_placement: the Cocoa/ folder, the environment, the interpreter, the
# rank and thread counts, and the folders of the tests.
read_placement () {
  if [ ! -f projects/lsst_y1/tests/data_vector/run_end_to_end.sh ]; then
    error "Run this script from the Cocoa/ folder"
    return 2
  fi

  : "${ROOTDIR:?Source start_cocoa.sh first}"

  : "${CONDA_PREFIX:?Activate the Cocoa Conda environment first}"

  if [ ! -x "${CONDA_PREFIX:?}/bin/mpirun" ]; then
    error "NO EXECUTABLE ${CONDA_PREFIX}/bin/mpirun"
    return 1
  fi

  # Python of the .local environment (it finds Cobaya); mpirun of Conda
  PYTHON="${ROOTDIR:?}/.local/bin/python"

  if [ ! -x "${PYTHON:?}" ]; then
    error "NO EXECUTABLE ${PYTHON}"
    return 1
  fi

  RANKS="${COCOA_RANKS:-2}"

  THREADS="${COCOA_THREADS:-5}"

  # Timed steps use shared_test_units.common TIMING_OMP_THREADS; tail keeps
  # the last line (it skips any import notice).
  TIMING_THREADS="$(PYTHONPATH="${PWD}/external_modules/code/cosmolike_core:${PYTHONPATH:-}" \
    "${PYTHON:?}" -c 'from shared_test_units.common import TIMING_OMP_THREADS; print(TIMING_OMP_THREADS)')" \
    || { error "PYTHON: TIMING_OMP_THREADS of shared_test_units.common"; return 1; }

  TIMING_THREADS="$(printf '%s\n' "${TIMING_THREADS}" | tail -n 1)"

  NATIVE_RANKS="${COCOA_NATIVE_RANKS:-${RANKS}}"

  # the native scan's MPI mode needs at least two ranks (one coordinates)
  if [ "${NATIVE_RANKS}" -lt 2 ]; then
    echo "COCOA_NATIVE_RANKS=${NATIVE_RANKS} raised to 2: the native scan needs two MPI ranks"
    NATIVE_RANKS=2
  fi

  RUN_NAME="${COCOA_RUN_NAME:-local-$(date +%Y%m%d-%H%M%S)-$$}"

  LAST_STAGE="${LAST_STAGE:-9}"

  T="projects/lsst_y1/tests"

  D="${T:?}/data_vector"

  F="${D:?}/figures"

  CORE_DIR="external_modules/code/cosmolike_core"
}

# ------------------------------------------------------------------------------
# RUN FOLDER -------------------------------------------------------------------
# ------------------------------------------------------------------------------

# make_run_folder: a new run gets a new folder; --resume continues an
# existing one. A dry run always writes its own new folder and reads the
# markers of --resume.
make_run_folder () {
  local ITEM

  OUTPUT_ROOT="${PWD}/projects/lsst_y1/chains/mpi_accuracy"

  mkdir -p "${OUTPUT_ROOT:?}" || { error "MKDIR ${OUTPUT_ROOT}"; return 1; }

  if [ -n "${RESUME}" ]; then

    if [ ! -d "${RESUME}/markers" ]; then
      error "${RESUME} is not a run folder of this script (no markers/)"
      return 2
    fi

    RESUME="$(cd "${RESUME:?}" && pwd)" || { error "CD FOLDER: ${RESUME}"; return 1; }

  fi

  if [ "${DRY_RUN}" = 1 ]; then

    RUN_DIR="${OUTPUT_ROOT:?}/dryrun-$(date +%Y%m%d-%H%M%S)-$$"

    mkdir "${RUN_DIR:?}" "${RUN_DIR:?}/logs" "${RUN_DIR:?}/markers" \
      || { error "MKDIR ${RUN_DIR}"; return 1; }

  elif [ -n "${RESUME}" ]; then

    RUN_DIR="${RESUME:?}"

    RUN_NAME="$(basename "${RUN_DIR:?}")"

  else

    RUN_DIR="${OUTPUT_ROOT:?}/${RUN_NAME:?}"

    mkdir "${RUN_DIR:?}" "${RUN_DIR:?}/logs" "${RUN_DIR:?}/markers" \
      || { error "MKDIR ${RUN_DIR}"; return 1; }

  fi

  MARKER_DIR="${RUN_DIR:?}/markers"

  if [ -n "${RESUME}" ]; then
    MARKER_DIR="${RESUME:?}/markers"
  fi

  SUMMARY="${RUN_DIR:?}/summary.txt"

  if [ ! -f "${SUMMARY:?}" ]; then
    printf 'stage\tstep\tstatus\tseconds\n' > "${SUMMARY:?}" \
      || { error "WRITE ${SUMMARY}"; return 1; }
  fi

  # one line per invocation: whether it recomputes the stored references
  RECOMPUTE_TEXT="no"

  if [ -n "${RECOMPUTE_OPTION}" ]; then
    RECOMPUTE_TEXT="yes"
  fi

  # the settings report (written at the end) and the working-copy change log
  SETTINGS_LOG="${RUN_DIR:?}/recommended_settings.tsv"

  WORKING_LOG="${RUN_DIR:?}/working_changes.tsv"

  if [ -n "${RESUME}" ]; then

    # a folder without apply_mode "no" cannot be resumed
    RESUMED_MODE="yes"

    if [ -f "${RESUME:?}/apply_mode" ]; then
      RESUMED_MODE="$(cat "${RESUME:?}/apply_mode")" \
        || { error "READ ${RESUME}/apply_mode"; return 1; }
    fi

    if [ "${RESUMED_MODE}" != "no" ]; then
      error "${RESUME} was started in the former apply mode; start a new run"
      return 2
    fi

  fi

  # The working copies, made once per run folder (COCOA_TEST_YAMLS)
  YAMLS="${RUN_DIR:?}/yamls"

  if [ "${DRY_RUN}" = 1 ] && [ -n "${RESUME}" ] && [ -d "${RESUME}/yamls" ]; then
    # a dry run of --resume reads the run's working copies
    YAMLS="${RESUME:?}/yamls"
  elif [ "${DRY_RUN}" != 1 ] && [ -n "${RESUME}" ] && [ ! -d "${YAMLS}" ]; then
    error "${RESUME} has no working copies (yamls/); start a new run"
    return 2
  fi

  if [ ! -d "${YAMLS:?}" ]; then
    cp -R "${T:?}/baseline_yamls" "${YAMLS:?}" \
      || { error "CP FOLDER ${T}/baseline_yamls on ${YAMLS}"; return 1; }
  fi

  export COCOA_TEST_YAMLS="${YAMLS:?}"

  # The run's copies of the published files, made once per run folder;
  # COCOA_TEST_RUN makes every test script read and write them.
  RT="${RUN_DIR:?}/tests"

  if [ "${DRY_RUN}" = 1 ]; then

    # a dry run reads the committed files: no copy, no COCOA_TEST_RUN
    RT="${PWD}/${T:?}"

  elif [ -n "${RESUME}" ] && [ ! -d "${RT}" ]; then

    error "${RESUME} has no copies of the published files (tests/); start a new run"
    return 2

  elif [ ! -d "${RT:?}" ]; then

    # git status of tests/ before the run, compared at the end
    git -C "${T:?}" status --porcelain -- . > "${RUN_DIR:?}/tests_status_before.txt" \
      || { error "GIT STATUS of ${T}"; return 1; }

    mkdir -p "${RT:?}/data_vector" || { error "MKDIR ${RT}/data_vector"; return 1; }

    for ITEM in frozen manifest_sha256.json fisher_reference nmodels_focused_example2.npz \
        data_vector/figures data_vector/w0wa_accuracy; do

      if [ -e "${T:?}/${ITEM:?}" ]; then
        cp -R "${T:?}/${ITEM:?}" "${RT:?}/${ITEM:?}" \
          || { error "CP ${T}/${ITEM} on ${RT}/${ITEM}"; return 1; }
      fi

    done

  fi

  if [ "${DRY_RUN}" != 1 ]; then
    export COCOA_TEST_RUN="${RUN_DIR:?}"
  fi

  RD="${RT:?}/data_vector"

  RF="${RD:?}/figures"

  # the folder of every w0wa record of the run
  W0WA_OUT="${RD:?}/w0wa_accuracy"

  printf 'no\n' > "${RUN_DIR:?}/apply_mode" \
    || { error "WRITE ${RUN_DIR}/apply_mode"; return 1; }

  printf '# %s recompute-references: %s\n' \
    "$(date +%Y-%m-%dT%H:%M:%S)" "${RECOMPUTE_TEXT}" >> "${SUMMARY:?}" \
    || { error "WRITE ${SUMMARY}"; return 1; }

  echo "Run folder: ${RUN_DIR} (working copies of the yamls: ${YAMLS})"
}

# ------------------------------------------------------------------------------
# PROJECT LOCK -----------------------------------------------------------------
# ------------------------------------------------------------------------------

# take_lock: true when this run now owns the lock (mkdir is atomic).
take_lock () {
  if mkdir "${LOCK_DIR:?}" 2>/dev/null; then

    printf 'host %s\npid %s\nrun %s\nstarted %s\n' "${THIS_HOST}" "$$" "${RUN_NAME}" \
      "$(date +%Y-%m-%dT%H:%M:%S)" > "${LOCK_DIR:?}/owner.txt"

    return 0

  fi

  return 1
}

# take_project_lock: one run per project at a time; the dry run takes no
# lock.
take_project_lock () {
  LOCK_DIR="${PWD}/projects/lsst_y1/chains/.uofa_project_test.lock"

  THIS_HOST="$(uname -n)"

  if [ "${DRY_RUN}" = 1 ]; then
    return 0
  fi

  if ! take_lock; then

    OWNER_HOST="$(awk '$1 == "host" { print $2 }' "${LOCK_DIR:?}/owner.txt" 2>/dev/null || true)"

    OWNER_PID="$(awk '$1 == "pid" { print $2 }' "${LOCK_DIR:?}/owner.txt" 2>/dev/null || true)"

    # remove a lock of this host whose process is gone (kill -0 tests that)
    if [ "${OWNER_HOST}" = "${THIS_HOST}" ] && [ -n "${OWNER_PID}" ] \
        && ! kill -0 "${OWNER_PID}" 2>/dev/null; then

      echo "Removing the stale lock of process ${OWNER_PID} on ${THIS_HOST}"

      rm -rf "${LOCK_DIR:?}" || { error "RM ${LOCK_DIR}"; return 1; }

    fi

    if ! take_lock; then
      error "Another run of this project holds ${LOCK_DIR}:"
      cat "${LOCK_DIR:?}/owner.txt" >&2 || true
      error "Remove the folder by hand only after checking that its run ended."
      return 2
    fi

  fi

  # The lock goes when the run ends. bash runs no EXIT trap on TERM or INT
  # (a SLURM time limit, a kill), hence the two other traps. Their exit ends
  # the run's subshell only, never the caller's shell.
  trap 'rm -rf "${LOCK_DIR:?}"' EXIT

  trap 'rm -rf "${LOCK_DIR:?}"; exit 143' TERM

  trap 'rm -rf "${LOCK_DIR:?}"; exit 130' INT
}

# ------------------------------------------------------------------------------
# THREADS AND MPI --------------------------------------------------------------
# ------------------------------------------------------------------------------

# set_threads_and_mpi: one thread per BLAS-like library, OpenMP binding.
set_threads_and_mpi () {
  # PYTHONPATH and LD_LIBRARY_PATH stay as start_cocoa.sh sets them
  # (exported even when empty: later lines expand them)
  export PYTHONPATH="${PYTHONPATH:-}" LD_LIBRARY_PATH="${LD_LIBRARY_PATH:-}"

  export COBAYA_NOMPI=1 OMP_DYNAMIC=FALSE OMP_PLACES=cores

  export OPENBLAS_NUM_THREADS=1 OPENBLAS_DEFAULT_NUM_THREADS=1

  export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1

  export NUMEXPR_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

  unset OMPI_MCA_btl_tcp_if_include

  SYSTEM="$(uname -s)"

  if [ "${SYSTEM}" = "Darwin" ]; then
    export OMP_PROC_BIND=disabled
  else
    export OMP_PROC_BIND=close
  fi
}

# use_threads N: N OpenMP threads per process for the next steps.
use_threads () {
  export OMP_NUM_THREADS="${1:?}" OMP_THREAD_LIMIT="${1:?}" COCOA_TEST_OMP_THREADS="${1:?}"
}

# at_most N: the smaller of N and the scaling rank count.
at_most () {
  if [ "${1:?}" -lt "${RANKS:?}" ]; then
    echo "${1}"
  else
    echo "${RANKS}"
  fi
}

# set_launcher R: the mpirun command of R ranks in the array LAUNCHER.
set_launcher () {
  LAUNCHER=("${CONDA_PREFIX:?}/bin/mpirun" -n "${1:?}" --oversubscribe)

  if [ "${SYSTEM}" = "Darwin" ]; then
    LAUNCHER=("${LAUNCHER[@]}" --bind-to none)
  else
    LAUNCHER=("${LAUNCHER[@]}" --mca pml ob1 --mca btl vader,tcp,self
      --mca mpi_yield_when_idle 1 --bind-to core --map-by "numa:pe=${OMP_NUM_THREADS}")
  fi

  LAUNCHER=("${LAUNCHER[@]}"
    -x PATH -x LD_LIBRARY_PATH -x PYTHONPATH -x CONDA_PREFIX -x ROOTDIR
    -x COBAYA_NOMPI -x COCOA_TEST_OMP_THREADS -x OMP_NUM_THREADS
    -x OMP_THREAD_LIMIT -x OMP_DYNAMIC -x OMP_PROC_BIND -x OMP_PLACES
    -x OPENBLAS_NUM_THREADS -x OPENBLAS_DEFAULT_NUM_THREADS
    -x MKL_NUM_THREADS -x VECLIB_MAXIMUM_THREADS -x BLIS_NUM_THREADS
    -x NUMEXPR_NUM_THREADS -x TF_NUM_INTRAOP_THREADS -x TF_NUM_INTEROP_THREADS
    -x COCOA_TEST_YAMLS -x COCOA_TEST_RUN)
}

# run_mpi R SCRIPT ARGS...: the script under mpi4py on R ranks.
run_mpi () {
  set_launcher "${1:?}"

  shift

  "${LAUNCHER[@]}" "${PYTHON:?}" -m mpi4py "$@"
}

# ------------------------------------------------------------------------------
# MARKERS ----------------------------------------------------------------------
# ------------------------------------------------------------------------------

# marker_get STEP KEY: a value of the step's marker (empty when absent).
marker_get () {
  if [ -f "${MARKER_DIR:?}/${1:?}" ]; then
    awk -v key="${2:?}" '$1 == key { print $2; exit }' "${MARKER_DIR:?}/${1:?}"
  fi
}

# revision DIR: the git commit of DIR, with +dirty when files changed.
revision () {
  local COMMIT

  COMMIT="$(git -C "${1:?}" rev-parse HEAD 2>/dev/null || echo unknown)"

  if [ "${COMMIT}" != "unknown" ] && ! git -C "${1:?}" diff --quiet HEAD 2>/dev/null; then
    COMMIT="${COMMIT}+dirty"
  fi

  echo "${COMMIT}"
}

# write_marker STEP STATUS: the next sequence number, then the marker.
write_marker () {
  local SEQUENCE=0

  if [ -f "${MARKER_DIR:?}/sequence" ]; then
    SEQUENCE="$(cat "${MARKER_DIR:?}/sequence")" \
      || { error "READ ${MARKER_DIR}/sequence"; return 1; }
  fi

  SEQUENCE=$((SEQUENCE + 1))

  echo "${SEQUENCE}" > "${MARKER_DIR:?}/sequence" \
    || { error "WRITE ${MARKER_DIR}/sequence"; return 1; }

  printf 'step %s\nstatus %s\nend %s\nsequence %s\nproject %s\ncore %s\n' \
    "${1:?}" "${2:?}" "$(date +%Y-%m-%dT%H:%M:%S)" "${SEQUENCE}" \
    "$(revision projects/lsst_y1)" "$(revision "${CORE_DIR:?}")" > "${MARKER_DIR:?}/${1:?}" \
    || { error "WRITE ${MARKER_DIR}/${1}"; return 1; }
}

# ------------------------------------------------------------------------------
# STEPS, INPUTS AND DRY-RUN CHECKS ---------------------------------------------
# ------------------------------------------------------------------------------

# begin_stage N TITLE: true when stage N is at most LAST_STAGE.
begin_stage () {
  STAGE_NUMBER="${1:?}"

  if [ "${1:?}" -gt "${LAST_STAGE:?}" ]; then
    echo "== stage ${1}: ${2} (after LAST_STAGE, skipped)"
    return 1
  fi

  echo "== stage ${1}: ${2}"

  return 0
}

# fisher_on STAGE: true with --with-fisher; otherwise prints that the
# stage reuses the saved Fisher and FoM records (in a dry run too).
fisher_on () {
  if [ "${WITH_FISHER}" = 1 ]; then
    return 0
  fi

  echo "-- [${1}] skipped: the saved Fisher and FoM records are reused (--with-fisher or RUN_FISHER=1 recomputes them)"

  return 1
}

# needs STEP...: the next run_step reads the output of these steps.
needs () {
  STEP_NEEDS="$*"
}

# fresh FOLDER...: the next run_step writes these new folders; a rerun
# renames an existing one to <folder>.attempt-<n> first.
fresh () {
  STEP_FRESH="$*"
}

# force REASON: the next run_step runs even when its marker says done
# (steps before --from-step still follow --from-step).
force () {
  STEP_FORCE="$*"
}

# writes STEP FILE...: the step writes these files (dry-run notes).
writes () {
  local STEP="${1:?}"
  local FILE

  shift

  for FILE in "$@"; do
    PRODUCED="${PRODUCED}${FILE}=${STEP}
"
  done
}

# inputs FILE...: every file must exist, or an earlier step writes it.
inputs () {
  local FILE
  local WRITER

  for FILE in "$@"; do

    if [ -e "${FILE:?}" ]; then
      continue
    fi

    WRITER="$(printf '%s' "${PRODUCED}" | awk -F'=' -v p="${FILE:?}" '$1 == p { print $2; exit }')" \
      || { error "AWK (the writer of ${FILE})"; return 1; }

    if [ -n "${WRITER}" ]; then
      echo "   input ${FILE}: written by step ${WRITER}"
    elif [ "${DRY_RUN}" = 1 ]; then
      echo "   MISSING input ${FILE}"
      FAILURES=$((FAILURES + 1))
    else
      error "Missing input ${FILE}"
      return 2
    fi

  done
}

# check [--records STEP] [--expect TEXT] COMMAND...: dry run only; the command
# must succeed (and print TEXT). With --records a failure is "out of date".
# The log's last lines are shown through tail | sed: a pipeline reports only
# its last command, so PIPESTATUS (one status per command, "0 0" when both
# succeed) is tested.
check () {
  local RECORDS=""
  local EXPECT=""
  local LOG
  local STATUS

  if [ "${1:?}" = "--records" ]; then
    RECORDS="${2:?}"
    shift 2
  fi

  if [ "${1:?}" = "--expect" ]; then
    EXPECT="${2:?}"
    shift 2
  fi

  if [ "${DRY_RUN}" != 1 ]; then
    return 0
  fi

  CHECK_COUNT=$((CHECK_COUNT + 1))

  LOG="${RUN_DIR:?}/logs/check-${CHECK_COUNT}.log"

  "$@" > "${LOG:?}" 2>&1
  STATUS="${?}"

  if [ "${STATUS}" = 0 ] && [ -n "${EXPECT}" ] && ! grep -q -F -e "${EXPECT}" "${LOG:?}"; then
    STATUS="no '${EXPECT}' in the output"
  fi

  if [ "${STATUS}" = 0 ]; then

    echo "   check ${CHECK_COUNT} ok: $*"

  elif [ -n "${RECORDS}" ]; then

    echo "   check ${CHECK_COUNT}: records out of date (status ${STATUS}; step ${RECORDS}"
    echo "     rewrites them): $*"
    echo "     log: ${LOG}"

    tail -n 2 "${LOG:?}" | sed 's/^/     | /'

    if [ "${PIPESTATUS[*]}" != "0 0" ]; then
      error "TAIL ${LOG}"
      return 1
    fi

    OUT_OF_DATE=$((OUT_OF_DATE + 1))

  else

    echo "   CHECK ${CHECK_COUNT} FAILED (status ${STATUS}): $*"
    echo "     log: ${LOG}"

    tail -n 5 "${LOG:?}" | sed 's/^/     | /'

    if [ "${PIPESTATUS[*]}" != "0 0" ]; then
      error "TAIL ${LOG}"
      return 1
    fi

    FAILURES=$((FAILURES + 1))

  fi
}

# must_run STEP DEPENDENCIES: sets REASON and returns 0 when the step has to
# run, 1 when it does not, 2 on an error that stops the run.
must_run () {
  local NAME="${1:?}"
  local DEPENDENCIES="${2}"
  local STATUS
  local SEQUENCE
  local DEPENDENCY
  local LATER

  if [ -n "${FROM_STEP}" ] && [ "${REACHED_FROM}" = 0 ]; then

    if [ "${NAME}" = "${FROM_STEP}" ]; then
      REACHED_FROM=1
      REASON="--from-step"
      return 0
    fi

    if [ ! -f "${MARKER_DIR:?}/${NAME:?}" ]; then
      error "--from-step ${FROM_STEP}: the earlier step ${NAME} has no marker in" \
        "${MARKER_DIR} (or ${FROM_STEP} is not a step of this script)"
      return 2
    fi

    REASON="before --from-step"

    return 1

  fi

  STATUS="$(marker_get "${NAME:?}" status)" \
    || { error "READ the marker of ${NAME}"; return 2; }

  if [ -z "${STATUS}" ]; then
    REASON="no marker"
    return 0
  fi

  if [ "${STATUS}" != 0 ]; then
    REASON="its marker holds status ${STATUS}"
    return 0
  fi

  SEQUENCE="$(marker_get "${NAME:?}" sequence)" \
    || { error "READ the marker of ${NAME}"; return 2; }

  for DEPENDENCY in ${DEPENDENCIES}; do

    LATER="$(marker_get "${DEPENDENCY:?}" sequence)" \
      || { error "READ the marker of ${DEPENDENCY}"; return 2; }

    if [ -n "${LATER}" ] && [ "${LATER}" -gt "${SEQUENCE}" ]; then
      REASON="${DEPENDENCY} finished after it"
      return 0
    fi

  done

  REASON="done"

  return 1
}

# run_step KIND NAME COMMAND...: run one step (print it in a dry run). KIND
# setup and apply (writers) stop the run on failure; test records it.
run_step () {
  local KIND="${1:?}"
  local NAME="${2:?}"

  shift 2

  local DEPENDENCIES="${SETUP_STEPS}"
  local NEEDED="${STEP_NEEDS}"

  if [ "${KIND}" = "setup" ]; then
    SETUP_STEPS="${SETUP_STEPS} ${NAME}"
  else
    DEPENDENCIES="${DEPENDENCIES} ${NEEDED} ${STANDING_NEEDS}"
  fi

  local FOLDERS="${STEP_FRESH}"
  local FORCED="${STEP_FORCE}"

  STEP_NEEDS=""
  STEP_FRESH=""
  STEP_FORCE=""

  local WORD

  for WORD in "$@"; do
    case "${WORD}" in
      projects/*.py)
        if [ ! -f "${WORD}" ]; then
          echo "   MISSING script ${WORD}"
          FAILURES=$((FAILURES + 1))
        fi
        ;;
    esac
  done

  local SHOWN="$*"

  if [ "${1:?}" = "run_mpi" ]; then
    # print the mpirun line that runs
    set_launcher "${2:?}"
    SHOWN="${LAUNCHER[*]} ${PYTHON} -m mpi4py ${*:3}"
  fi

  # A forced step runs unless it comes before --from-step. must_run returns
  # 1 for a step that does not run and 2 for an error.
  local MUST

  if [ -n "${FORCED}" ] && { [ -z "${FROM_STEP}" ] || [ "${REACHED_FROM}" = 1 ]; }; then

    REASON="${FORCED}"

  else

    must_run "${NAME}" "${DEPENDENCIES}"
    MUST="${?}"

    if [ "${MUST}" = 2 ]; then
      return 2
    fi

    if [ "${MUST}" != 0 ]; then
      echo "-- [${STAGE_NUMBER}] ${NAME} (${REASON}, not rerun): ${SHOWN}"
      return 0
    fi

  fi

  echo "-- [${STAGE_NUMBER}] ${NAME} (${REASON}): ${SHOWN}"

  if [ "${DRY_RUN}" = 1 ]; then
    return 0
  fi

  local STEP

  if [ "${KIND}" = "apply" ]; then

    for STEP in ${NEEDED}; do

      if [ "$(marker_get "${STEP:?}" status)" != 0 ]; then

        echo "   skipped: ${STEP} has not succeeded; --resume runs it later"

        printf '%s\t%s\tskipped\t0\n' "${STAGE_NUMBER}" "${NAME}" >> "${SUMMARY:?}" \
          || { error "WRITE ${SUMMARY}"; return 1; }

        return 0

      fi

    done

  fi

  local FOLDER
  local ATTEMPT

  for FOLDER in ${FOLDERS}; do

    if [ -e "${FOLDER:?}" ]; then

      ATTEMPT=1

      while [ -e "${FOLDER:?}.attempt-${ATTEMPT}" ]; do
        ATTEMPT=$((ATTEMPT + 1))
      done

      mv "${FOLDER:?}" "${FOLDER:?}.attempt-${ATTEMPT}" \
        || { error "MV ${FOLDER} to ${FOLDER}.attempt-${ATTEMPT}"; return 1; }

    fi

  done

  local START
  local STATUS

  START="$(date +%s)"

  printf '== %s ==\n' "$(date +%Y-%m-%dT%H:%M:%S)" >> "${RUN_DIR:?}/logs/${NAME:?}.log" \
    || { error "WRITE ${RUN_DIR}/logs/${NAME}.log"; return 1; }

  # PIPESTATUS[0]: the status of the step itself, not of tee
  "$@" 2>&1 | tee -a "${RUN_DIR:?}/logs/${NAME:?}.log"
  STATUS="${PIPESTATUS[0]}"

  write_marker "${NAME}" "${STATUS}" || return;

  printf '%s\t%s\t%s\t%s\n' "${STAGE_NUMBER}" "${NAME}" "${STATUS}" \
    "$(($(date +%s) - START))" >> "${SUMMARY:?}" \
    || { error "WRITE ${SUMMARY}"; return 1; }

  if [ "${STATUS}" = 0 ]; then
    return 0
  fi

  if [ "${KIND}" = "setup" ] || [ "${KIND}" = "apply" ]; then
    error "Step ${NAME} failed (status ${STATUS}); see ${RUN_DIR}/logs/${NAME}.log." \
      "After the fix: bash ${D}/run_end_to_end.sh --resume ${RUN_DIR}"
    return "${STATUS}"
  fi

  error "Step ${NAME} failed (status ${STATUS}); the run goes on."

  return 0
}

# dry_only: true in a dry run; its fixtures and outputs go to RUN/dry/.
dry_only () {
  [ "${DRY_RUN}" = 1 ]
}

# ------------------------------------------------------------------------------
# STAGE 0: CHECKS --------------------------------------------------------------
# ------------------------------------------------------------------------------

stage_checks () {
  use_threads 4

  # The baseline yamls of the tests: a missing copy or pinned key stops the
  # run; differences from the user's examples are only reported.
  check "${PYTHON:?}" "${T:?}/generate_frozen_reference.py" --check-baseline-yamls \
    --report-output "${DRY:?}/baseline_report.tsv" || return 1;

  run_step setup baseline_yamls "${PYTHON:?}" "${T:?}/generate_frozen_reference.py" \
    --check-baseline-yamls --report-output "${RUN_DIR:?}/baseline_report.tsv" || return;

  # the unit tests import shared_test_units from cosmolike_core
  UNITS="${CORE_DIR:?}/shared_test_units/tests/test_matter_emulator_draws.py"

  STORE_UNITS="${CORE_DIR:?}/shared_test_units/tests/test_reference_store.py"

  # no test driver may launch the Conda interpreter (the guard below)
  GUARD_UNITS="${CORE_DIR:?}/shared_test_units/tests/test_interpreter_guard.py"

  inputs "${UNITS:?}" "${STORE_UNITS:?}" "${GUARD_UNITS:?}" || return;

  check env PYTHONPATH="${PWD}/${CORE_DIR:?}:${PYTHONPATH}" "${PYTHON:?}" -m pytest -q \
    -p no:cacheprovider "${UNITS:?}" "${STORE_UNITS:?}" "${GUARD_UNITS:?}" || return 1;

  run_step setup unit_tests env PYTHONPATH="${PWD}/${CORE_DIR:?}:${PYTHONPATH}" "${PYTHON:?}" \
    -m pytest -q -p no:cacheprovider "${UNITS:?}" "${STORE_UNITS:?}" "${GUARD_UNITS:?}" || return;

  # The reference store: files against the manifest, then one stored row
  # computed again (delta chi2 < 1e-4).
  check --expect "reference store:" "${PYTHON:?}" "${D:?}/test_accuracy.py" \
    --check-reference-store --dry-run || return 1;

  run_step setup reference_store_agreement "${PYTHON:?}" "${D:?}/test_accuracy.py" \
    --check-reference-store || return;

  for PROBE in shear 3x2pt; do

    inputs "${RT:?}/fisher_reference/mcmc_w0wa/${PROBE:?}/reference.json" \
      "${RT:?}/fisher_reference/mcmc_w0wa/${PROBE:?}/focused_25_joint.txt" \
      "${RT:?}/fisher_reference/mcmc_w0wa/${PROBE:?}/prior_25.txt" || return;

    check "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" --probe "${PROBE:?}" --replay || return 1;

    run_step setup "w0wa_replay_${PROBE:?}" "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" \
      --probe "${PROBE:?}" --replay || return;

  done
}

# ------------------------------------------------------------------------------
# STAGE 1: SAMPLES -------------------------------------------------------------
# ------------------------------------------------------------------------------

stage_samples () {
  use_threads "${THREADS:?}"

  if [ "${RECOMPUTE_FISHER_SUMMARIES:-0}" = 1 ] || [ "${WITH_FISHER}" = 1 ]; then

    # --install replaces the summaries in the run's copy and writes their pins
    set_launcher "${RANKS:?}"

    LAUNCHER_TEXT="$(printf '%q ' "${LAUNCHER[@]}")"

    check "${PYTHON:?}" "${T:?}/fisher_region.py" --help || return 1;

    fresh "${RUN_DIR:?}/fisher_nmodels"

    run_step setup fisher_summary_nmodels "${PYTHON:?}" "${T:?}/fisher_region.py" compute \
      --kind nmodels --probe 3x2pt --output "${RUN_DIR:?}/fisher_nmodels" \
      --launcher "${LAUNCHER_TEXT:?}" --install || return;

    # --install also writes the summary's Omega_m-10^9 A_s contours
    writes fisher_summary_nmodels "${RT:?}/fisher_reference/lcdm_forecast/3x2pt.json" \
      "${RT:?}/fisher_reference/3x2pt/lcdm_accuracy_contours.json"

    for PROBE in shear 3x2pt; do

      fresh "${RUN_DIR:?}/fisher_e5_${PROBE:?}"

      run_step setup "fisher_summary_e5_${PROBE:?}" "${PYTHON:?}" "${T:?}/fisher_region.py" compute \
        --kind e5 --probe "${PROBE:?}" --output "${RUN_DIR:?}/fisher_e5_${PROBE:?}" \
        --launcher "${LAUNCHER_TEXT:?}" --install || return;

    done

  fi

  # The TATT Fisher summary of each probe (the TATT focused points); it runs
  # when the summary is missing, or with the Fisher opt-in.
  for PROBE in shear 3x2pt; do

    if [ ! -f "${RT:?}/fisher_reference/lcdm_forecast/${PROBE:?}_tatt.json" ] \
        || [ "${RECOMPUTE_FISHER_SUMMARIES:-0}" = 1 ] || [ "${WITH_FISHER}" = 1 ]; then

      set_launcher "${RANKS:?}"

      LAUNCHER_TEXT="$(printf '%q ' "${LAUNCHER[@]}")"

      fresh "${RUN_DIR:?}/fisher_tatt_${PROBE:?}"

      run_step setup "fisher_summary_tatt_${PROBE:?}" "${PYTHON:?}" "${T:?}/fisher_region.py" compute \
        --kind nmodels --model tatt --probe "${PROBE:?}" --output "${RUN_DIR:?}/fisher_tatt_${PROBE:?}" \
        --launcher "${LAUNCHER_TEXT:?}" --install || return;

      writes "fisher_summary_tatt_${PROBE:?}" "${RT:?}/fisher_reference/lcdm_forecast/${PROBE:?}_tatt.json"

    fi

  done

  # joint_points.json of each E5 folder, built when missing (no model); an
  # existing file is never replaced.
  if [ ! -f "${RT:?}/fisher_reference/joint_points.json" ] \
      || [ ! -f "${RT:?}/fisher_reference/3x2pt/joint_points.json" ]; then

    inputs "${RT:?}/fisher_reference/prior_25_joint.txt" "${RT:?}/fisher_reference/benchmark.yaml" \
      "${RT:?}/fisher_reference/3x2pt/prior_25_joint.txt" "${RT:?}/fisher_reference/3x2pt/benchmark.yaml" \
      || return;

    check "${PYTHON:?}" "${T:?}/fisher_region.py" joint-points --output "${DRY:?}/joint_points" \
      || return 1;

    run_step setup joint_points "${PYTHON:?}" "${T:?}/fisher_region.py" joint-points --install \
      || return;

    writes joint_points "${RT:?}/fisher_reference/joint_points.json" \
      "${RT:?}/fisher_reference/3x2pt/joint_points.json"

  fi

  # The focused redraws (E5: one CAMB model per probe; N-models: none);
  # --install writes the tables and pins into the run's copy of tests/.
  inputs "${RT:?}/fisher_reference/reference.json" "${RT:?}/fisher_reference/bounded_covariance.txt" \
    "${RT:?}/fisher_reference/benchmark.yaml" "${RT:?}/fisher_reference/joint_points.json" \
    "${RT:?}/fisher_reference/3x2pt/reference.json" "${RT:?}/fisher_reference/3x2pt/bounded_covariance.txt" \
    "${RT:?}/fisher_reference/3x2pt/benchmark.yaml" "${RT:?}/fisher_reference/3x2pt/joint_points.json" \
    "${RT:?}/fisher_reference/lcdm_forecast/3x2pt.json" "${RT:?}/fisher_reference/pins.json" \
    "${T:?}/nmodels_points_example2.npz" || return;

  check "${PYTHON:?}" "${T:?}/fisher_region.py" dry-run --output "${DRY:?}/fisher_region" || return 1;

  run_step setup focused_draws "${PYTHON:?}" "${T:?}/fisher_region.py" draw --tables e5,nmodels \
    --install || return;

  writes focused_draws "${RT:?}/nmodels_focused_example2.npz" \
    "${RT:?}/fisher_reference/focused_nuisance_25.npz" \
    "${RT:?}/fisher_reference/3x2pt/focused_nuisance_25.npz"

  run_step setup nmodels_replay "${PYTHON:?}" "${T:?}/generate_frozen_reference.py" \
    --replay-focused-draws example2 || return;

  # The native focused tables (no model): the NLA rows from the LCDM
  # summaries and the TATT rows from the TATT summaries, same seed.
  inputs "${RT:?}/fisher_reference/lcdm_forecast/shear.json" \
    "${RT:?}/fisher_reference/lcdm_forecast/3x2pt.json" \
    "${RT:?}/fisher_reference/lcdm_forecast/shear_tatt.json" \
    "${RT:?}/fisher_reference/lcdm_forecast/3x2pt_tatt.json" || return;

  run_step setup native_draws "${PYTHON:?}" "${T:?}/fisher_region.py" draw --tables native \
    --install || return;

  writes native_draws "${RT:?}/fisher_reference/lcdm_forecast/focused_native_shear.npz" \
    "${RT:?}/fisher_reference/lcdm_forecast/focused_native_3x2pt.npz"
}

# receipt_state LABEL LOG COMMAND...: RECEIPT is "match" when the check prints
# "LABEL receipt: match", else "repeat". RECEIPT_REASON forces the gated steps
# only when the stage's last step already succeeded in this run folder.
receipt_state () {
  local LABEL="${1:?}"
  local LOG="${2:?}"

  shift 2

  RECEIPT="repeat"

  RECEIPT_REASON=""

  if ! "$@" > "${LOG:?}" 2>&1; then

    echo "   ${LABEL} receipt: the check failed (log: ${LOG}); the stage runs"

    if [ "${DRY_RUN}" = 1 ]; then
      FAILURES=$((FAILURES + 1))
    fi

    return 0

  fi

  if grep -q -F -e "${LABEL} receipt: match" "${LOG:?}"; then
    RECEIPT="match"
  fi

  if [ -n "${FROM_STEP}" ] && [ "${REACHED_FROM}" = 0 ]; then
    case " ${GATED_STEPS} " in
      *" ${FROM_STEP} "*)
        RECEIPT="repeat"
        ;;
    esac
  fi

  if [ -n "${RECOMPUTE_OPTION}" ]; then
    RECEIPT="repeat"
  fi

  if [ "${RECEIPT}" = "repeat" ] && [ "$(marker_get "${GATED_STEPS##* }" status)" = 0 ]; then
    RECEIPT_REASON="the ${LABEL} receipt differs from the computation of this run's earlier steps"
  fi

  echo "   ${LABEL} receipt: ${RECEIPT} (log: ${LOG})"
}

# ------------------------------------------------------------------------------
# STAGE 2: SELECTIONS ----------------------------------------------------------
# ------------------------------------------------------------------------------

# pack_yamls: write a tar stream of every project yaml (chains/ excluded) to
# stdout. find lists the files and tar packs them; PIPESTATUS (one status
# per command, "0 0" when both succeed) tests both.
pack_yamls () {
  cdfolder projects/lsst_y1 || return 1;

  find -L . -name '*.yaml' -not -path './chains/*' -print | tar -cf - -T -

  if [ "${PIPESTATUS[*]}" != "0 0" ]; then
    error "FIND | TAR (pack the project yamls)"
    return 1
  fi
}

# unpack_yamls FOLDER: unpack the tar stream of pack_yamls into FOLDER.
unpack_yamls () {
  cdfolder "${1:?}" || return 1;

  tar -xf - || { error "TAR (unpack the project yamls into ${1})"; return 1; }
}

# The MCMC defaults first (non-Limber, then native per probe); each choice
# goes into the working copies before the next selection runs.
stage_selections () {
  use_threads "${THREADS:?}"

  # dry run: copies of the project's yamls for the writers below
  if dry_only; then

    mkdir "${DRY:?}/project" || { error "MKDIR ${DRY}/project"; return 1; }

    # each side of a pipe runs in its own subshell, so their cd stays there
    pack_yamls | unpack_yamls "${DRY:?}/project"

    if [ "${PIPESTATUS[*]}" != "0 0" ]; then
      error "COPY the project yamls into ${DRY}/project"
      return 1
    fi

    # the report mode must leave project_report equal to project_pristine
    cp -R "${DRY:?}/project" "${DRY:?}/project_report" \
      || { error "CP FOLDER ${DRY}/project on ${DRY}/project_report"; return 1; }

    cp -R "${DRY:?}/project" "${DRY:?}/project_pristine" \
      || { error "CP FOLDER ${DRY}/project on ${DRY}/project_pristine"; return 1; }

  fi

  # The non-Limber MCMC setting on the 25 focused N-models points.
  inputs "${RT:?}/nmodels_focused_example2.npz" || return;

  check "${PYTHON:?}" "${D:?}/nonlimber_settings_scan.py" --help || return 1;

  if dry_only; then
    # a synthetic focused record whose choice (cap 300, both exits off)
    # differs from the shipped setting (cap 225, tolerances 0.0001)
    printf '%s\n' "# selected MCMC setting: lmax_nonlimber 300, nonlimber_tolerance_gs 0, nonlimber_tolerance_gg 0" \
      > "${DRY:?}/nonlimber_focused.txt" \
      || { error "WRITE ${DRY}/nonlimber_focused.txt"; return 1; }
  fi

  # the run's step: a recommendation, no yaml written
  check --expect "RECOMMENDED" "${PYTHON:?}" "${D:?}/nonlimber_settings_scan.py" \
    --apply-selection "${DRY:?}/nonlimber_focused.txt" --project "${DRY:?}/project_report" \
    --change-log "${DRY:?}/recommended_settings.tsv" || return 1;

  # the writer on a copy of the project (the run never uses --write-yamls)
  check --expect "CHANGED" "${PYTHON:?}" "${D:?}/nonlimber_settings_scan.py" \
    --apply-selection "${DRY:?}/nonlimber_focused.txt" --project "${DRY:?}/project" \
    --change-log "${DRY:?}/yaml_changes_defaults.tsv" --write-yamls || return 1;

  check --expect "unchanged" "${PYTHON:?}" "${D:?}/nonlimber_settings_scan.py" \
    --apply-selection "${DRY:?}/nonlimber_focused.txt" --project "${DRY:?}/project" --write-yamls \
    || return 1;

  # unit tests of the scan reports and the bias-cap comparison (no model)
  check "${PYTHON:?}" -m pytest -q -p no:cacheprovider "${D:?}/test_nonlimber.py" \
    -k "scan_reference_stability or scan_postprocessing_fallback or selected_settings_report or bias_compare_caps or bias_cap_figures" \
    || return 1;

  # a selection that fails stops the run: every later step reads its default
  run_step setup nonlimber_focused run_mpi "${RANKS:?}" "${D:?}/nonlimber_settings_scan.py" --mpi \
    --bank focused --record "${RUN_DIR:?}/nonlimber_settings_scan_focused.txt" ${RECOMPUTE_OPTION} \
    || return;

  writes nonlimber_focused "${RUN_DIR:?}/nonlimber_settings_scan_focused.txt"

  inputs "${RUN_DIR:?}/nonlimber_settings_scan_focused.txt" || return;

  needs nonlimber_focused

  run_step apply nonlimber_default "${PYTHON:?}" "${D:?}/nonlimber_settings_scan.py" \
    --apply-selection "${RUN_DIR:?}/nonlimber_settings_scan_focused.txt" \
    --yamls "${YAMLS:?}" --change-log "${WORKING_LOG:?}" || return;

  # The native MCMC setting of each probe on its 25 focused E5 points.
  inputs "${RT:?}/fisher_reference/focused_nuisance_25.npz" \
    "${RT:?}/fisher_reference/3x2pt/focused_nuisance_25.npz" || return;

  for PROBE in shear 3x2pt; do

    if dry_only; then

      # a synthetic selection that raises the shear multiplier
      mkdir "${DRY:?}/native_${PROBE:?}" || { error "MKDIR ${DRY}/native_${PROBE}"; return 1; }

      printf '%s\n' "# selected MCMC setting: (0,2,1,1)" \
        > "${DRY:?}/native_${PROBE:?}/focused_native_selection_${PROBE:?}.txt" \
        || { error "WRITE ${DRY}/native_${PROBE}/focused_native_selection_${PROBE}.txt"; return 1; }

      cp "${RF:?}/focused_${PROBE:?}_nla.txt" "${RF:?}/focused_${PROBE:?}_tatt.txt" "${DRY:?}/native_${PROBE:?}/" \
        || { error "CP the focused ${PROBE} tables on ${DRY}/native_${PROBE}"; return 1; }

    fi

    check --expect "RECOMMENDED" "${PYTHON:?}" "${D:?}/test_accuracy.py" --apply-focused-native \
      "${DRY:?}/native_${PROBE:?}" --probe "${PROBE:?}" --project "${DRY:?}/project_report" \
      --change-log "${DRY:?}/recommended_settings.tsv" || return 1;

    check --expect "CHANGED" "${PYTHON:?}" "${D:?}/test_accuracy.py" --apply-focused-native \
      "${DRY:?}/native_${PROBE:?}" --probe "${PROBE:?}" --project "${DRY:?}/project" \
      --change-log "${DRY:?}/yaml_changes_defaults.tsv" --write-yamls || return 1;

    check --expect "unchanged" "${PYTHON:?}" "${D:?}/test_accuracy.py" --apply-focused-native \
      "${DRY:?}/native_${PROBE:?}" --probe "${PROBE:?}" --project "${DRY:?}/project" --write-yamls \
      || return 1;

    fresh "${RUN_DIR:?}/focused_native_${PROBE:?}"

    needs nonlimber_default

    run_step setup "focused_native_${PROBE:?}" "${PYTHON:?}" "${D:?}/test_accuracy.py" \
      --select-focused-native --probe "${PROBE:?}" --output "${RUN_DIR:?}/focused_native_${PROBE:?}" \
      ${RECOMPUTE_OPTION} || return;

    writes "focused_native_${PROBE:?}" "${RUN_DIR:?}/focused_native_${PROBE:?}/focused_native_selection_${PROBE:?}.txt"

    inputs "${RUN_DIR:?}/focused_native_${PROBE:?}/focused_native_selection_${PROBE:?}.txt" || return;

    needs "focused_native_${PROBE:?}"

    run_step apply "native_default_${PROBE:?}" "${PYTHON:?}" "${D:?}/test_accuracy.py" \
      --apply-focused-native "${RUN_DIR:?}/focused_native_${PROBE:?}" --probe "${PROBE:?}" \
      --yamls "${YAMLS:?}" --change-log "${WORKING_LOG:?}" || return;

  done

  # dry run: the report mode wrote no yaml, and its report applies
  check diff -r "${DRY:?}/project_pristine" "${DRY:?}/project_report" || return 1;

  check --expect "CHANGED" "${PYTHON:?}" "${D:?}/apply_selected_settings.py" \
    --from-report "${DRY:?}/recommended_settings.tsv" \
    --change-log "${DRY:?}/yaml_changes_from_report.tsv" || return 1;

  # dry run: the working-copy writer, the comparison with the baseline yamls
  # and the user's --from-report step, all on copies
  if dry_only; then

    cp -R "${YAMLS:?}" "${DRY:?}/yamls_copy" \
      || { error "CP FOLDER ${YAMLS} on ${DRY}/yamls_copy"; return 1; }

    cp -R "${DRY:?}/project_pristine" "${DRY:?}/project_from_working" \
      || { error "CP FOLDER ${DRY}/project_pristine on ${DRY}/project_from_working"; return 1; }

  fi

  check --expect "working copies" "${PYTHON:?}" "${D:?}/nonlimber_settings_scan.py" \
    --apply-selection "${DRY:?}/nonlimber_focused.txt" --yamls "${DRY:?}/yamls_copy" \
    --change-log "${DRY:?}/working_changes.tsv" || return 1;

  check --expect "differ from the baseline" "${PYTHON:?}" "${D:?}/apply_selected_settings.py" \
    --compare-yamls "${DRY:?}/yamls_copy" --output "${DRY:?}/recommended_working.tsv" \
    --change-log "${DRY:?}/working_changes.tsv" || return 1;

  check --expect "CHANGED" "${PYTHON:?}" "${D:?}/apply_selected_settings.py" \
    --from-report "${DRY:?}/recommended_working.tsv" --project "${DRY:?}/project_from_working" \
    || return 1;

  # every later step reruns after a rerun of these default writers
  STANDING_NEEDS="nonlimber_default native_default_shear native_default_3x2pt"

  # ----------------------------------------------------------------------------

  # The native scan: the postprocessing setting at the broad points (timed).
  use_threads "${TIMING_THREADS:?}"

  check "${PYTHON:?}" "${D:?}/test_accuracy.py" --native-mpi --help || return 1;

  fresh "${RUN_DIR:?}/native"

  run_step test native_scan run_mpi "${NATIVE_RANKS:?}" "${D:?}/test_accuracy.py" --native-mpi \
    --native-output "${RUN_DIR:?}/native" ${RECOMPUTE_OPTION} || return;

  writes native_scan "${RUN_DIR:?}/native/native_integration_selection.txt"

  inputs "${RUN_DIR:?}/native/native_integration_selection.txt" \
    "${RF:?}/native_integration_selection.txt" || return;

  # dry run: the figure and the installer on copies, with a synthetic selection
  if dry_only; then

    mkdir "${DRY:?}/native_redraw" "${DRY:?}/native_published" "${DRY:?}/native_synthetic" \
      || { error "MKDIR the native copies in ${DRY}"; return 1; }

    for NAME in "${F:?}"/native_integration_*.txt "${F:?}"/native_integration_candidates.p*; do

      cp "${NAME:?}" "${DRY:?}/native_redraw/" || { error "CP ${NAME} on ${DRY}/native_redraw"; return 1; }

      cp "${NAME:?}" "${DRY:?}/native_published/" || { error "CP ${NAME} on ${DRY}/native_published"; return 1; }

      cp "${NAME:?}" "${DRY:?}/native_synthetic/" || { error "CP ${NAME} on ${DRY}/native_synthetic"; return 1; }

    done

    # move the selected flag (last column) to another candidate
    awk '!/^#/ && NF { if (!done && $NF == 0) { $NF = 1; done = 1 } else { $NF = 0 } } { print }' \
      "${RF:?}/native_integration_selection.txt" > "${DRY:?}/native_synthetic/native_integration_selection.txt" \
      || { error "AWK (the synthetic native selection)"; return 1; }

    # the installer publishes only times at the timing count
    sed --in-place --regexp-extended \
      "s/(time = .*, )[0-9]+ OpenMP threads/\1${TIMING_THREADS} OpenMP threads/" \
      "${DRY:?}"/native_redraw/*.txt "${DRY:?}"/native_published/*.txt "${DRY:?}"/native_synthetic/*.txt \
      || { error "SED (the timing thread count of the native copies)"; return 1; }

  fi

  check "${PYTHON:?}" "${D:?}/test_accuracy.py" --redraw-native "${DRY:?}/native_redraw" || return 1;

  check --expect "unchanged" "${PYTHON:?}" "${D:?}/test_accuracy.py" --install-native \
    "${DRY:?}/native_redraw" --figures "${DRY:?}/native_published" || return 1;

  check --expect "CHANGED" "${PYTHON:?}" "${D:?}/test_accuracy.py" --install-native \
    "${DRY:?}/native_synthetic" --figures "${DRY:?}/native_published" || return 1;

  needs native_scan

  run_step apply native_install "${PYTHON:?}" "${D:?}/test_accuracy.py" --install-native \
    "${RUN_DIR:?}/native" || return;

  # The non-Limber settings scan at the broad points: the postprocessing
  # choice among the rows at least as strict as the MCMC default.
  SCAN_RECORD="${RF:?}/nonlimber_settings_scan.txt"

  inputs "${T:?}/nmodels_points_example2.npz" || return;

  # installer checks on copies of the published record (skipped when the
  # project has none yet)
  if [ -f "${SCAN_RECORD:?}" ]; then

    if dry_only; then

      # a synthetic record whose choice differs from the committed one
      cp "${SCAN_RECORD:?}" "${DRY:?}/nonlimber_published.txt" \
        || { error "CP ${SCAN_RECORD} on ${DRY}/nonlimber_published.txt"; return 1; }

      cp "${SCAN_RECORD:?}" "${DRY:?}/nonlimber_settings_scan.txt" \
        || { error "CP ${SCAN_RECORD} on ${DRY}/nonlimber_settings_scan.txt"; return 1; }

      # the record may already name its choice: replace that line
      sed --in-place --regexp-extended '/^# selected postprocessing setting:/d' \
        "${DRY:?}/nonlimber_settings_scan.txt" \
        || { error "SED (the choice line of ${DRY}/nonlimber_settings_scan.txt)"; return 1; }

      printf '%s\n' "# selected postprocessing setting: lmax_nonlimber 999, nonlimber_tolerance_gs 0, nonlimber_tolerance_gg 0" \
        >> "${DRY:?}/nonlimber_settings_scan.txt" \
        || { error "WRITE ${DRY}/nonlimber_settings_scan.txt"; return 1; }

      # the installer publishes only times at the timing count
      sed --in-place --regexp-extended \
        "s/^# threads: [0-9]+ OpenMP/# threads: ${TIMING_THREADS} OpenMP/" \
        "${DRY:?}/nonlimber_settings_scan.txt" "${DRY:?}/nonlimber_published.txt" \
        || { error "SED (the timing thread count of the non-Limber copies)"; return 1; }

    fi

    check --expect "CHANGED" "${PYTHON:?}" "${D:?}/nonlimber_settings_scan.py" \
      --install-record "${DRY:?}/nonlimber_settings_scan.txt" --record "${DRY:?}/nonlimber_published.txt" \
      || return 1;

    check --expect "unchanged" "${PYTHON:?}" "${D:?}/nonlimber_settings_scan.py" \
      --install-record "${DRY:?}/nonlimber_settings_scan.txt" --record "${DRY:?}/nonlimber_published.txt" \
      || return 1;

  elif dry_only; then

    echo "   no committed ${SCAN_RECORD} yet (step nonlimber_install writes it): the installer checks are skipped"

  fi

  run_step test nonlimber_scan run_mpi "${RANKS:?}" "${D:?}/nonlimber_settings_scan.py" --mpi \
    --bank broad --record "${RUN_DIR:?}/nonlimber_settings_scan.txt" ${RECOMPUTE_OPTION} || return;

  writes nonlimber_scan "${RUN_DIR:?}/nonlimber_settings_scan.txt"

  inputs "${RUN_DIR:?}/nonlimber_settings_scan.txt" || return;

  needs nonlimber_scan

  run_step apply nonlimber_install "${PYTHON:?}" "${D:?}/nonlimber_settings_scan.py" \
    --install-record "${RUN_DIR:?}/nonlimber_settings_scan.txt" \
    --record "${RF:?}/nonlimber_settings_scan.txt" || return;

  # ----------------------------------------------------------------------------

  # Limber at every multipole, per observable, on the focused then the broad
  # points; --install copies both records into the run's figures/.
  use_threads "${THREADS:?}"

  LIMBER_OUT="${RUN_DIR:?}/nonlimber_limber_scan"

  check "${PYTHON:?}" "${D:?}/nonlimber_limber_scan.py" --help || return 1;

  check "${PYTHON:?}" -m pytest -q -p no:cacheprovider "${D:?}/test_nonlimber.py" \
    -k "limber_scan_decision" || return 1;

  run_step test limber_focused run_mpi "${RANKS:?}" "${D:?}/nonlimber_limber_scan.py" --mpi \
    --bank focused --output-dir "${LIMBER_OUT:?}" || return;

  writes limber_focused "${LIMBER_OUT:?}/nonlimber_limber_scan_focused.txt"

  needs limber_focused

  run_step test limber_broad run_mpi "${RANKS:?}" "${D:?}/nonlimber_limber_scan.py" --mpi \
    --bank broad --output-dir "${LIMBER_OUT:?}" || return;

  writes limber_broad "${LIMBER_OUT:?}/nonlimber_limber_scan.txt"

  needs limber_focused limber_broad

  run_step apply limber_install "${PYTHON:?}" "${D:?}/nonlimber_limber_scan.py" --install \
    --output-dir "${LIMBER_OUT:?}" || return;

  writes limber_install "${RF:?}/nonlimber_limber_scan_focused.txt" \
    "${RF:?}/nonlimber_limber_scan.txt"

  # ----------------------------------------------------------------------------

  # The joint refinement of the cap and the integration level (Tables 6 and
  # 7): records only, written into the run's figures/.
  use_threads "${THREADS:?}"

  check "${PYTHON:?}" "${D:?}/nonlimber_joint_refinement.py" --help || return 1;

  run_step test nonlimber_joint run_mpi "${RANKS:?}" "${D:?}/nonlimber_joint_refinement.py" --mpi \
    --output-dir "${RF:?}" ${RECOMPUTE_OPTION} || return;

  writes nonlimber_joint "${RF:?}/nonlimber_cap_reference.json"

  # The radial grid density scan (Table 10, timed): the focused choice goes
  # into the working copies, then the broad points.
  use_threads "${TIMING_THREADS:?}"

  check "${PYTHON:?}" "${D:?}/nonlimber_boost_scan.py" --help || return 1;

  if dry_only; then

    # the writer on a copy, with a synthetic record that raises the grid
    cp -R "${YAMLS:?}" "${DRY:?}/boost_yamls" \
      || { error "CP FOLDER ${YAMLS} on ${DRY}/boost_yamls"; return 1; }

    printf '%s\n' "# selected MCMC setting: nonlimber_accuracyboost 2" \
      > "${DRY:?}/boost_focused.txt" \
      || { error "WRITE ${DRY}/boost_focused.txt"; return 1; }

  fi

  check --expect "working copies" "${PYTHON:?}" "${D:?}/nonlimber_boost_scan.py" \
    --apply-selection "${DRY:?}/boost_focused.txt" --yamls "${DRY:?}/boost_yamls" \
    --change-log "${DRY:?}/boost_working_changes.tsv" || return 1;

  run_step test boost_focused run_mpi "${RANKS:?}" "${D:?}/nonlimber_boost_scan.py" --mpi \
    --bank focused --output-dir "${RF:?}" ${RECOMPUTE_OPTION} || return;

  writes boost_focused "${RF:?}/nonlimber_boost_scan_focused.txt"

  needs boost_focused

  run_step apply boost_default "${PYTHON:?}" "${D:?}/nonlimber_boost_scan.py" \
    --apply-selection "${RF:?}/nonlimber_boost_scan_focused.txt" --yamls "${YAMLS:?}" \
    --change-log "${WORKING_LOG:?}" || return;

  STANDING_NEEDS="${STANDING_NEEDS} boost_default"

  needs boost_focused

  run_step test boost_broad run_mpi "${RANKS:?}" "${D:?}/nonlimber_boost_scan.py" --mpi \
    --bank broad --output-dir "${RF:?}" ${RECOMPUTE_OPTION} || return;

  # ----------------------------------------------------------------------------

  # The quadratic-bias engine study: FKEM against SVD at the study cap, the
  # MCMC cap, 600 and 800 (installed with its receipt).
  use_threads "${THREADS:?}"

  BIAS="${RUN_DIR:?}/nonlimber_bias250"

  inputs "${RF:?}/nonlimber_bias250/fisher.npz" "${RF:?}/nonlimber_bias250/fisher_config.yaml" \
    "${RF:?}/nonlimber_bias250/bias_comparison.npz" || return;

  # dry run: the points stage (no model) and the figure on copies
  check "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study points --output "${DRY:?}/bias_points" \
    --seed-published || return 1;

  if dry_only; then

    mkdir "${DRY:?}/bias_published" || { error "MKDIR ${DRY}/bias_published"; return 1; }

    cp -R "${RF:?}/nonlimber_bias250/." "${DRY:?}/bias_published/" \
      || { error "CP FOLDER ${RF}/nonlimber_bias250 on ${DRY}/bias_published"; return 1; }

  fi

  check "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study redraw-comparison \
    --output "${DRY:?}/bias_published" || return 1;

  # the configurations of every compared cap, resolved without a model
  check --expect "Validated FKEM/SVD caps" "${PYTHON:?}" "${D:?}/test_nonlimber.py" \
    --bias-study preflight --output "${DRY:?}/bias_preflight" || return 1;

  # the per-cap figures on a synthetic archive (published scores repeated)
  if dry_only; then

    mkdir "${DRY:?}/bias_caps" || { error "MKDIR ${DRY}/bias_caps"; return 1; }

    cp -R "${RF:?}/nonlimber_bias250/." "${DRY:?}/bias_caps/" \
      || { error "CP FOLDER ${RF}/nonlimber_bias250 on ${DRY}/bias_caps"; return 1; }

    "${PYTHON:?}" - "${DRY:?}/bias_caps/bias_comparison.npz" <<'EOF' \
      || { error "PYTHON (the synthetic per-cap archive)"; return 1; }
import sys
import numpy as np
with np.load(sys.argv[1]) as saved:
    table = {key: saved[key] for key in saved.files}
caps = [250, 225, 600, 800]
names = ["fkem_svd16", "fkem_svd5", "svd5_svd16"]
scores = list(table["scores"][:3])
for cap in caps[1:]:
    names = names + [f"fkem_cap{cap}_svd16_cap{cap}"]
    scores.append(table["scores"][0])
table["scores"] = np.array(scores)
table["pair_names"] = np.array(names)
table["caps"] = np.array(caps)
np.savez_compressed(sys.argv[1], **table)
EOF

  fi

  check "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study redraw-comparison \
    --output "${DRY:?}/bias_caps" || return 1;

  check test -f "${DRY:?}/bias_caps/bias_comparison_cap800.png" || return 1;

  # The study runs only when its published receipt differs from today's.
  check --expect "bias receipt:" "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study check-receipt \
    --output "${RF:?}/nonlimber_bias250" || return 1;

  GATED_STEPS="bias_points bias_windows bias_compare bias_radial bias_install"

  if [ "${WITH_FISHER}" = 1 ]; then
    GATED_STEPS="bias_preflight bias_steps bias_fisher bias_contours ${GATED_STEPS}"
  fi

  receipt_state bias "${RUN_DIR:?}/logs/bias_receipt.log" "${PYTHON:?}" "${D:?}/test_nonlimber.py" \
    --bias-study check-receipt --output "${RF:?}/nonlimber_bias250"

  if [ "${RECEIPT}" = "match" ]; then

    echo "-- [${STAGE_NUMBER}] ${GATED_STEPS} (the published receipt matches today's computation; not run)"

  elif [ "${WITH_FISHER}" = 1 ]; then

    # The Fisher opt-in: the study's Fisher matrix again, then new points
    # drawn from it and their contours
    fresh "${BIAS:?}"

    force "${RECEIPT_REASON}"

    run_step test bias_preflight "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study preflight \
      --output "${BIAS:?}" || return;

    needs bias_preflight

    force "${RECEIPT_REASON}"

    run_step test bias_steps "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study steps \
      --output "${BIAS:?}" || return;

    needs bias_steps

    force "${RECEIPT_REASON}"

    run_step test bias_fisher run_mpi "${RANKS:?}" "${D:?}/test_nonlimber.py" --bias-study fisher \
      --output "${BIAS:?}" --mpi || return;

    needs bias_fisher

    force "${RECEIPT_REASON}"

    run_step test bias_points "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study points \
      --output "${BIAS:?}" || return;

    needs bias_points

    force "${RECEIPT_REASON}"

    run_step test bias_contours "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study contours \
      --output "${BIAS:?}" || return;

  else

    # without the opt-in the points come from the published Fisher matrix
    fresh "${BIAS:?}"

    force "${RECEIPT_REASON}"

    run_step test bias_points "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study points \
      --output "${BIAS:?}" --seed-published || return;

  fi

  if [ "${RECEIPT}" != "match" ]; then

    # the clustering windows of the study (Figure 17), at its fiducial
    needs bias_points

    force "${RECEIPT_REASON}"

    run_step test bias_windows "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study windows \
      --samples 513 --output "${BIAS:?}" || return;

    needs bias_points

    force "${RECEIPT_REASON}"

    run_step test bias_compare run_mpi "${RANKS:?}" "${D:?}/test_nonlimber.py" --bias-study compare \
      --output "${BIAS:?}" --mpi || return;

    # the radial grid doubled at two points; records stay in the run folder
    needs bias_compare

    force "${RECEIPT_REASON}"

    run_step test bias_radial "${PYTHON:?}" "${D:?}/test_nonlimber.py" --bias-study radial \
      --output "${BIAS:?}" || return;

    needs bias_compare bias_windows

    force "${RECEIPT_REASON}"

    run_step apply bias_install "${PYTHON:?}" "${D:?}/test_nonlimber.py" \
      --bias-study redraw-comparison --output "${BIAS:?}" --install || return;

  fi

  # ----------------------------------------------------------------------------

  # The grid checks (timed): per grid and probe the MCMC setting on the focused
  # points, into the working copies; then the broad postprocessing setting.
  use_threads "${TIMING_THREADS:?}"

  GRID="${D:?}/accuracy_grid_scan.py"

  GRID_OUT="${RUN_DIR:?}/accuracy_grid_scan"

  check "${PYTHON:?}" "${GRID:?}" --help || return 1;

  check "${PYTHON:?}" "${D:?}/plot_accuracy_grid_scans.py" --help || return 1;

  if dry_only; then

    # the writer on a copy, with a synthetic record that raises P(k, z) nodes
    cp -R "${YAMLS:?}" "${DRY:?}/grid_yamls" \
      || { error "CP FOLDER ${YAMLS} on ${DRY}/grid_yamls"; return 1; }

    printf '%s\n' "# selected MCMC setting: pk_z_refinement 2" > "${DRY:?}/pk_z_3x2pt_focused.txt" \
      || { error "WRITE ${DRY}/pk_z_3x2pt_focused.txt"; return 1; }

  fi

  check --expect "working copies" "${PYTHON:?}" "${GRID:?}" --apply-selection \
    "${DRY:?}/pk_z_3x2pt_focused.txt" --yamls "${DRY:?}/grid_yamls" \
    --change-log "${DRY:?}/grid_working_changes.tsv" || return 1;

  GRID_BROAD=""

  for EFFECT in pk_z pk_k lensing_efficiency fastpt; do

    for PROBE in shear 3x2pt; do

      FOCUSED_RECORD="${GRID_OUT:?}/${EFFECT:?}_${PROBE:?}_focused.txt"

      run_step setup "grid_focused_${EFFECT:?}_${PROBE:?}" run_mpi "${RANKS:?}" "${GRID:?}" --mpi \
        --effect "${EFFECT:?}" --likelihood "${PROBE:?}" --bank focused --output-dir "${GRID_OUT:?}" \
        || return;

      writes "grid_focused_${EFFECT:?}_${PROBE:?}" "${FOCUSED_RECORD:?}"

      inputs "${FOCUSED_RECORD:?}" || return;

      needs "grid_focused_${EFFECT:?}_${PROBE:?}"

      run_step apply "grid_default_${EFFECT:?}_${PROBE:?}" "${PYTHON:?}" "${GRID:?}" \
        --apply-selection "${FOCUSED_RECORD:?}" --yamls "${YAMLS:?}" --change-log "${WORKING_LOG:?}" \
        || return;

      STANDING_NEEDS="${STANDING_NEEDS} grid_default_${EFFECT:?}_${PROBE:?}"

    done

  done

  for EFFECT in pk_z pk_k lensing_efficiency fastpt; do

    for PROBE in shear 3x2pt; do

      needs "grid_focused_${EFFECT:?}_${PROBE:?}"

      run_step test "grid_broad_${EFFECT:?}_${PROBE:?}" run_mpi "${RANKS:?}" "${GRID:?}" --mpi \
        --effect "${EFFECT:?}" --likelihood "${PROBE:?}" --bank broad --output-dir "${GRID_OUT:?}" \
        || return;

      GRID_BROAD="${GRID_BROAD} grid_broad_${EFFECT:?}_${PROBE:?}"

    done

  done

  # the records and their figure go to the run's figures/
  needs ${GRID_BROAD}

  run_step apply grid_install "${PYTHON:?}" "${GRID:?}" --install "${GRID_OUT:?}" || return;

  needs grid_install

  run_step test grid_plot "${PYTHON:?}" "${D:?}/plot_accuracy_grid_scans.py" --input "${RF:?}" \
    --prefix accuracy_grid_ --output "${RF:?}" || return;
}

# ------------------------------------------------------------------------------
# STAGE 3: FIDUCIAL CHECKS -----------------------------------------------------
# ------------------------------------------------------------------------------

stage_fiducial_checks () {
  use_threads 4

  unset COBAYA_NOMPI

  check "${PYTHON:?}" -m pytest --collect-only -q "${D:?}" -k "${LONG_CLASSES:?}" || return 1;

  # --install-records: the photo-z, FAST-PT and HMCode2020-EE2 records go
  # into the run's figures/
  run_step test fiducial_pytest "${PYTHON:?}" -m pytest -s -v "${D:?}" -k "${LONG_CLASSES:?}" \
    --install-records || return;

  # the FAST-PT comparison again at raised CAMB and CosmoLike settings
  check "${PYTHON:?}" -m pytest --collect-only -q "${D:?}/test_fastpt.py" --high=1 --install-records \
    || return 1;

  run_step test fastpt_high "${PYTHON:?}" -m pytest -s -v "${D:?}/test_fastpt.py" --high=1 \
    --install-records || return;

  export COBAYA_NOMPI=1

  # The photo-z figures and the shear responses at the frozen fiducial.
  check "${PYTHON:?}" "${D:?}/generate_photoz_convention_figure.py" --help || return 1;

  run_step test photoz_figures "${PYTHON:?}" "${D:?}/generate_photoz_convention_figure.py" \
    --output-dir "${RF:?}" || return;

  if dry_only; then

    mkdir "${DRY:?}/scale_cut" || { error "MKDIR ${DRY}/scale_cut"; return 1; }

    cp "${RF:?}/scale_cut_responses.npz" "${DRY:?}/scale_cut/" \
      || { error "CP ${RF}/scale_cut_responses.npz on ${DRY}/scale_cut"; return 1; }

  fi

  check "${PYTHON:?}" "${D:?}/test_scale_cut_diagnostics.py" --redraw \
    "${DRY:?}/scale_cut/scale_cut_responses.png" || return 1;

  run_step test scale_cut_figure "${PYTHON:?}" "${D:?}/test_scale_cut_diagnostics.py" --plot \
    "${RF:?}/scale_cut_responses.png" || return;

  # the HMCode2020 against EE2 figure, from the tables of the fiducial pytest
  if dry_only; then

    mkdir "${DRY:?}/nonlinear" || { error "MKDIR ${DRY}/nonlinear"; return 1; }

    cp "${RF:?}/nonlinear_example1.txt" "${RF:?}/nonlinear_example2.txt" "${DRY:?}/nonlinear/" \
      || { error "CP the nonlinear tables of ${RF} on ${DRY}/nonlinear"; return 1; }

  fi

  check "${PYTHON:?}" "${D:?}/test_matter_power.py" --redraw "${DRY:?}/nonlinear" || return 1;

  needs fiducial_pytest

  run_step test nonlinear_figure "${PYTHON:?}" "${D:?}/test_matter_power.py" --redraw "${RF:?}" \
    || return;

  # The EE2 modification benchmark against the unmodified EE2 code (boost
  # timing at 1, 4 and 8 threads), installed into figures/ee2_modifications/.
  check "${PYTHON:?}" "${D:?}/test_matter_power.py" --ee2-benchmark "${DRY:?}/ee2" --dry-run \
    || return 1;

  if dry_only; then

    mkdir "${DRY:?}/ee2_redraw" || { error "MKDIR ${DRY}/ee2_redraw"; return 1; }

    cp -R "${RF:?}/ee2_modifications/." "${DRY:?}/ee2_redraw/" \
      || { error "CP FOLDER ${RF}/ee2_modifications on ${DRY}/ee2_redraw"; return 1; }

  fi

  check "${PYTHON:?}" "${D:?}/test_matter_power.py" --redraw-ee2 "${DRY:?}/ee2_redraw" || return 1;

  fresh "${RUN_DIR:?}/ee2_modifications"

  run_step test ee2_benchmark "${PYTHON:?}" "${D:?}/test_matter_power.py" --ee2-benchmark \
    "${RUN_DIR:?}/ee2_modifications" --install || return;
}

# ------------------------------------------------------------------------------
# STAGE 4: N-RANDOM-MODELS CHECK -----------------------------------------------
# ------------------------------------------------------------------------------

stage_nmodels () {
  use_threads 4

  # The refined vectors of the frozen state take the yaml defaults, so they
  # are recomputed after stage 2: broad and held rows, then focused rows.
  inputs "${RT:?}/manifest_sha256.json" "${RT:?}/frozen/nmodels_example2.npz" || return;

  needs ${STANDING_NEEDS}

  run_step setup nmodels_frozen_broad "${PYTHON:?}" "${T:?}/generate_frozen_reference.py" \
    --nmodels example2 || return;

  writes nmodels_frozen_broad "${RT:?}/frozen/nmodels_example2.npz"

  needs nmodels_frozen_broad

  run_step setup nmodels_frozen run_mpi "${RANKS:?}" "${T:?}/generate_frozen_reference.py" \
    --nmodels-focused example2 --mpi || return;

  writes nmodels_frozen "${RT:?}/frozen/nmodels_focused_example2.npz"

  needs nmodels_frozen

  inputs "${T:?}/nmodels_points_example2.npz" "${RT:?}/frozen/nmodels_example2.npz" \
    "${RT:?}/frozen/nmodels_focused_example2.npz" || return;

  check "${PYTHON:?}" -m pytest --collect-only -q "${D:?}/test_accuracy.py" -k nmodels || return 1;

  check --records nmodels "${PYTHON:?}" "${T:?}/generate_frozen_reference.py" --plot-nmodels \
    example2 --output "${DRY:?}/nmodels75.png" || return 1;

  # The scores and Figure 8 go to the run's figures/.
  run_step test nmodels env COCOA_ACCURACY_NMODELS_FIGURES="${RF:?}" \
    "${PYTHON:?}" -m pytest -s -v "${D:?}/test_accuracy.py" -k nmodels || return;
}

# ------------------------------------------------------------------------------
# STAGE 5: ACCURACY CHECKS -----------------------------------------------------
# ------------------------------------------------------------------------------

stage_accuracy_checks () {
  # the cost diagnostic measures times: the timing thread count
  use_threads "${TIMING_THREADS:?}"

  # The complete-model cost diagnostic at the point of cost_point_seed
  # (test_accuracy.py); it runs only when its published receipt differs.
  inputs "${RT:?}/nmodels_focused_example2.npz" "${RT:?}/nmodels_points_example2.npz" \
    "${RF:?}/native_integration_selection.txt" || return;

  COST_POINT=largest

  echo "   cost-diagnostic point: rule ${COST_POINT}"

  check --expect "cost receipt:" "${PYTHON:?}" "${D:?}/test_accuracy.py" diagnose --check-receipt \
    --cost-point "${COST_POINT:?}" --native-selection "${RF:?}/native_integration_selection.txt" \
    || return 1;

  GATED_STEPS="cost_dry_run cost_base cost_refined cost_plot cost_install"

  receipt_state cost "${RUN_DIR:?}/logs/cost_receipt.log" "${PYTHON:?}" "${D:?}/test_accuracy.py" \
    diagnose --check-receipt --cost-point "${COST_POINT:?}" --native-selection "${RF:?}/native_integration_selection.txt"

  # the baseline comes from the committed native record, which stage 2 rewrites
  check --records native_install "${PYTHON:?}" "${D:?}/test_accuracy.py" diagnose \
    --cost-point "${COST_POINT:?}" --native-selection "${RF:?}/native_integration_selection.txt" --dry-run \
    || return 1;

  if dry_only; then

    mkdir "${DRY:?}/accuracy_diagnostic" || { error "MKDIR ${DRY}/accuracy_diagnostic"; return 1; }

    cp -R "${RF:?}/accuracy_diagnostic/." "${DRY:?}/accuracy_diagnostic/" \
      || { error "CP FOLDER ${RF}/accuracy_diagnostic on ${DRY}/accuracy_diagnostic"; return 1; }

  fi

  check "${PYTHON:?}" "${D:?}/test_accuracy.py" diagnose --replot "${DRY:?}/accuracy_diagnostic" \
    || return 1;

  # The installer replaces figures/accuracy_diagnostic/ and writes its receipt.
  if dry_only; then

    # the published folder holds no complete.rc: the redrawn copy gets one
    printf '0\n' > "${DRY:?}/accuracy_diagnostic/complete.rc" \
      || { error "WRITE ${DRY}/accuracy_diagnostic/complete.rc"; return 1; }

    mkdir "${DRY:?}/accuracy_diagnostic_published" \
      || { error "MKDIR ${DRY}/accuracy_diagnostic_published"; return 1; }

    cp -R "${RF:?}/accuracy_diagnostic/." "${DRY:?}/accuracy_diagnostic_published/" \
      || { error "CP FOLDER ${RF}/accuracy_diagnostic on ${DRY}/accuracy_diagnostic_published"; return 1; }

  fi

  check --expect "Installed" "${PYTHON:?}" "${D:?}/test_accuracy.py" diagnose --install \
    "${DRY:?}/accuracy_diagnostic" --published "${DRY:?}/accuracy_diagnostic_published" || return 1;

  if [ "${RECEIPT}" = "match" ]; then

    echo "-- [${STAGE_NUMBER}] ${GATED_STEPS} (the published receipt matches today's computation; not run)"

  else

    # it reads the stage 4 broad scores and the stage 2 native selection
    needs nmodels native_install

    force "${RECEIPT_REASON}"

    run_step test cost_dry_run "${PYTHON:?}" "${D:?}/test_accuracy.py" diagnose --cost-point "${COST_POINT:?}" \
      --native-selection "${RF:?}/native_integration_selection.txt" --dry-run || return;

    needs nmodels native_install

    fresh "${RUN_DIR:?}/cost_base"

    force "${RECEIPT_REASON}"

    run_step test cost_base run_mpi "${RANKS:?}" "${D:?}/test_accuracy.py" diagnose --mpi \
      --cost-point "${COST_POINT:?}" --native-selection "${RF:?}/native_integration_selection.txt" \
      --output "${RUN_DIR:?}/cost_base" || return;

    writes cost_base "${RUN_DIR:?}/cost_base/complete.rc"

    inputs "${RUN_DIR:?}/cost_base/complete.rc" || return;

    needs cost_base native_install

    fresh "${RUN_DIR:?}/cost_refined"

    force "${RECEIPT_REASON}"

    run_step test cost_refined run_mpi "$(at_most 2)" "${D:?}/test_accuracy.py" diagnose --mpi \
      --cost-point "${COST_POINT:?}" --refine-from "${RUN_DIR:?}/cost_base" \
      --native-selection "${RF:?}/native_integration_selection.txt" \
      --output "${RUN_DIR:?}/cost_refined" ${RECOMPUTE_OPTION} || return;

    needs cost_refined

    force "${RECEIPT_REASON}"

    run_step test cost_plot "${PYTHON:?}" "${D:?}/test_accuracy.py" diagnose --replot \
      "${RUN_DIR:?}/cost_refined" || return;

    needs cost_plot

    force "${RECEIPT_REASON}"

    run_step apply cost_install "${PYTHON:?}" "${D:?}/test_accuracy.py" diagnose --install \
      "${RUN_DIR:?}/cost_refined" --cost-point "${COST_POINT:?}" \
      --native-selection "${RF:?}/native_integration_selection.txt" || return;

  fi

  # the table of the search (Table 17), printed from the installed record
  check "${PYTHON:?}" "${D:?}/cost_diagnostic_table.py" --record \
    "${RF:?}/accuracy_diagnostic/diagnostic.json" || return 1;

  needs cost_install

  run_step test cost_table "${PYTHON:?}" "${D:?}/cost_diagnostic_table.py" --record \
    "${RF:?}/accuracy_diagnostic/diagnostic.json" || return;
}

# ------------------------------------------------------------------------------
# STAGE 6: LCDM VS W0WA --------------------------------------------------------
# ------------------------------------------------------------------------------

# receipts_state PROBE: run --check-receipts (no model) and set
# W0WA_PREFLIGHT_STATE and W0WA_RETIME_STATE to "match" or "repeat".
receipts_state () {
  local LOG="${RUN_DIR:?}/logs/w0wa_receipts_${1:?}.log"

  W0WA_PREFLIGHT_STATE="repeat"

  W0WA_RETIME_STATE="repeat"

  # why a "repeat" step runs (printed by run_step)
  W0WA_PREFLIGHT_REASON="its receipt does not match the current computation"

  W0WA_RETIME_REASON="timing.json does not match the current computation"

  if ! "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" --probe "${1:?}" --check-receipts \
      --output "${W0WA_OUT:?}" > "${LOG:?}" 2>&1; then

    echo "   w0wa receipts ${1}: the check failed (log: ${LOG}); preflight and retime repeat"

    if [ "${DRY_RUN}" = 1 ]; then
      FAILURES=$((FAILURES + 1))
    fi

    return 0

  fi

  if grep -q -F -e "w0wa receipts ${1}: preflight match" "${LOG:?}"; then
    W0WA_PREFLIGHT_STATE="match"
  fi

  if grep -q -F -e "w0wa receipts ${1}: timing match" "${LOG:?}"; then
    W0WA_RETIME_STATE="match"
  fi

  # under --resume the receipts alone decide, as for the other gated steps
  if [ -n "${RECOMPUTE_OPTION}" ] && [ -z "${RESUME}" ]; then
    W0WA_PREFLIGHT_STATE="repeat"
    W0WA_RETIME_STATE="repeat"
    W0WA_PREFLIGHT_REASON="--recompute-references"
    W0WA_RETIME_REASON="--recompute-references"
  fi

  if [ -n "${FROM_STEP}" ] && [ "${REACHED_FROM}" = 0 ]; then

    if [ "${FROM_STEP}" = "w0wa_preflight_${1}" ]; then
      W0WA_PREFLIGHT_STATE="repeat"
      W0WA_PREFLIGHT_REASON="--from-step"
    fi

    if [ "${FROM_STEP}" = "w0wa_retime_${1}" ]; then
      W0WA_RETIME_STATE="repeat"
      W0WA_RETIME_REASON="--from-step"
    fi

  fi

  echo "   w0wa receipts ${1}: preflight ${W0WA_PREFLIGHT_STATE}, timing ${W0WA_RETIME_STATE} (log: ${LOG})"
}

stage_lcdm_w0wa () {
  # --retime requires the timing thread count; at most seven ranks
  use_threads "${TIMING_THREADS:?}"

  # the unit test of the CosmoLike postprocessing choice (no model)
  check "${PYTHON:?}" -m pytest -q -p no:cacheprovider "${D:?}/test_w0wa_accuracy.py" \
    -k "cosmolike_post_choice or ladder_postprocessing_fallback" || return 1;

  for PROBE in shear 3x2pt; do

    RECORD="${RD:?}/w0wa_accuracy/${PROBE:?}/results.json"

    # the working copy of the w0wa example, which the w0wa selection writes
    EXAMPLE="${YAMLS:?}/mcmc/EXAMPLE_MCMC3.yaml"

    if [ "${PROBE}" = "3x2pt" ]; then
      EXAMPLE="${YAMLS:?}/mcmc/EXAMPLE_MCMC4.yaml"
    fi

    # the record and timing.json are outputs of this stage
    inputs "${EXAMPLE:?}" || return;

    check "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" --probe "${PROBE:?}" --dry-run || return 1;

    # --preflight and --retime run only when their receipts no longer match;
    # --run requires both to match.
    receipts_state "${PROBE:?}"

    if [ "${W0WA_PREFLIGHT_STATE}" = "repeat" ]; then

      force "${W0WA_PREFLIGHT_REASON}"

      run_step test "w0wa_preflight_${PROBE:?}" run_mpi "$(at_most 7)" "${D:?}/test_w0wa_accuracy.py" \
        --probe "${PROBE:?}" --preflight --mpi --output "${W0WA_OUT:?}" || return;

    else

      echo "-- [${STAGE_NUMBER}] w0wa_preflight_${PROBE} (receipt matches the current computation; not run)"

    fi

    if [ "${W0WA_RETIME_STATE}" = "repeat" ]; then

      force "${W0WA_RETIME_REASON}"

      needs "w0wa_preflight_${PROBE:?}"

      run_step test "w0wa_retime_${PROBE:?}" "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" \
        --probe "${PROBE:?}" --retime --output "${W0WA_OUT:?}" || return;

    else

      echo "-- [${STAGE_NUMBER}] w0wa_retime_${PROBE} (timing.json matches the current computation; not run)"

    fi

    # --run reads the receipt and timings in the run folder
    needs "w0wa_preflight_${PROBE:?}" "w0wa_retime_${PROBE:?}"

    run_step test "w0wa_run_${PROBE:?}" run_mpi "$(at_most 7)" "${D:?}/test_w0wa_accuracy.py" \
      --probe "${PROBE:?}" --run --mpi --output "${W0WA_OUT:?}" ${RECOMPUTE_OPTION} || return;

    writes "w0wa_run_${PROBE:?}" "${W0WA_OUT:?}/${PROBE:?}/results.json"

    # dry run: the yaml writer on copies, with the committed record and with
    # a synthetic one (skipped without a committed record)
    if dry_only && [ ! -f "${RECORD:?}" ]; then
      echo "   no committed ${RECORD} yet (step w0wa_run_${PROBE} writes it): the yaml-writer checks are skipped"
    fi

    if [ -f "${RECORD:?}" ]; then

      if dry_only; then

        mkdir -p "${DRY:?}/w0wa/${PROBE:?}" "${DRY:?}/w0wa_committed/${PROBE:?}" \
          || { error "MKDIR the w0wa copies in ${DRY}"; return 1; }

        cp "${RECORD:?}" "${DRY:?}/w0wa_committed/${PROBE:?}/results.json" \
          || { error "CP ${RECORD} on ${DRY}/w0wa_committed/${PROBE}"; return 1; }

        cp "${EXAMPLE:?}" "${DRY:?}/w0wa_committed_${PROBE:?}.yaml" \
          || { error "CP ${EXAMPLE} on ${DRY}/w0wa_committed_${PROBE}.yaml"; return 1; }

        cp "${EXAMPLE:?}" "${DRY:?}/w0wa_synthetic_${PROBE:?}.yaml" \
          || { error "CP ${EXAMPLE} on ${DRY}/w0wa_synthetic_${PROBE}.yaml"; return 1; }

        "${PYTHON:?}" - "${RECORD:?}" "${DRY:?}/w0wa/${PROBE:?}/results.json" <<'EOF' \
          || { error "PYTHON (the synthetic w0wa record)"; return 1; }
import json
import sys
record = json.loads(open(sys.argv[1]).read())
record["selected_controls"]["likelihood"]["integration_accuracy"] += 1
open(sys.argv[2], "w").write(json.dumps(record, indent=2) + "\n")
EOF

      fi

      check "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" --probe "${PROBE:?}" --apply-selection \
        --output "${DRY:?}/w0wa_committed" --yaml "${DRY:?}/w0wa_committed_${PROBE:?}.yaml" \
        --change-log "${DRY:?}/yaml_changes_committed.tsv" --write-yamls || return 1;

      check --expect "integration_accuracy" "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" \
        --probe "${PROBE:?}" --apply-selection --output "${DRY:?}/w0wa" \
        --yaml "${DRY:?}/w0wa_synthetic_${PROBE:?}.yaml" --change-log "${DRY:?}/yaml_changes.tsv" \
        --write-yamls || return 1;

      # report mode: the recommendation, and the copy left as it was
      if dry_only; then
        cp "${EXAMPLE:?}" "${DRY:?}/w0wa_report_${PROBE:?}.yaml" \
          || { error "CP ${EXAMPLE} on ${DRY}/w0wa_report_${PROBE}.yaml"; return 1; }
      fi

      check --expect "RECOMMENDED" "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" \
        --probe "${PROBE:?}" --apply-selection --output "${DRY:?}/w0wa" \
        --yaml "${DRY:?}/w0wa_report_${PROBE:?}.yaml" --change-log "${DRY:?}/recommended_w0wa.tsv" \
        || return 1;

      check cmp "${EXAMPLE:?}" "${DRY:?}/w0wa_report_${PROBE:?}.yaml" || return 1;

    fi

    needs "w0wa_run_${PROBE:?}"

    run_step apply "w0wa_apply_${PROBE:?}" "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" \
      --probe "${PROBE:?}" --apply-selection --output "${W0WA_OUT:?}" --yaml "${EXAMPLE:?}" \
      --write-yamls --change-log "${WORKING_LOG:?}" || return;

    # The CosmoLike postprocessing scan at the 25 broad points (CAMB at the
    # MCMC setting), on the working copy written by w0wa_apply.
    check --expect "cosmolike_postprocessing" "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" \
      --probe "${PROBE:?}" --dry-run || return 1;

    needs "w0wa_run_${PROBE:?}" "w0wa_apply_${PROBE:?}"

    run_step test "w0wa_cosmolike_post_${PROBE:?}" run_mpi "${RANKS:?}" "${D:?}/test_w0wa_accuracy.py" \
      --probe "${PROBE:?}" --cosmolike-postprocessing --mpi --output "${W0WA_OUT:?}" \
      ${RECOMPUTE_OPTION} || return;

    writes "w0wa_cosmolike_post_${PROBE:?}" "${W0WA_OUT:?}/${PROBE:?}/cosmolike_postprocessing.txt" \
      "${W0WA_OUT:?}/${PROBE:?}/cosmolike_postprocessing.json"

    check "${PYTHON:?}" "${D:?}/score_w0wa_broad_baseline.py" --help || return 1;

    # the LCDM baseline on the broad w0wa points; --install writes
    # base_broad_results.json next to the record
    needs "w0wa_run_${PROBE:?}" "w0wa_apply_${PROBE:?}"

    run_step test "w0wa_lcdm_baseline_${PROBE:?}" "${PYTHON:?}" "${D:?}/score_w0wa_broad_baseline.py" \
      --probe "${PROBE:?}" --output "${W0WA_OUT:?}" --install || return;

    # The w0waCDM postprocessing column of Table 1 scored as one setting
    # (timed); the dry run reads the committed preflight receipt.
    check --records "w0wa_preflight_${PROBE:?}" "${PYTHON:?}" "${D:?}/score_w0wa_table1_post.py" \
      --probe "${PROBE:?}" --output "${W0WA_OUT:?}" --dry-run || return 1;

    needs "w0wa_run_${PROBE:?}" "w0wa_cosmolike_post_${PROBE:?}"

    run_step test "w0wa_table1_${PROBE:?}" "${PYTHON:?}" "${D:?}/score_w0wa_table1_post.py" \
      --probe "${PROBE:?}" --output "${W0WA_OUT:?}" || return;

  done
}

# ------------------------------------------------------------------------------
# STAGE 7: E5 ------------------------------------------------------------------
# ------------------------------------------------------------------------------

stage_e5 () {
  use_threads 4

  inputs "${RT:?}/fisher_reference/prior_25_joint.txt" "${RT:?}/fisher_reference/focused_25_joint.txt" \
    "${RT:?}/fisher_reference/3x2pt/prior_25_joint.txt" "${RT:?}/fisher_reference/3x2pt/focused_25_joint.txt" \
    || return;

  check "${PYTHON:?}" "${T:?}/compare_emulator_camb.py" --help || return 1;

  # dry run: publish synthetic E5 records into a new folder
  if dry_only; then

    mkdir -p "${DRY:?}/e5_run/local" || { error "MKDIR ${DRY}/e5_run/local"; return 1; }

    printf '%s\n' "median=0.1; maximum=0.2" > "${DRY:?}/e5_run/summary.txt" \
      || { error "WRITE ${DRY}/e5_run/summary.txt"; return 1; }

    printf '%s\n' "0.1" > "${DRY:?}/e5_run/distances.txt" \
      || { error "WRITE ${DRY}/e5_run/distances.txt"; return 1; }

    printf '%s\n' "median=0.1; maximum=0.2" > "${DRY:?}/e5_run/local/summary.txt" \
      || { error "WRITE ${DRY}/e5_run/local/summary.txt"; return 1; }

  fi

  check --expect "Published" "${PYTHON:?}" "${T:?}/fisher_region.py" publish --kind e5 \
    --probe shear --run "${DRY:?}/e5_run" --published "${DRY:?}/e5_published" || return 1;

  for PROBE in shear 3x2pt; do

    fresh "${RUN_DIR:?}/e5_${PROBE:?}"

    needs ${YAML_WRITERS}

    run_step test "e5_${PROBE:?}" run_mpi "${RANKS:?}" "${T:?}/compare_emulator_camb.py" --probe "${PROBE:?}" \
      --mpi --advisory --output "${RUN_DIR:?}/e5_${PROBE:?}" || return;

    # text records go to figures/e5_<probe>/; arrays stay in the run folder
    needs "e5_${PROBE:?}"

    run_step apply "e5_publish_${PROBE:?}" "${PYTHON:?}" "${T:?}/fisher_region.py" publish --kind e5 \
      --probe "${PROBE:?}" --run "${RUN_DIR:?}/e5_${PROBE:?}" || return;

  done
}

# ------------------------------------------------------------------------------
# STAGE 8: FOM CONVERGENCE -----------------------------------------------------
# ------------------------------------------------------------------------------

# The FoM convergence screens at the Evaluate fiducial (the contour
# calibrations are recomputed in stage 1 by RECOMPUTE_FISHER_SUMMARIES=1).
stage_fom_convergence () {
  use_threads 4

  FOM="${T:?}/check_fom_convergence.py"

  check "${PYTHON:?}" "${FOM:?}" --help || return 1;

  if dry_only; then

    mkdir -p "${DRY:?}/fom_run/fisher" || { error "MKDIR ${DRY}/fom_run/fisher"; return 1; }

    printf '%s\n' "stage	fom_change" > "${DRY:?}/fom_run/fisher/fom_accuracy.tsv" \
      || { error "WRITE ${DRY}/fom_run/fisher/fom_accuracy.tsv"; return 1; }

  fi

  check --expect "Published" "${PYTHON:?}" "${T:?}/fisher_region.py" publish --kind fom \
    --probe shear --run "${DRY:?}/fom_run" --published "${DRY:?}/fom_published" || return 1;

  check --expect "fom_shear receipt:" "${PYTHON:?}" "${T:?}/fisher_region.py" check-receipt \
    --kind fom --probe shear || return 1;

  # Each screen runs only when its published receipt differs from today's;
  # text records go to fisher_reference/forecast_<probe>/.
  for PROBE in shear 3x2pt; do

    FOM_RANKS="$(at_most 7)"

    if [ "${PROBE}" = "3x2pt" ]; then
      FOM_RANKS="$(at_most 5)"
    fi

    GATED_STEPS="fom_${PROBE:?} fom_publish_${PROBE:?}"

    receipt_state "fom_${PROBE:?}" "${RUN_DIR:?}/logs/fom_receipt_${PROBE:?}.log" "${PYTHON:?}" \
      "${T:?}/fisher_region.py" check-receipt --kind fom --probe "${PROBE:?}"

    if [ "${RECEIPT}" = "match" ]; then
      echo "-- [${STAGE_NUMBER}] ${GATED_STEPS} (the published receipt matches today's computation; not run)"
      continue
    fi

    fresh "${RUN_DIR:?}/fom_${PROBE:?}"

    needs ${YAML_WRITERS}

    force "${RECEIPT_REASON}"

    run_step test "fom_${PROBE:?}" run_mpi "${FOM_RANKS:?}" "${FOM:?}" --mpi --probe "${PROBE:?}" \
      --output "${RUN_DIR:?}/fom_${PROBE:?}" || return;

    needs "fom_${PROBE:?}"

    force "${RECEIPT_REASON}"

    run_step apply "fom_publish_${PROBE:?}" "${PYTHON:?}" "${T:?}/fisher_region.py" publish --kind fom \
      --probe "${PROBE:?}" --run "${RUN_DIR:?}/fom_${PROBE:?}" || return;

  done
}

# ------------------------------------------------------------------------------
# STAGE 9: PLOTS ---------------------------------------------------------------
# ------------------------------------------------------------------------------

stage_plots () {
  use_threads 4

  # The point figures of the native, w0wa, N-models and non-Limber checks,
  # written into the run's figures/.
  check "${PYTHON:?}" "${D:?}/plot_test_points.py" --output "${DRY:?}/test_points" || return 1;

  run_step test plot_test_points "${PYTHON:?}" "${D:?}/plot_test_points.py" --output "${RF:?}" \
    || return;

  check "${PYTHON:?}" "${D:?}/plot_nmodels_points.py" --output "${DRY:?}/nmodels_points" || return 1;

  run_step test plot_nmodels_points "${PYTHON:?}" "${D:?}/plot_nmodels_points.py" --output "${RF:?}" \
    || return;

  inputs "${RF:?}/nonlimber_cap_reference.json" "${RF:?}/nonlimber_bias250/bias_points.npz" || return;

  check "${PYTHON:?}" "${D:?}/plot_nonlimber_points.py" --output "${DRY:?}/nonlimber_points" || return 1;

  needs nonlimber_joint bias_install

  run_step test plot_nonlimber_points "${PYTHON:?}" "${D:?}/plot_nonlimber_points.py" --output "${RF:?}" \
    || return;

  # the FAST-PT figure, drawn from its record
  inputs "${RF:?}/fastpt_grid_comparison.json" || return;

  check "${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/plot_fastpt_sweep.py" \
    "${RF:?}/fastpt_grid_comparison.json" "${DRY:?}/fastpt_grid_comparison.png" || return 1;

  run_step test plot_fastpt "${PYTHON:?}" "${CORE_DIR:?}/shared_test_units/plot_fastpt_sweep.py" \
    "${RF:?}/fastpt_grid_comparison.json" "${RF:?}/fastpt_grid_comparison.png" || return;

  inputs "${RT:?}/fisher_reference/mcmc_w0wa/3x2pt/reference.json" \
    "${RT:?}/fisher_reference/3x2pt/lcdm_accuracy_contours.json" \
    "${W0WA_OUT:?}/3x2pt/results.json" "${RT:?}/nmodels_focused_example2.npz" || return;

  check "${PYTHON:?}" "${D:?}/plot_lcdm_w0wa_space.py" --output "${DRY:?}/lcdm_w0wa_space.png" \
    || return 1;

  # the LCDM points and contours and the w0wa Fisher of the run's copies
  run_step test plot_space "${PYTHON:?}" "${D:?}/plot_lcdm_w0wa_space.py" \
    --output "${RF:?}/lcdm_w0wa_space.png" --lcdm-points "${RT:?}/nmodels_focused_example2.npz" \
    --lcdm-contours "${RT:?}/fisher_reference/3x2pt/lcdm_accuracy_contours.json" \
    --fisher "${RT:?}/fisher_reference/mcmc_w0wa/3x2pt" || return;

  # these figures read the N-models scores (stage 4) and the w0wa record
  # (stage 6); the check is skipped without a committed w0wa record
  if [ -f "${RD:?}/w0wa_accuracy/3x2pt/results.json" ]; then

    if dry_only; then

      mkdir -p "${DRY:?}/w0wa_plot/3x2pt" || { error "MKDIR ${DRY}/w0wa_plot/3x2pt"; return 1; }

      cp "${RD:?}/w0wa_accuracy/3x2pt/results.json" "${DRY:?}/w0wa_plot/3x2pt/" \
        || { error "CP ${RD}/w0wa_accuracy/3x2pt/results.json on ${DRY}/w0wa_plot/3x2pt"; return 1; }

    fi

    check --records nmodels "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" --probe 3x2pt --plot \
      --output "${DRY:?}/w0wa_plot" || return 1;

  elif dry_only; then

    echo "   no committed w0wa record yet (step w0wa_run_3x2pt writes it): the record-figure check is skipped"

  fi

  # both draw the w0wa record of stage 6 and write the figure next to it
  needs nmodels w0wa_run_3x2pt

  run_step test plot_w0wa_record "${PYTHON:?}" "${D:?}/test_w0wa_accuracy.py" --probe 3x2pt --plot \
    --output "${W0WA_OUT:?}" || return;

  check --records nmodels "${PYTHON:?}" "${D:?}/plot_lcdm_w0wa_accuracy.py" \
    --output "${DRY:?}/lcdm_w0wa_accuracy.png" || return 1;

  needs nmodels w0wa_run_3x2pt

  run_step test plot_lcdm_w0wa "${PYTHON:?}" "${D:?}/plot_lcdm_w0wa_accuracy.py" \
    --w0wa-record "${W0WA_OUT:?}/3x2pt/results.json" \
    --output "${W0WA_OUT:?}/3x2pt/lcdm_w0wa_accuracy.png" || return;

  # the CosmoLike postprocessing figure from the stage 6 records (the dry-run
  # check is skipped without committed records)
  inputs "${RD:?}/w0wa_accuracy/shear/cosmolike_postprocessing.json" \
    "${RD:?}/w0wa_accuracy/3x2pt/cosmolike_postprocessing.json" || return;

  if [ -f "${RD:?}/w0wa_accuracy/shear/cosmolike_postprocessing.json" ] \
      && [ -f "${RD:?}/w0wa_accuracy/3x2pt/cosmolike_postprocessing.json" ]; then

    check "${PYTHON:?}" "${D:?}/plot_cosmolike_postprocessing.py" --output "${DRY:?}/cosmolike_post" \
      || return 1;

  elif dry_only; then

    echo "   no committed cosmolike_postprocessing.json records yet (steps w0wa_cosmolike_post_* write them): the figure check is skipped"

  fi

  needs w0wa_cosmolike_post_shear w0wa_cosmolike_post_3x2pt

  run_step test plot_cosmolike_post "${PYTHON:?}" "${D:?}/plot_cosmolike_postprocessing.py" \
    --records "${W0WA_OUT:?}" --output "${W0WA_OUT:?}" || return;

  writes plot_cosmolike_post "${W0WA_OUT:?}/cosmolike_postprocessing_shear.png" \
    "${W0WA_OUT:?}/cosmolike_postprocessing_shear.pdf" \
    "${W0WA_OUT:?}/cosmolike_postprocessing_3x2pt.png" \
    "${W0WA_OUT:?}/cosmolike_postprocessing_3x2pt.pdf"
}

# ------------------------------------------------------------------------------
# END --------------------------------------------------------------------------
# ------------------------------------------------------------------------------

# finish_run: the dry-run count, or the summary, the recommended settings,
# the files changed under tests/ and the status of every step.
finish_run () {
  local MARKER

  if [ -n "${FROM_STEP}" ] && [ "${REACHED_FROM}" = 0 ]; then
    error "--from-step ${FROM_STEP}: no step of this name in the stages that ran"
    return 2
  fi

  if [ "${DRY_RUN}" = 1 ]; then

    echo "Dry run: ${CHECK_COUNT} checks, ${FAILURES} failure(s), ${OUT_OF_DATE} with"
    echo "records out of date; logs in ${RUN_DIR}/logs"

    if [ "${FAILURES}" != 0 ]; then
      return 1
    fi

    return 0

  fi

  echo "Summary (${SUMMARY}):"

  cat "${SUMMARY:?}" || { error "CAT ${SUMMARY}"; return 1; }

  # the settings in which the working copies differ from the baseline yamls
  "${PYTHON:?}" "${D:?}/apply_selected_settings.py" --compare-yamls "${YAMLS:?}" \
    --output "${SETTINGS_LOG:?}" --change-log "${WORKING_LOG:?}" \
    || { error "PYTHON ${D}/apply_selected_settings.py --compare-yamls"; return 1; }

  if [ "$(wc -l < "${SETTINGS_LOG:?}")" -gt 1 ]; then

    echo "Recommended settings, not written (${SETTINGS_LOG}):"

    cat "${SETTINGS_LOG:?}" || { error "CAT ${SETTINGS_LOG}"; return 1; }

    echo "To write them into the project yamls (from this Cocoa/ folder; review with git diff):"
    echo "  python ${D}/apply_selected_settings.py --from-report ${SETTINGS_LOG} --change-log ${RUN_DIR}/yaml_changes.tsv"

  else

    echo "Recommended settings: none (every selection equals the baseline yamls)"

  fi

  # A new git status line under tests/ names a file a script wrote into the
  # repository: the run lists it and ends with status 1.
  git -C "${T:?}" status --porcelain -- . > "${RUN_DIR:?}/tests_status_after.txt" \
    || { error "GIT STATUS of ${T}"; return 1; }

  CHANGED="$(awk 'NR == FNR { before[$0] = 1; next } !($0 in before)' \
    "${RUN_DIR:?}/tests_status_before.txt" "${RUN_DIR:?}/tests_status_after.txt")" \
    || { error "AWK (the git status lines new under ${T})"; return 1; }

  if [ -n "${CHANGED}" ]; then
    echo "ERROR: the run changed files under ${T} (it must write only into ${RUN_DIR}):"
    echo "${CHANGED}"
  fi

  echo "To publish this run's records into tests/ (the developer's step; review with git diff):"
  echo "  python ${T}/fisher_region.py publish --kind run --run ${RUN_DIR}"

  # the last status of every step, from the markers
  FAILED=""

  for MARKER in "${MARKER_DIR:?}"/*; do

    # an empty marker folder leaves the pattern unexpanded
    if [ ! -e "${MARKER}" ]; then
      continue
    fi

    NAME="$(basename "${MARKER:?}")"

    if [ "${NAME}" != "sequence" ] && [ "$(marker_get "${NAME:?}" status)" != 0 ]; then
      FAILED="${FAILED} ${NAME}"
    fi

  done

  if [ -n "${CHANGED}" ]; then
    FAILED="${FAILED} (files under tests/ changed)"
  fi

  if [ -n "${FAILED}" ]; then
    echo "Complete with failed steps:${FAILED} (${RUN_DIR})"
    echo "After a fix: bash ${D}/run_end_to_end.sh --resume ${RUN_DIR}"
    return 1
  fi

  echo "Complete: ${RUN_DIR} (review with git diff and commit; this script never commits)"
}

# ------------------------------------------------------------------------------
# THE RUN ----------------------------------------------------------------------
# ------------------------------------------------------------------------------

# run_end_to_end ARGS...: every part above, in order. It returns 0 when the
# run completes, 1 for a failed step or check, 2 for a usage error, or the
# status of a failed writer.
run_end_to_end () {
  read_options "$@" || return;

  read_placement || return;

  make_run_folder || return;

  take_project_lock || return;

  set_threads_and_mpi

  # the bookkeeping of the steps (see run_step)
  STAGE_NUMBER=0
  FAILURES=0
  PRODUCED=""
  SETUP_STEPS=""
  STEP_NEEDS=""
  STEP_FRESH=""
  STEP_FORCE=""
  STANDING_NEEDS=""
  REACHED_FROM=0
  REASON=""
  CHECK_COUNT=0
  OUT_OF_DATE=0

  # the fixtures and outputs of the dry run
  DRY="${RUN_DIR:?}/dry"

  if dry_only; then
    mkdir "${DRY:?}" || { error "MKDIR ${DRY}"; return 1; }
  fi

  if begin_stage 0 "checks"; then
    stage_checks || return;
  fi

  if begin_stage 1 "samples"; then
    stage_samples || return;
  fi

  if begin_stage 2 "selections"; then
    stage_selections || return;
  fi

  # The long accuracy classes run in their own stages.
  LONG_CLASSES="not TestNativeIntegrationAccuracy and not focused_native_accuracy"

  LONG_CLASSES="${LONG_CLASSES} and not nmodels and not e5"

  if begin_stage 3 "fiducial checks"; then
    stage_fiducial_checks || return;
  fi

  if begin_stage 4 "N-random-models check"; then
    stage_nmodels || return;
  fi

  if begin_stage 5 "accuracy checks"; then
    stage_accuracy_checks || return;
  fi

  if begin_stage 6 "LCDM vs w0wa"; then
    stage_lcdm_w0wa || return;
  fi

  # later steps that read the working copies depend on these writers
  YAML_WRITERS="w0wa_apply_shear w0wa_apply_3x2pt"

  if begin_stage 7 "E5 EMUL2 versus CAMB"; then
    stage_e5 || return;
  fi

  if begin_stage 8 "FoM convergence" && fisher_on 8; then
    stage_fom_convergence || return;
  fi

  if begin_stage 9 "plots"; then
    stage_plots || return;
  fi

  finish_run
}

# parenthesis = run in a subshell: the run's variables, exports, traps and
# lock stay inside it, so a sourced run leaves the caller's shell unchanged
# and an error inside it never closes that shell.
( run_end_to_end "$@" )

# The script's status is the status of its last command, whether it was
# executed (bash, sbatch) or sourced: unset_all returns the run's status.
unset_all "${?}"

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
