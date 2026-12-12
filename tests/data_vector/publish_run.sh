#!/bin/bash
# ------------------------------------------------------------------------------
# publish_run.sh: copy the records of a finished lsst_y1 end-to-end run into
# tests/ (the developer's step after run_end_to_end.sh).
#
# Sourced, never executed, from the Cocoa/ folder after
# `source start_cocoa.sh`:
#
#   source projects/lsst_y1/tests/data_vector/publish_run.sh RUN_FOLDER
#
# It publishes the run's records, figures and reference-store entries,
# copies the run's working yamls into tests/baseline_yamls/, and lists the
# changed files. Review them with git diff before committing.
# ------------------------------------------------------------------------------

# Executed (bash publish_run.sh), the return lines below would not stop
# the script: refuse to run. BASH_SOURCE[0] is this file; ${0} is the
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
  unset -v RUN_DIR TESTS_DIR PYTHON
}

# unset_env_funcs forgets every function this script defines, for the
# same reason: a sourced script leaves its functions in the user's shell.
# It takes no arguments.
unset_env_funcs () {
  unset -f error unset_env_vars unset_env_funcs
}

# unset_all is the one cleanup the script calls when it ends, on success
# or on failure. It forgets the variables, then the functions, and last
# itself. It takes no arguments.
unset_all () {
  unset_env_vars
  unset_env_funcs
  unset -f unset_all
}

# error prints a message that says what failed, then cleans up. The
# message goes to the error stream (>&2), so it shows on the screen even
# when the normal output goes to a file. After the cleanup every variable
# and function of the script is gone, so the caller must stop at once:
# it writes `error "..."; return 1`.
# Argument: MESSAGE, the text to print.
error () {
  echo "publish_run.sh: ${1}" >&2
  unset_all
}

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------

unset_env_vars

# every path below is relative to Cocoa/
if [ ! -d projects/lsst_y1/tests ]; then
  error "NOT IN THE Cocoa/ FOLDER: ${PWD}"
  return 1
fi

# ${1:-} is the first argument of source (empty when none is given)
RUN_DIR="${1:-}"

if [ -z "${RUN_DIR}" ]; then
  error "NO RUN FOLDER GIVEN"
  return 1
fi

# a run folder of run_end_to_end.sh holds tests/ (the records) and yamls/
if [ ! -d "${RUN_DIR:?}/tests" ]; then
  error "NOT A RUN FOLDER: ${RUN_DIR}"
  return 1
fi

if [ ! -d "${RUN_DIR:?}/yamls" ]; then
  error "NO WORKING YAMLS: ${RUN_DIR}/yamls"
  return 1
fi

TESTS_DIR="projects/lsst_y1/tests"

PYTHON="${ROOTDIR:?}/.local/bin/python"

# the records, figures and reference-store entries of the run
"${PYTHON:?}" "${TESTS_DIR:?}/fisher_region.py" publish \
  --kind run \
  --run "${RUN_DIR:?}" || { error "PUBLISH ${RUN_DIR}"; return 1; }

# the working yamls hold the settings the run selected; "folder/." copies
# what the folder holds, not the folder itself
cp -R "${RUN_DIR:?}/yamls/." "${TESTS_DIR:?}/baseline_yamls/" \
  || { error "CP FOLDER ${RUN_DIR}/yamls on baseline_yamls"; return 1; }

# git status --short lists the changed files, one per line
git status --short "${TESTS_DIR:?}" \
  || { error "GIT STATUS ${TESTS_DIR}"; return 1; }

echo "REVIEW WITH: git diff ${TESTS_DIR}"

unset_all
