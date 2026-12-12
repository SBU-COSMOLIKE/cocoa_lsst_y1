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

# unset_env_vars: forget every variable the script defines. A sourced
# script shares the caller's shell, so they would leak into it.
unset_env_vars () {
  unset -v RUN_DIR TESTS_DIR PYTHON
}

# unset_env_funcs: forget every function defined below.
unset_env_funcs () {
  unset -f error unset_env_vars unset_env_funcs
}

# unset_all: the single cleanup entry point: variables, functions, then
# itself.
unset_all () {
  unset_env_vars
  unset_env_funcs
  unset -f unset_all
}

# error MESSAGE: print what failed (>&2: on the error stream) and run the
# full cleanup. The caller then returns a non-zero status.
error () {
  echo "publish_run.sh: ${1}" >&2
  unset_all
}

# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------

unset_env_vars

if [ -z "${ROOTDIR:-}" ]; then
  error "ROOTDIR NOT SET (source start_cocoa.sh)"
  return 1
fi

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
"${PYTHON:?}" "${TESTS_DIR:?}/fisher_region.py" publish --kind run \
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
