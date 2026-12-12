#!/bin/bash
#SBATCH --job-name=LSSTY1Acc
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=7
#SBATCH --exclusive
#SBATCH --time=48:00:00
#SBATCH --export=ALL

# The lsst_y1 end-to-end test run on one 96-core node of the University of
# Arizona cluster: 12 MPI ranks x 7 OpenMP threads where a step scales.
# Submit from the activated Cocoa/ folder (source start_cocoa.sh first):
#
#   sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch
#   sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch --dry-run
#   sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch --resume RUN_FOLDER
#   RECOMPUTE_REFERENCES=1 sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch
#
# Options and environment variables (--export=ALL passes them) are those of
# run_end_to_end.sh. The job writes only into its run folder,
# projects/lsst_y1/chains/mpi_accuracy/<job id>/. Site lines (module
# loads, an account or a partition) go here, never into run_end_to_end.sh.
#
# The script sets no shell option and runs in a subshell (last lines), so
# sourcing it on an interactive node never closes or changes that shell.

# unset_env_funcs: forget every function defined below (a sourced script
# shares the caller's shell). The variables live only in the subshell.
unset_env_funcs () {
  unset -f error run_uofa
  unset -f unset_env_funcs
}

# unset_all: the single cleanup entry point. It returns its argument (the
# run's status), so the script ends with it.
unset_all () {
  unset_env_funcs
  unset -f unset_all
  return "${1:-0}"
}

# error MESSAGE: print the failing step on stderr.
error () {
  printf '%s\n' "$@" >&2
}

# run_uofa ARGS...: the SLURM counts become the run's ranks, threads and
# run folder name, then run_end_to_end.sh runs with ARGS.
run_uofa () {
  cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the Cocoa/ folder}" \
    || { error "CD FOLDER: ${SLURM_SUBMIT_DIR}"; return 1; }

  export COCOA_RANKS="${COCOA_RANKS:-${SLURM_NTASKS:?SLURM did not set the task count}}"

  export COCOA_THREADS="${COCOA_THREADS:-${SLURM_CPUS_PER_TASK:-7}}"

  export COCOA_RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:?SLURM did not set the job ID}}"

  bash projects/lsst_y1/tests/data_vector/run_end_to_end.sh "$@"
}

# parenthesis = run in a subshell: the cd and the exports stay inside it.
( run_uofa "$@" )

# The script's status is the status of its last command: the run's status.
unset_all "${?}"
