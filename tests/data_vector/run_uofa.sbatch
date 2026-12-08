#!/bin/bash
#SBATCH --job-name=LSSTY1Acc
#SBATCH --output=%x-%j.out
#SBATCH --error=%x-%j.err
#SBATCH --nodes=1
#SBATCH --ntasks=12
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=8
#SBATCH --exclusive
#SBATCH --time=48:00:00
#SBATCH --export=ALL

# The lsst_y1 end-to-end test run on one 96-core node of the University of
# Arizona cluster: 12 MPI ranks x 8 OpenMP threads where a step scales.
# Submit from the activated Cocoa/ folder (source start_cocoa.sh first):
#
#   sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch
#   sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch --dry-run
#   sbatch projects/lsst_y1/tests/data_vector/run_uofa.sbatch --resume RUN_FOLDER
#
# The steps, options and records are those of run_end_to_end.sh, which a
# local run calls directly. Site lines (module loads, an account or a
# partition) go here, never into run_end_to_end.sh.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit with sbatch from the Cocoa/ folder}"
export COCOA_RANKS="${COCOA_RANKS:-${SLURM_NTASKS:?SLURM did not set the task count}}"
export COCOA_THREADS="${COCOA_THREADS:-${SLURM_CPUS_PER_TASK:-8}}"
export COCOA_RUN_NAME="${COCOA_RUN_NAME:-${SLURM_JOB_ID:?SLURM did not set the job ID}}"
bash projects/lsst_y1/tests/data_vector/run_end_to_end.sh "$@"
