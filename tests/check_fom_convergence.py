"""Screen CAMB Fisher FoM sensitivity at one fixed stencil spacing.

The figure of merit (FoM) is 1/sqrt(det C), with C the marginalized (w0, wa)
block of the inverse Fisher matrix F = D^T C^-1 D + P. The check builds one
full F at the MCMC accuracy with five-point stencils (2.5% relative steps),
estimates each derivative's noise from fourth differences, and recomputes
the noisiest derivatives at three higher settings. The last two settings must
agree to within 1% on every FoM target. CAMB computes every prediction.

Usage (from activated Cocoa; --probe 3x2pt selects the 3x2pt benchmark):
    mpirun -n 2 --bind-to none python -m mpi4py \
      projects/lsst_y1/tests/check_fom_convergence.py --mpi

Outputs: fisher/fom_accuracy.tsv and each stage's measured and omitted
derivatives in the run folder. Method and targets: the FoM section of
tests/data_vector/README.md.
"""

from compare_emulator_camb import main

# Each pair sets the global native and CAMB controls for one stage.
# The baseline is level 0 with unit factors. Keep the radial multiplier
# at one so increasing the global boost refines the radial grid once.
JOINT_LADDER = [
    (
        {
            "accuracyboost": 2.0,
            "integration_accuracy": 4,
            "nonlimber_accuracyboost": 1,
        },
        {"AccuracyBoost": 2.0, "k_per_logint": 50},
    ),
    (
        {
            "accuracyboost": 3.0,
            "integration_accuracy": 5,
            "nonlimber_accuracyboost": 1,
        },
        {"AccuracyBoost": 3.0, "k_per_logint": 75},
    ),
    (
        {
            "accuracyboost": 4.0,
            "integration_accuracy": 6,
            "nonlimber_accuracyboost": 1,
        },
        {"AccuracyBoost": 4.0, "k_per_logint": 100},
    ),
]
LADDERS = {"joint": JOINT_LADDER}


if "__main__" == __name__:
    main(fisher=True, ladders=LADDERS)
