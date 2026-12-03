"""Runs the lsst_y1 hybrid-emulator minimize mode for configuration 3
(lsst_y1.combo_3x2pt, NLA, w0waCDM): the annealed minimization of -2 log
posterior (emcee walkers at a decreasing temperature ladder).

In the hybrid examples (use_emulator: 2) trained emulators replace CAMB for
the background expansion and the matter power spectra, while cosmolike still
computes the survey projections. This file binds the shared driver run() of
cosmolike_core/cocoa_hybrid_sampling.py (its module docstring explains the
three modes and every option) to this project and to
EXAMPLE_EMUL2_EVALUATE3.yaml, whose sampler.evaluate.override block is the
fiducial point.

From the Cocoa/ folder, with Cocoa activated (start_cocoa.sh), check the
setup without sampling:

    python ./projects/lsst_y1/min/EXAMPLE_EMUL2_MINIMIZE3.py --check

The results go to projects/lsst_y1/chains/EXAMPLE_EMUL2_MINIMIZE3.*
(--outroot changes the name; an existing result is never overwritten). The
project README gives the MPI commands.
"""

from pathlib import Path
import sys

# project = the lsst_y1 folder: resolve() makes the path of this file
# absolute, and parents[1] climbs two folders (parents[0] is min/,
# parents[1] is lsst_y1/). core = Cocoa/external_modules/code/
# cosmolike_core, which holds cocoa_hybrid_sampling.py; putting it
# first on the import path (sys.path) lets the import below find it.
project = Path(__file__).resolve().parents[1]
core = project.parents[1]/"external_modules/code/cosmolike_core"
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


# __name__ is "__main__" only when this file runs as a script; run()
# parses the command line and performs the whole run
if "__main__" == __name__:
    run(
        mode="minimize",
        project=project,
        example=3,
    )
