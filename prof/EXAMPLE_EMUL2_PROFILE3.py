"""Runs the lsst_y1 hybrid-emulator profile mode for configuration 3
(lsst_y1.combo_3x2pt, NLA, w0waCDM): one sampled parameter is fixed at
each value of a grid while the remaining ones are minimized. Pass a
sampled parameter name such as --profile ns and a saved minimization JSON
with --minfile.

In the hybrid examples (use_emulator: 2) trained emulators replace CAMB for
the background expansion and the matter power spectra, while cosmolike still
computes the survey projections. This file binds the shared driver run() of
cosmolike_core/cocoa_hybrid_sampling.py (its module docstring explains the
three modes and every option) to this project and to
EXAMPLE_EMUL2_EVALUATE3.yaml, whose sampler.evaluate.override block is the
fiducial point.

From the Cocoa/ folder, with Cocoa activated (start_cocoa.sh), check the
setup without sampling:

    python ./projects/lsst_y1/prof/EXAMPLE_EMUL2_PROFILE3.py --check

The results go to projects/lsst_y1/chains/EXAMPLE_EMUL2_PROFILE3.*
(--outroot changes the name; an existing result is never overwritten). The
project README gives the MPI commands.
"""

from pathlib import Path
import sys

# project = the lsst_y1 folder: resolve() makes the path of this file
# absolute, and parents[1] climbs two folders (parents[0] is prof/,
# parents[1] is lsst_y1/). core = Cocoa/external_modules/code/
# cosmolike_core, which holds cocoa_hybrid_sampling.py; putting it
# first on the import path (sys.path) lets the import below find it.
project = Path(__file__).resolve().parents[1]
core = project.parents[1]/"external_modules/code/cosmolike_core"
sys.path.insert(0, str(core))

from cocoa_hybrid_sampling import run


# __name__ is "__main__" only when this file runs as a script; run()
# parses the command line and performs the whole run
if __name__ == "__main__":
    run(
        mode="profile",
        project=project,
        example=3,
    )
