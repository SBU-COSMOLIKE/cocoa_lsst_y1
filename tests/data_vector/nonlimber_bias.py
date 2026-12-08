"""LSST Y1 binding and its real-space clustering window diagnostic."""
from pathlib import Path

from shared_test_units.nonlimber_bias import (
    BiasStudy,
    check_focused_agreement,
    plot_windows,
)


study = BiasStudy(
    likelihood="lsst_y1.combo_3x2pt",
    survey_name="LSST Y1",
    linear_names=tuple(f"LSST_B1_{i}" for i in range(1, 6)),
    bias_names=tuple(f"LSST_B2_{i}" for i in range(1, 6)),
    dimension=32,
    amplitude=2.1,
    cap=250,
    radial=1,
    fisher_integration=4,
    sizes_getter="compute_data_vector_3x2pt_real_sizes",
)
configuration = study.configuration
model_at_center = study.model_at_center
prediction = study.prediction


windows_stage = study.windows_stage
# The published study (README, the quadratic-bias engine study):
# --seed-published reads its inputs, --install refreshes its records.
PUBLISHED = Path(__file__).resolve().parent / "figures" / "nonlimber_bias250"


def main(u, ci, argv):
    """Run the shared bias study or one of the LSST angular-window stages."""
    study.main(
        u=u,
        ci=ci,
        argv=argv,
        windows_stage=windows_stage,
        plot_windows=plot_windows,
        published=PUBLISHED,
    )
