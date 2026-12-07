"""Score the Lambda-CDM MCMC controls at the saved broad w0wa draws."""

import argparse
import json
from pathlib import Path

import numpy as np

import test_w0wa_accuracy as accuracy


def score(probe, output_root):
    info, like = accuracy.configuration(probe)
    ladder, finer = accuracy.candidates(info, like, probe)
    accuracy.verify_lcdm_start(probe)
    points = accuracy.bank(probe, info)
    folder = output_root / probe
    result_path = folder / "results.json"
    selected = json.loads(result_path.read_text())
    accuracy.validate_production(probe, info, like, selected)
    if selected["points"]["broad"] != points["broad"]:
        raise ValueError("The committed broad rows differ from the current bank")
    if accuracy.computation_identity(selected["provenance"]) != accuracy.computation_identity(
        accuracy.provenance(probe, info, ladder, finer)
    ):
        raise ValueError("The scored model or candidate settings changed")

    request = json.loads((folder / "broad_finer.json").read_text())
    if request["probe"] != probe or request["setting"] != finer:
        raise ValueError("The broad reference controls differ")
    if request["rows"] != points["broad"]:
        raise ValueError("The broad reference rows differ")
    with np.load(folder / "broad_finer.npz", allow_pickle=False) as saved:
        reference = {key: saved[key].copy() for key in saved.files}
    if reference["vectors"].shape[0] != len(points["broad"]):
        raise ValueError("The broad reference needs every broad row")

    baseline = accuracy.evaluate(
        probe, dict(ladder)["base"], points["broad"], folder / "base_broad.npz"
    )
    distance = accuracy.distances(baseline, reference)
    selected_distance = np.asarray(selected["broad"]["selected"]["delta_chi2"])
    if selected_distance.shape != distance.shape:
        raise ValueError("The selected broad record needs the same 25 rows")
    record = {
        "probe": probe,
        "reference": "finer",
        "bank": "25 broad w0wa points from the matched MCMC prior",
        "baseline": "Lambda-CDM MCMC numerical controls on w0wa coordinates",
        "point_bank_sha256": accuracy.canonical(points["broad"]),
        "baseline_controls": dict(ladder)["base"],
        "reference_controls": finer,
        "threshold": accuracy.LIMIT,
        "failures": int(np.count_nonzero(distance >= accuracy.LIMIT)),
        "maximum_delta_chi2": float(distance.max()),
        "draws_improved_by_selected": int(np.count_nonzero(selected_distance < distance)),
        "median_delta_chi2_reduction": float(np.median(distance - selected_distance)),
        "largest_delta_chi2_reduction": float(np.max(distance - selected_distance)),
        "largest_delta_chi2_increase": float(np.max(selected_distance - distance)),
        "delta_chi2": distance.tolist(),
    }
    output = folder / "base_broad_results.json"
    output.write_text(json.dumps(record, indent=2) + "\n")
    print(probe, "broad baseline:", record["failures"], "of", len(points["broad"]), "above",
          accuracy.LIMIT, "; maximum", record["maximum_delta_chi2"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=tuple(accuracy.PROBES), required=True)
    parser.add_argument("--output", type=Path, default=accuracy.OUTPUT)
    arguments = parser.parse_args()
    score(arguments.probe, arguments.output)
