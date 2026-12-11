"""Print the table of the complete postprocessing search from its record.

The search (README section "Finding the complete postprocessing
settings") saves every configuration in
figures/accuracy_diagnostic/diagnostic.json: its delta chi2 against the
refined reference (local multipliers x4) and against the finer check
(x8), and the mean wall and CosmoLike time of its timed evaluation. This
script prints those rows as the README's Markdown table, so the table is
regenerated from the record and never typed by hand.

Rows: the MCMC settings; the postprocessing integration setting with each
non-integration setting raised alone, then with all of them raised; the
postprocessing integration setting alone; the reference last. Integration-only
configurations of older records are left out: the native integration
check covers them.

To run (from the Cocoa/ folder, cocoa environment active):

    python projects/PROJECT/tests/data_vector/cost_diagnostic_table.py
"""

import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RECORD = os.path.join(HERE, "figures", "accuracy_diagnostic", "diagnostic.json")

# The non-integration settings, named as in the record.
OTHER_SETTINGS = ("likelihood.accuracyboost", "likelihood.internal_accuracyboost",
                  "likelihood.lmax", "likelihood.kmax_boltzmann", "camb.AccuracyBoost",
                  "camb.k_per_logint", "camb.kmax")


def label(name):
    """Return the README label of one record entry, or None to leave it out."""
    if "ordinary" == name:
        return "MCMC settings"
    if "reference" == name:
        return "reference (all raised, level 10, ×4)"
    if name.endswith("+ raised other controls"):
        return "postprocessing integration setting + every other setting raised"
    # the postprocessing integration setting alone (an older record names it
    # by its shear multiplier)
    if name.startswith("native L0") and "+" not in name:
        return "postprocessing integration setting"
    if "likelihood.integration_accuracy_ss=4" == name:
        return "postprocessing integration setting"
    # one non-integration setting raised: on top of the baseline in the
    # current design ("native L0(...) + setting"), on top of the MCMC
    # settings in older records (the setting alone)
    setting = name.split(" + ")[-1]
    if setting.split("=")[0] in OTHER_SETTINGS:
        start = "postprocessing integration setting" if " + " in name else "MCMC settings"
        return f"{start} + `{setting.split('.', 1)[1]}`"
    return None


def main():
    """Print the Markdown table of the record's search configurations."""
    with open(RECORD) as stream:
        results = json.load(stream)["results"]
    wall = results["reference"]["mean_wall_seconds"]
    native = results["reference"]["mean_likelihood_seconds"]
    print("| Configuration | Δχ² vs ×4 reference | Δχ² vs ×8 check "
          "| Full time | CosmoLike time |")
    print("| --- | ---: | ---: | ---: | ---: |")
    # the order of the table: the setting alone and the reference go last
    rows = []
    for name, entry in results.items():
        text = label(name)
        if text is not None:
            rows.append((text, entry))
    last = ("postprocessing integration setting", "reference (all raised, level 10, ×4)")
    rows = ([row for row in rows if row[0] not in last]
            + [row for text in last for row in rows if row[0] == text])
    for text, entry in rows:
        # times as a percentage of the reference's
        print(f"| {text} | {entry['delta_chi2']:.3g} | {entry['delta_chi2_finer']:.3g} "
              f"| {100 * entry['mean_wall_seconds'] / wall:.0f}% "
              f"| {100 * entry['mean_likelihood_seconds'] / native:.0f}% |")


if "__main__" == __name__:
    main()
