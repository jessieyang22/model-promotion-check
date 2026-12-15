"""Fail if any headline number in README.md does not match results/*.json.

Each headline below is rebuilt from the results files the code wrote and must
appear verbatim in README.md. Run: python3 check_readme_numbers.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def expected():
    r = json.loads((ROOT / "results/results.json").read_text())
    ex = json.loads((ROOT / "results/example.json").read_text())
    models = json.loads((ROOT / "results/fleet_models.json").read_text())
    s = {row["n"]: row for row in r["single_decisions"]}
    loop = r["retrain_loop"]
    out = {
        "fleet size": f"{r['fleet_size']} models",
        "fleet models file agrees": f"{len(models)} models",
        "truth range": f"{pct(r['truth_acc_min'])} to {pct(r['truth_acc_max'])}",
        "truth set": f"{r['truth_set_size']:,}-doc truth set",
        "naive fp n=100": f"n=100 naive false promotions {pct(s[100]['naive_false_promotion_rate'])}",
        "naive fp n=200": f"n=200 naive false promotions {pct(s[200]['naive_false_promotion_rate'])}",
        "naive fp n=1000": f"n=1000 naive false promotions {pct(s[1000]['naive_false_promotion_rate'])}",
        "gate fp n=200": f"n=200 gate false promotions {pct(s[200]['paired_gate_false_promotion_rate'], 2)}",
        "gate catch n=200": f"n=200 gate catch rate {pct(s[200]['paired_gate_catch_rate'])}",
        "naive catch n=200": f"n=200 naive catch rate {pct(s[200]['naive_catch_rate'])}",
        "gate catch n=1000": f"n=1000 gate catch rate {pct(s[1000]['paired_gate_catch_rate'])}",
        "loop overstatement": f"overstates true accuracy by {loop['naive_fixed_set']['mean_reported_minus_true_pts']:.2f} pts",
        "loop fresh bad share": f"{pct(loop['naive_fresh_set']['share_promotions_clearly_worse'])} of promotions were clearly worse",
        "loop fresh below start": f"naive fresh-set runs ending below start {pct(loop['naive_fresh_set']['share_runs_ending_clearly_below_start'])}",
        "loop gate below start": f"gate runs ending below start {pct(loop['gate_fixed_set']['share_runs_ending_clearly_below_start'])}",
        "loop gains": (
            f"true gains {loop['naive_fixed_set']['mean_true_gain_pts']:.2f}, "
            f"{loop['naive_fresh_set']['mean_true_gain_pts']:.2f}, and "
            f"{loop['gate_fixed_set']['mean_true_gain_pts']:.2f} pts"
        ),
        "example eval": f"{pct(ex['candidate_acc'])} vs {pct(ex['incumbent_acc'])} on 200 examples",
        "example discordant": f"{ex['candidate_only_right']} vs {ex['incumbent_only_right']} disagreements, p = {ex['p_value_one_sided']}",
        "example truth": f"{pct(ex['candidate_truth_acc'], 2)} vs {pct(ex['incumbent_truth_acc'], 2)} on the truth set ({ex['truth_delta_pts']} pts)",
    }
    for row in r["single_decisions"]:
        out[f"table n={row['n']}"] = (
            f"| {row['n']:,} | {pct(row['naive_false_promotion_rate'])} | {pct(row['naive_catch_rate'])} | "
            f"{pct(row['paired_gate_false_promotion_rate'], 2)} | {pct(row['paired_gate_catch_rate'])} |"
        )
    for key, label in (
        ("naive_fixed_set", "Naive, one fixed eval set reused"),
        ("naive_fresh_set", "Naive, fresh eval set each round"),
        ("gate_fixed_set", "Paired gate, one fixed eval set"),
    ):
        L = loop[key]
        out[f"loop table {key}"] = (
            f"| {label} | {L['mean_true_gain_pts']:.2f} pts | {L['mean_reported_minus_true_pts']:.2f} pts | "
            f"{L['mean_promotions']:.2f} | {pct(L['share_promotions_clearly_worse'])} | "
            f"{pct(L['share_runs_ending_clearly_below_start'])} |"
        )
    return out


def check():
    readme = (ROOT / "README.md").read_text()
    missing = {k: v for k, v in expected().items() if v not in readme}
    return missing


if __name__ == "__main__":
    if "--print" in sys.argv:
        for k, v in expected().items():
            print(f"{k}: {v}")
        sys.exit(0)
    missing = check()
    for k, v in expected().items():
        print(("MISSING " if k in missing else "ok      ") + f"{k}: {v}")
    print(f"{len(expected()) - len(missing)}/{len(expected())} headline numbers match results files")
    sys.exit(1 if missing else 0)
