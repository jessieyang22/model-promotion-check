import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mpc.gate import decide, discordant, mcnemar_one_sided_p, report  # noqa: E402


def test_discordant_counts():
    inc = np.array([1, 1, 0, 0, 1], bool)
    cand = np.array([1, 0, 1, 1, 1], bool)
    assert discordant(inc, cand) == (2, 1)


def test_mcnemar_matches_scipy_binomtest():
    for b, c in [(7, 6), (15, 4), (0, 3), (10, 0), (30, 20)]:
        want = binomtest(b, b + c, 0.5, alternative="greater").pvalue
        assert abs(float(mcnemar_one_sided_p(b, c)) - want) < 1e-12


def test_no_disagreements_never_promotes():
    x = np.array([1, 0, 1, 0], bool)
    assert mcnemar_one_sided_p(0, 0) == 1.0
    assert not decide(x, x, "paired_gate")
    assert not decide(x, x, "naive")


def test_batch_and_single_agree():
    rng = np.random.default_rng(0)
    inc = rng.random((50, 200)) < 0.7
    cand = rng.random((50, 200)) < 0.72
    for rule in ("naive", "margin1pt", "paired_gate"):
        batch = decide(inc, cand, rule)
        single = np.array([decide(inc[i], cand[i], rule) for i in range(50)])
        assert (batch == single).all()


def test_gate_promotes_clear_win():
    inc = np.zeros(200, bool)
    cand = np.zeros(200, bool)
    cand[:20] = True
    assert decide(inc, cand, "paired_gate")
    assert report(inc, cand)["gate_says_promote"]


def test_example_pair_naive_yes_gate_no():
    ex = json.loads((ROOT / "results/example.json").read_text())
    assert ex["naive_says_promote"] and not ex["gate_says_promote"]
    assert ex["truth_delta_pts"] <= -0.5
    out = subprocess.run(
        [sys.executable, str(ROOT / "promote.py"), str(ROOT / "examples/incumbent.csv"), str(ROOT / "examples/candidate.csv")],
        capture_output=True, text=True, cwd=ROOT,
    )
    assert out.returncode == 1
    assert json.loads(out.stdout)["p_value_one_sided"] == ex["p_value_one_sided"]


def test_results_are_internally_consistent():
    r = json.loads((ROOT / "results/results.json").read_text())
    rows = r["single_decisions"]
    naive_fp = [row["naive_false_promotion_rate"] for row in rows]
    assert naive_fp == sorted(naive_fp, reverse=True), "bigger eval sets should cut false promotions"
    for row in rows:
        assert row["paired_gate_false_promotion_rate"] <= row["naive_false_promotion_rate"]
        assert row["paired_gate_catch_rate"] <= row["naive_catch_rate"]
