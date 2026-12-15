"""Monte Carlo of promotion decisions on small eval sets.

Part 1, single decisions: pick a random incumbent and challenger from the
fleet, draw an eval set of n examples from the eval pool, and apply each rule.
Compare the decision with the truth-set accuracy difference.

Part 2, a retrain loop: one incumbent faces 30 challengers in a row, as in a
nightly retrain. Compare reusing one fixed 200-example eval set, drawing a
fresh one each round, and gating on the fixed set.
"""
import json
from pathlib import Path

import numpy as np

from .gate import RULES, decide

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

SEED = 20261215
EVAL_SIZES = [100, 200, 500, 1000, 2532]
TRIALS = 20_000
WORSE = -0.005   # truth delta at or below -0.5 pts = clearly worse
BETTER = 0.01    # truth delta at or above +1 pt = clearly better
LOOP_RUNS = 2_000
LOOP_ROUNDS = 30
LOOP_N = 200


def load():
    z = np.load(RESULTS / "fleet_predictions.npz")
    return z["eval_correct"], z["truth_correct"], list(z["models"])


def sample_sets(rng, pool, n, k):
    if n >= pool:
        return np.tile(np.arange(pool), (k, 1))
    return np.argsort(rng.random((k, pool)), axis=1)[:, :n]


def single_decisions(eval_ok, truth_acc, rng):
    m, pool = eval_ok.shape
    out = []
    for n in EVAL_SIZES:
        inc = rng.integers(0, m, TRIALS)
        cand = (inc + rng.integers(1, m, TRIALS)) % m
        tdelta = truth_acc[cand] - truth_acc[inc]
        worse = tdelta <= WORSE
        better = tdelta >= BETTER
        promote = {r: np.zeros(TRIALS, bool) for r in RULES}
        for s in range(0, TRIALS, 2_000):
            sl = slice(s, s + 2_000)
            idx = sample_sets(rng, pool, n, len(inc[sl]))
            inc_ok = np.take_along_axis(eval_ok[inc[sl]], idx, axis=1)
            cand_ok = np.take_along_axis(eval_ok[cand[sl]], idx, axis=1)
            for r in RULES:
                promote[r][sl] = decide(inc_ok, cand_ok, r)
        row = dict(n=n, trials=TRIALS, pairs_clearly_worse=int(worse.sum()), pairs_clearly_better=int(better.sum()))
        for r in RULES:
            p = promote[r]
            row[f"{r}_false_promotion_rate"] = round(float(p[worse].mean()), 4)
            row[f"{r}_catch_rate"] = round(float(p[better].mean()), 4)
            bad = p & worse
            row[f"{r}_share_of_promotions_clearly_worse"] = round(float(bad.sum() / max(p.sum(), 1)), 4)
        out.append(row)
    return out


def retrain_loop(eval_ok, truth_acc, rng):
    m, pool = eval_ok.shape
    settings = {
        "naive_fixed_set": ("naive", False),
        "naive_fresh_set": ("naive", True),
        "gate_fixed_set": ("paired_gate", False),
    }
    res = {}
    starts = rng.integers(0, m, LOOP_RUNS)
    challengers = rng.integers(0, m, (LOOP_RUNS, LOOP_ROUNDS))
    fixed_sets = sample_sets(rng, pool, LOOP_N, LOOP_RUNS)
    fresh_sets = [sample_sets(rng, pool, LOOP_N, LOOP_ROUNDS) for _ in range(LOOP_RUNS)]
    for name, (rule, fresh) in settings.items():
        gains, gaps, promos, bad_promos, below_start = [], [], [], [], []
        for k in range(LOOP_RUNS):
            inc = starts[k]
            start_truth = truth_acc[inc]
            n_prom = n_bad = 0
            last_set = fixed_sets[k]
            for t in range(LOOP_ROUNDS):
                cand = challengers[k, t]
                if cand == inc:
                    continue
                idx = fresh_sets[k][t] if fresh else fixed_sets[k]
                if decide(eval_ok[inc, idx], eval_ok[cand, idx], rule):
                    if truth_acc[cand] - truth_acc[inc] <= WORSE:
                        n_bad += 1
                    n_prom += 1
                    inc = cand
                    last_set = idx
            reported = eval_ok[inc, last_set].mean()
            gains.append(truth_acc[inc] - start_truth)
            gaps.append(reported - truth_acc[inc])
            promos.append(n_prom)
            bad_promos.append(n_bad)
            below_start.append(truth_acc[inc] - start_truth <= WORSE)
        res[name] = dict(
            mean_true_gain_pts=round(100 * float(np.mean(gains)), 2),
            mean_reported_minus_true_pts=round(100 * float(np.mean(gaps)), 2),
            mean_promotions=round(float(np.mean(promos)), 2),
            share_promotions_clearly_worse=round(float(np.sum(bad_promos) / max(np.sum(promos), 1)), 4),
            share_runs_ending_clearly_below_start=round(float(np.mean(below_start)), 4),
        )
    return res


def run():
    eval_ok, truth_ok, models = load()
    truth_acc = truth_ok.mean(axis=1)
    rng = np.random.default_rng(SEED)
    single = single_decisions(eval_ok, truth_acc, rng)
    loop = retrain_loop(eval_ok, truth_acc, rng)
    summary = dict(
        fleet_size=len(models),
        truth_set_size=int(truth_ok.shape[1]),
        eval_pool_size=int(eval_ok.shape[1]),
        truth_acc_min=round(float(truth_acc.min()), 4),
        truth_acc_max=round(float(truth_acc.max()), 4),
        best_model=models[int(np.argmax(truth_acc))],
        worse_threshold_pts=100 * WORSE,
        better_threshold_pts=100 * BETTER,
        seed=SEED,
        single_decisions=single,
        retrain_loop=dict(runs=LOOP_RUNS, rounds=LOOP_ROUNDS, eval_n=LOOP_N, **loop),
    )
    (RESULTS / "results.json").write_text(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
