"""Promotion rules for "is the retrained model actually better?".

All rules look at the same thing: two models' per-example right/wrong on one
shared eval set. Only the examples where they disagree carry information,
so the paired gate tests those directly.
"""
import numpy as np
from scipy.stats import binom

RULES = ("naive", "margin1pt", "paired_gate")


def discordant(inc_ok, cand_ok):
    """b = candidate right where incumbent wrong; c = the reverse."""
    inc_ok = np.asarray(inc_ok, dtype=bool)
    cand_ok = np.asarray(cand_ok, dtype=bool)
    b = np.sum(cand_ok & ~inc_ok, axis=-1)
    c = np.sum(inc_ok & ~cand_ok, axis=-1)
    return b, c


def mcnemar_one_sided_p(b, c):
    """Exact one-sided McNemar p-value for 'candidate is better'.

    Under no difference each disagreement is a fair coin, so
    p = P(Binomial(b + c, 0.5) >= b). With no disagreements p = 1.
    """
    b = np.asarray(b)
    c = np.asarray(c)
    n = b + c
    p = binom.sf(b - 1, n, 0.5)
    return np.where(n == 0, 1.0, p)


def decide(inc_ok, cand_ok, rule="paired_gate", alpha=0.05):
    """Return True where the rule would promote the candidate.

    Works on one pair (1-D arrays) or a batch (2-D arrays, one row per trial).
    """
    inc_ok = np.asarray(inc_ok, dtype=bool)
    cand_ok = np.asarray(cand_ok, dtype=bool)
    n = inc_ok.shape[-1]
    b, c = discordant(inc_ok, cand_ok)
    delta = (b - c) / n
    if rule == "naive":
        return delta > 0
    if rule == "margin1pt":
        return delta >= 0.01
    if rule == "paired_gate":
        return mcnemar_one_sided_p(b, c) < alpha
    raise ValueError(f"unknown rule {rule}")


def report(inc_ok, cand_ok, alpha=0.05):
    """Human-readable summary for one incumbent vs candidate comparison."""
    inc_ok = np.asarray(inc_ok, dtype=bool)
    cand_ok = np.asarray(cand_ok, dtype=bool)
    n = len(inc_ok)
    b, c = discordant(inc_ok, cand_ok)
    p = float(mcnemar_one_sided_p(b, c))
    return dict(
        n=int(n),
        incumbent_acc=round(float(inc_ok.mean()), 4),
        candidate_acc=round(float(cand_ok.mean()), 4),
        delta_pts=round(100 * float(cand_ok.mean() - inc_ok.mean()), 2),
        candidate_only_right=int(b),
        incumbent_only_right=int(c),
        p_value_one_sided=round(p, 4),
        naive_says_promote=bool(b > c),
        gate_says_promote=bool(p < alpha),
    )
