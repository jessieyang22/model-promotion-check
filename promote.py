"""Should the retrained model replace the current one?

Usage:
    python3 promote.py incumbent.csv candidate.csv [--alpha 0.05]

Each CSV has one row per eval example with columns `id` and `correct`
(1 or 0, or true/false). Rows are joined on `id`, so both models must be
scored on the same examples. Prints a JSON verdict and exits 0 if the
paired gate says promote, 1 if not (so a CI step or a coding agent can call it).
"""
import argparse
import csv
import json
import sys

import numpy as np

from mpc.gate import report


def read(path):
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    out = {}
    for r in rows:
        v = str(r["correct"]).strip().lower()
        out[r["id"]] = v in ("1", "true", "yes", "1.0")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("incumbent")
    ap.add_argument("candidate")
    ap.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args(argv)
    inc, cand = read(a.incumbent), read(a.candidate)
    ids = sorted(set(inc) & set(cand))
    if not ids:
        print(json.dumps({"error": "no shared ids"}))
        return 2
    rep = report(np.array([inc[i] for i in ids]), np.array([cand[i] for i in ids]), a.alpha)
    rep["ids_only_in_one_file"] = len(set(inc) ^ set(cand))
    print(json.dumps(rep, indent=2))
    return 0 if rep["gate_says_promote"] else 1


if __name__ == "__main__":
    sys.exit(main())
