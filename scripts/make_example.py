"""Write one real incumbent/candidate pair as CSVs for promote.py.

Picks the first 200-example eval set (fixed seed) where the candidate scores
higher on the eval set but is clearly worse (at least 0.5 pts) on the
5,000-doc truth set. Records the truth numbers in results/example.json.
"""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from mpc.gate import report  # noqa: E402

z = np.load(ROOT / "results/fleet_predictions.npz")
ev, tr, models = z["eval_correct"], z["truth_correct"], list(z["models"])
truth = tr.mean(axis=1)
rng = np.random.default_rng(7)
while True:
    i, j = rng.choice(len(models), 2, replace=False)
    idx = np.sort(rng.choice(ev.shape[1], 200, replace=False))
    if ev[j, idx].mean() > ev[i, idx].mean() and truth[j] - truth[i] <= -0.005:
        break
for name, m in (("incumbent", i), ("candidate", j)):
    with open(ROOT / f"examples/{name}.csv", "w") as f:
        f.write("id,correct\n")
        for k in idx:
            f.write(f"eval{k},{int(ev[m, k])}\n")
rep = report(ev[i, idx], ev[j, idx])
rep.update(
    incumbent_model=models[i],
    candidate_model=models[j],
    incumbent_truth_acc=round(float(truth[i]), 4),
    candidate_truth_acc=round(float(truth[j]), 4),
    truth_delta_pts=round(100 * float(truth[j] - truth[i]), 2),
)
(ROOT / "results/example.json").write_text(json.dumps(rep, indent=2))
print(json.dumps(rep, indent=2))
