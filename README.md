# model-promotion-check

How often does "the retrained model scored higher on the eval set" pick a model that is actually worse? And what does a paired significance gate cost you in missed real improvements?

This repo answers that with 60 models of a real public text-classification task, then ships a small gate (`promote.py`) that any retrain loop or coding agent can call before it swaps a model in.

## Why this exists

[Ashr](https://ashr.io) (YC W26, San Francisco) describes itself as "the coding agent for machine learning" that can "curate data, train, eval, and serve models," and its site says it "grades every candidate model in your own environment" ([ashr.io](https://ashr.io), [YC profile](https://www.ycombinator.com/companies/ashr)). Its YC profile describes customers building "fleets of continuously improving models." An earlier Ashr launch post covered testing AI agents against simulated users ([launch post](https://www.ycombinator.com/launches/PZG-ashr-mimic-your-production-environment-and-users-to-catch-agent-fails)).

Any loop like that has to decide, over and over, whether a candidate beats the incumbent. The eval sets used for that call are often small (a few hundred examples), and the two models are scored on the same examples. This repo measures how much that decision rule matters. It is an independent build from public information only, not affiliated with Ashr.

## What I built

1. **A fleet of 60 models** (`mpc/fleet.py`). TF-IDF text classifiers on 20 Newsgroups (20 topics): 10 classifier settings (linear SVM, complement naive Bayes, SGD, ridge) by 2 feature sets (unigrams, unigrams plus bigrams) by 3 training-data sizes (40%, 70%, 100% of the 11,314 training posts). This is a stand-in for the many retrained versions of one model a team accumulates.
2. **A split of the official test set** (7,532 posts) into a 2,532-post eval pool and a 5,000-doc truth set. Small eval sets are drawn from the pool. The truth set is never used for a decision, and a model's accuracy on it is treated as its real quality. True accuracy across the fleet runs from 64.1% to 72.1%.
3. **Three promotion rules** (`mpc/gate.py`), all on the same per-example right/wrong results:
   - `naive`: promote if the candidate's eval accuracy is higher.
   - `margin1pt`: promote if it is higher by at least 1 point.
   - `paired_gate`: one-sided exact McNemar test on the examples where the two models disagree, promote if p < 0.05.
4. **A Monte Carlo** (`mpc/simulate.py`, fixed seed). Part 1 runs 20,000 random incumbent vs candidate decisions at each eval size from 100 to 2,532. Part 2 runs 2,000 retrain loops of 30 rounds each, with a 200-example eval set.
5. **A CLI** (`promote.py`) that takes two `id,correct` CSVs and returns a JSON verdict, exiting 0 to promote and 1 to hold.

Definitions. A candidate is "clearly worse" if its truth-set accuracy is at least 0.5 points below the incumbent's, and "clearly better" if it is at least 1 point above. The false promotion rate is the share of clearly worse candidates a rule promotes. The catch rate is the share of clearly better candidates it promotes.

## Results

### Single decisions (20,000 random pairs per eval size)

| Eval set size | Naive false promotions | Naive catch rate | Paired gate false promotions | Paired gate catch rate |
|---|---|---|---|---|
| 100 | 19.2% | 76.4% | 0.55% | 16.9% |
| 200 | 15.2% | 84.0% | 0.45% | 29.8% |
| 500 | 9.3% | 92.8% | 0.25% | 54.7% |
| 1,000 | 5.3% | 96.9% | 0.10% | 72.7% |
| 2,532 | 1.6% | 99.3% | 0.00% | 89.8% |

Headlines, each checked against `results/results.json` by `check_readme_numbers.py`:

- n=200 naive false promotions 15.2%. With a 200-example eval set, "higher score wins" promoted a clearly worse model about 1 time in 7.
- n=100 naive false promotions 19.2%, and n=1000 naive false promotions 5.3%. Eval set size is the biggest lever.
- n=200 gate false promotions 0.45%. The paired gate almost never promotes a clearly worse model.
- The cost is real. n=200 gate catch rate 29.8%, versus n=200 naive catch rate 84.0%. At 200 examples the gate holds back most real 1 point gains, so the gate tells you when the eval set is too small to decide, not only which model won. n=1000 gate catch rate 72.7%.
- A 1 point margin rule (`margin1pt`) sits in between. At n=100 it is the same as naive, since one example is already 1 point.

### Retrain loop (2,000 runs, 30 challengers each, 200-example eval set)

| Setting | Mean true gain | Reported minus true accuracy | Promotions per run | Promotions that were clearly worse | Runs ending clearly below start |
|---|---|---|---|---|---|
| Naive, one fixed eval set reused | 2.05 pts | 1.29 pts | 2.35 | 19.0% | 8.9% |
| Naive, fresh eval set each round | 1.76 pts | 0.02 pts | 7.79 | 33.6% | 14.8% |
| Paired gate, one fixed eval set | 1.38 pts | 0.40 pts | 0.51 | 3.0% | 1.4% |

- Reusing one eval set with the naive rule, the winning model's eval score overstates true accuracy by 1.29 pts on average. The loop selects for models that got lucky on those 200 examples.
- Drawing a fresh eval set every round removes that bias, but 33.6% of promotions were clearly worse, since the incumbent keeps getting knocked off by noise. That gives naive fresh-set runs ending below start 14.8%, versus gate runs ending below start 1.4%.
- Mean true gains 2.05, 1.76, and 1.38 pts for the three settings. The naive fixed-set loop gained the most here, because it moves the most and the fleet has many good models. The gate trades some upside for almost never going backwards, and it reports a number that is much closer to the truth.

### One real pair (`examples/`)

On one 200-example eval set, candidate `sgd_a2e-4|uni|train70` scored 66.0% vs 65.5% on 200 examples against incumbent `sgd_a2e-4|bi|train100`. The naive rule promotes it. The two models disagreed on only 13 examples, 7 vs 6 disagreements, p = 0.5, so the gate holds. On the truth set the candidate is worse, 69.16% vs 70.26% on the truth set (-1.1 pts).

```
$ python3 promote.py examples/incumbent.csv examples/candidate.csv
{
  "n": 200,
  "incumbent_acc": 0.655,
  "candidate_acc": 0.66,
  "delta_pts": 0.5,
  "candidate_only_right": 7,
  "incumbent_only_right": 6,
  "p_value_one_sided": 0.5,
  "naive_says_promote": true,
  "gate_says_promote": false,
  "ids_only_in_one_file": 0
}
# exit code 1 = hold the incumbent
```

## How it could plug in

A retrain loop that writes per-example right/wrong for the incumbent and the candidate on the same eval set can call `promote.py` (or `mpc.gate.decide`) as the last step. When the gate says hold but the naive delta is positive, the useful next action is usually "grow the eval set," and the table above gives a sense of how big it needs to be.

## How to run

```
pip install -r requirements.txt
./run_all.sh
```

`run_all.sh` downloads the public archive (about 14 MB, checksum verified), trains the 60 models (about 70 seconds on a laptop), runs the simulation (about 30 seconds), writes `results/`, runs the tests, and runs the README number check.

Files written: `results/fleet_models.json` (each model's settings and accuracies), `results/fleet_predictions.npz` (per-example right/wrong), `results/results.json` (all simulation numbers), `results/example.json`.

## Limits

- One task (topic classification) and one model family (TF-IDF linear models). Disagreement rates between LLM checkpoints on generation tasks will differ, which changes the exact rates but not the direction.
- Accuracy only. Graded or LLM-judged scores need a paired test on the score differences (for example a paired bootstrap or sign test) instead of McNemar.
- The truth set has its own noise. With 5,000 docs the standard error of one model's accuracy is about 0.65 pts, which is why "clearly worse" uses a 0.5 point cutoff rather than any negative difference.
- Candidates here are drawn at random from a fixed fleet. A real loop's candidates are usually correlated with the incumbent, which raises agreement and makes the gate more decisive at a given n.
- The loop sim tests a single gate setting (alpha 0.05, no multiple-comparison correction across rounds).

## Data and license

Data is the public 20 Newsgroups "bydate" split (Jason Rennie's distribution, the archive scikit-learn downloads). The data is not committed. `scripts/get_data.sh` fetches it. Code is MIT licensed.
