"""Train a fleet of retrained text classifiers and save their predictions.

This stands in for the "fleet of continuously improving models" a team keeps
retraining: same task, different training-data sizes, features, model types,
and settings. Every model is scored on two disjoint parts of the official
20 Newsgroups test split:

* eval pool (2,532 docs): small eval sets are sampled from here, like the
  100 to 1,000 example test suites teams gate promotions on.
* truth set (5,000 docs): never used for decisions. A model's accuracy here
  is treated as its real quality.
"""
import json
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import RidgeClassifier, SGDClassifier
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC

from .data import load_split

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"

EVAL_POOL = 2532
SEED = 0

VECTORIZERS = {
    "uni": dict(sublinear_tf=True, min_df=2, max_df=0.5, stop_words="english"),
    "bi": dict(sublinear_tf=True, min_df=2, max_df=0.5, ngram_range=(1, 2), max_features=200_000),
}

CLASSIFIERS = {
    "svc_C0.1": lambda: LinearSVC(C=0.1),
    "svc_C0.5": lambda: LinearSVC(C=0.5),
    "svc_C2": lambda: LinearSVC(C=2.0),
    "cnb_a0.05": lambda: ComplementNB(alpha=0.05),
    "cnb_a0.3": lambda: ComplementNB(alpha=0.3),
    "cnb_a1": lambda: ComplementNB(alpha=1.0),
    "sgd_a5e-5": lambda: SGDClassifier(loss="modified_huber", alpha=5e-5, max_iter=30, tol=None, random_state=SEED),
    "sgd_a2e-4": lambda: SGDClassifier(loss="modified_huber", alpha=2e-4, max_iter=30, tol=None, random_state=SEED),
    "ridge_a1": lambda: RidgeClassifier(alpha=1.0, solver="sparse_cg"),
    "ridge_a3": lambda: RidgeClassifier(alpha=3.0, solver="sparse_cg"),
}

TRAIN_FRACS = [0.4, 0.7, 1.0]


def split_test(n_test: int):
    rng = np.random.default_rng(SEED)
    perm = rng.permutation(n_test)
    return perm[:EVAL_POOL], perm[EVAL_POOL:]


def build():
    RESULTS.mkdir(exist_ok=True)
    tr_docs, tr_y, names = load_split("train")
    te_docs, te_y, _ = load_split("test")
    eval_idx, truth_idx = split_test(len(te_docs))
    rng = np.random.default_rng(SEED + 1)
    train_perm = rng.permutation(len(tr_docs))

    rows, eval_correct, truth_correct = [], [], []
    for frac in TRAIN_FRACS:
        sub = train_perm[: int(round(frac * len(tr_docs)))]
        sub_docs = [tr_docs[i] for i in sub]
        for vname, vkw in VECTORIZERS.items():
            vec = TfidfVectorizer(**vkw)
            Xtr = vec.fit_transform(sub_docs)
            Xte = vec.transform(te_docs)
            for cname, make in CLASSIFIERS.items():
                t0 = time.time()
                clf = make().fit(Xtr, tr_y[sub])
                pred = clf.predict(Xte)
                ok = pred == te_y
                name = f"{cname}|{vname}|train{int(frac*100)}"
                rows.append(
                    dict(
                        model=name,
                        classifier=cname,
                        features=vname,
                        train_frac=frac,
                        n_train=len(sub),
                        eval_pool_acc=float(ok[eval_idx].mean()),
                        truth_acc=float(ok[truth_idx].mean()),
                        fit_seconds=round(time.time() - t0, 2),
                    )
                )
                eval_correct.append(ok[eval_idx])
                truth_correct.append(ok[truth_idx])
                print(f"{name:32s} truth={ok[truth_idx].mean():.4f}")

    np.savez_compressed(
        RESULTS / "fleet_predictions.npz",
        eval_correct=np.array(eval_correct, dtype=bool),
        truth_correct=np.array(truth_correct, dtype=bool),
        models=np.array([r["model"] for r in rows]),
    )
    (RESULTS / "fleet_models.json").write_text(json.dumps(rows, indent=2))
    return rows


if __name__ == "__main__":
    build()
