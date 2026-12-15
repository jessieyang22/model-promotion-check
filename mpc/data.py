"""Load the public 20 Newsgroups "bydate" split.

The archive is the same file scikit-learn's fetch_20newsgroups uses
(https://ndownloader.figshare.com/files/5975967). Run scripts/get_data.sh
once to put it in data_cache/. Headers, signatures, and quoted replies are
stripped with scikit-learn's own helpers so the task is about the message text.
"""
from pathlib import Path

import numpy as np
from sklearn.datasets import load_files
from sklearn.datasets._twenty_newsgroups import (
    strip_newsgroup_footer,
    strip_newsgroup_header,
    strip_newsgroup_quoting,
)

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "data_cache"


def _clean(text: str) -> str:
    text = strip_newsgroup_header(text)
    text = strip_newsgroup_footer(text)
    text = strip_newsgroup_quoting(text)
    return text


def load_split(split: str):
    folder = CACHE / f"20news-bydate-{split}"
    if not folder.exists():
        raise FileNotFoundError(f"{folder} missing. Run scripts/get_data.sh first.")
    bunch = load_files(str(folder), encoding="latin-1", shuffle=False)
    docs = [_clean(t) for t in bunch.data]
    return docs, np.asarray(bunch.target), list(bunch.target_names)
