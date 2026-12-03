"""Step 1 (CPU, a few minutes): word statistics per arXiv category, train split only.

Counts, for every primary category, how many train documents contain each
word. Later steps use these counts to decide which words are *domain terms*
of a category (much more frequent in that category than in the rest of the
corpus), to pick cloze targets and distractors, and to measure how far a
category's vocabulary is from the head categories.

Output: data/part4/vocab_stats.npz
"""
import argparse
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.feature_extraction.text import CountVectorizer

from common import WORD_PATTERN, WORK_DIR, config, ensure_dirs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--min-df", type=int, default=5, help="drop words in fewer train docs")
    parser.add_argument("--limit", type=int, help="only use the first N train docs (smoke test)")
    args = parser.parse_args()
    ensure_dirs()
    t0 = time.time()

    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=["id", "text", "primary_category"])
    if args.limit:
        train = train.iloc[: args.limit]
    topics = pd.read_parquet(config.SELECTION_DIR / "topics.parquet", columns=["id", "group", "split"])
    train = train.merge(topics[topics["split"] == "train"][["id", "group"]], on="id", how="left", validate="one_to_one")
    if train["group"].isna().any():
        raise ValueError("Some train documents have no head/mid/tail group in topics.parquet")

    vectorizer = CountVectorizer(token_pattern=WORD_PATTERN, lowercase=True, min_df=min(args.min_df, len(train)),
                                 dtype=np.int32)
    counts = vectorizer.fit_transform(train["text"].tolist()).tocsr()
    present = counts.copy()
    present.data[:] = 1

    categories = np.array(sorted(train["primary_category"].unique()))
    cat_index = pd.Series(np.arange(len(categories)), index=categories)
    rows = cat_index.loc[train["primary_category"]].to_numpy()
    indicator = sp.csr_matrix((np.ones(len(train), dtype=np.int32), (rows, np.arange(len(train)))),
                              shape=(len(categories), len(train)))
    cat_df = (indicator @ present).toarray().astype(np.int32)   # docs in category containing word
    cat_tf = (indicator @ counts).toarray().astype(np.int64)    # occurrences of word in category
    cat_docs = np.bincount(rows, minlength=len(categories)).astype(np.int64)
    group_of = train.groupby("primary_category")["group"].first().loc[categories].to_numpy()

    out = WORK_DIR / "vocab_stats.npz"
    np.savez_compressed(
        out, vocab=np.array(vectorizer.get_feature_names_out(), dtype=str), categories=categories.astype(str),
        groups=group_of.astype(str), cat_df=cat_df, cat_tf=cat_tf, cat_docs=cat_docs,
    )
    print(f"{len(train):,} train docs, {len(categories)} categories, {counts.shape[1]:,} words "
          f"-> {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
