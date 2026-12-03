"""Step 3 (CPU, ~5-10 min): build the domain-term cloze set with retrieved context.

Each item is one held-out paper. We cut its text just before a *domain term*
(a word much more typical of the paper's category than of the rest of the
corpus) that has not appeared earlier in the text, and ask which of four words
comes next: the true term or three distractor terms from the same category
with similar corpus frequency. No model is involved in building the items, and
the same items are used for every checkpoint.

Each item also carries two contexts for the retrieval-augmented condition:
  rag      the 2 most similar train abstracts to the text before the blank
           (TF-IDF search over the train split, near-duplicates of the paper removed)
  control  the retrieved abstracts of a different item from another category in
           the same group. Same amount of extra text, but not relevant.

Output: data/part4/cloze_<split>.jsonl and reports/part4/cloze_<split>_build.json
"""
import argparse
import json
import re
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from common import GROUPS, REPORT_DIR, WORD_PATTERN, WORK_DIR, VocabStats, config, ensure_dirs, words, write_json

SURFACE_RE = re.compile(r"(?<![A-Za-z\-])([A-Za-z][A-Za-z\-]*[A-Za-z])(?![A-Za-z\-])")


def match_case(word: str, like: str) -> str:
    return word[0].upper() + word[1:] if like[0].isupper() else word


def choose_target(text: str, category: str, stats: VocabStats, args, rng):
    """Return (char_start, surface, lower_word, specificity) or None.

    One eligible domain term is drawn at random, so items cover typical terms
    rather than only the most extreme (rarest) ones."""
    spec = stats.specificity(category)
    if spec is None:
        return None
    cat_df = stats.cat_df[stats.cat_index[category]]
    split_at = text.find("\n\n")
    abstract_start = split_at + 2 if split_at >= 0 else 0
    seen = set(words(text[:abstract_start]))
    abstract_words_before = 0
    eligible_terms = []
    for match in SURFACE_RE.finditer(text):
        surface = match.group(1)
        word = surface.lower()
        start = match.start(1)
        eligible = (
            start >= abstract_start
            and word not in seen
            and abstract_words_before >= args.min_prefix_words
            and len(word) >= args.min_len
            and (surface.islower() or (surface[0].isupper() and surface[1:].islower()))
            and start > 0 and text[start - 1] == " "
        )
        if eligible:
            i = stats.word_index.get(word)
            if i is not None and spec[i] >= args.min_spec and cat_df[i] >= args.min_cat_df:
                eligible_terms.append((start, surface, word, float(spec[i])))
        if start >= abstract_start:
            abstract_words_before += 1
        seen.add(word)
    if not eligible_terms:
        return None
    return eligible_terms[rng.integers(len(eligible_terms))]


def choose_distractors(word: str, text_words: set, category: str, stats: VocabStats, rng, args):
    mask = stats.domain_mask(category, args.min_spec, args.min_cat_df)
    candidates = np.flatnonzero(mask)
    vocab = stats.vocab
    candidates = np.array([i for i in candidates
                           if len(vocab[i]) >= args.min_len and vocab[i] != word and vocab[i] not in text_words])
    if len(candidates) < 3:
        return None
    gold_df = stats.total_df[stats.word_index[word]]
    df = stats.total_df[candidates]
    near = candidates[(df >= gold_df / 4) & (df <= gold_df * 4)]
    pool = near if len(near) >= 3 else candidates
    return [str(vocab[i]) for i in rng.choice(pool, size=3, replace=False)]


def build_index(train: pd.DataFrame):
    vectorizer = TfidfVectorizer(token_pattern=WORD_PATTERN, lowercase=True, sublinear_tf=True, min_df=2,
                                 max_df=0.5, stop_words="english", dtype=np.float32)
    matrix = vectorizer.fit_transform(train["text"].tolist()).tocsr()
    return vectorizer, matrix


def retrieve(vectorizer, matrix, train_titles, queries, full_texts, titles, k, dup_cos, top=20, chunk=64):
    """Top-k train rows per query, dropping near-duplicates of the held-out paper."""
    query_m = vectorizer.transform(queries)
    full_m = vectorizer.transform(full_texts)
    results = []
    for first in range(0, len(queries), chunk):
        scores = (query_m[first : first + chunk] @ matrix.T).toarray()
        for row in range(scores.shape[0]):
            q = first + row
            row_scores = scores[row]
            order = np.argpartition(-row_scores, min(top, len(row_scores) - 1))[:top]
            order = order[np.argsort(-row_scores[order])]
            dup = (matrix[order] @ full_m[q].T).toarray().ravel()
            kept = [int(j) for j, d in zip(order, dup)
                    if scores[row, j] > 0 and d < dup_cos and train_titles[j] != titles[q]][:k]
            results.append(kept)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--per-group", type=int, default=1000, help="papers sampled per head/mid/tail group")
    parser.add_argument("--k", type=int, default=2, help="retrieved abstracts per item")
    parser.add_argument("--min-spec", type=float, default=3.0)
    parser.add_argument("--min-cat-df", type=int, default=5)
    parser.add_argument("--min-len", type=int, default=5)
    parser.add_argument("--min-prefix-words", type=int, default=15)
    parser.add_argument("--dup-cos", type=float, default=0.5, help="drop retrieved docs this similar to the paper")
    parser.add_argument("--train-limit", type=int, help="index only the first N train docs (smoke test)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    ensure_dirs()
    t0 = time.time()
    rng = np.random.default_rng(args.seed)
    stats = VocabStats()

    held = pd.read_parquet(config.PROCESSED_DIR / f"{args.split}.parquet", columns=["id", "title", "text", "primary_category"])
    topics = pd.read_parquet(config.SELECTION_DIR / "topics.parquet", columns=["id", "group", "split"])
    held = held.merge(topics[topics["split"] == args.split][["id", "group"]], on="id", how="left", validate="one_to_one")
    held = held.sort_values("id").reset_index(drop=True)

    skipped = {"no_target": 0, "no_distractors": 0, "no_retrieval": 0}
    items = []
    for group in GROUPS:
        pool = held[held["group"] == group]
        order = rng.permutation(len(pool))
        taken = 0
        for row in pool.iloc[order].itertuples(index=False):
            if taken >= args.per_group:
                break
            target = choose_target(row.text, row.primary_category, stats, args, rng)
            if target is None:
                skipped["no_target"] += 1
                continue
            start, surface, word, spec = target
            text_words = set(words(row.text))
            distractors = choose_distractors(word, text_words, row.primary_category, stats, rng, args)
            if distractors is None:
                skipped["no_distractors"] += 1
                continue
            items.append({
                "doc_id": row.id, "group": group, "category": row.primary_category, "title": row.title,
                "prefix": row.text[:start].rstrip(" "), "full_text": row.text, "gold_word": word,
                "candidates": [" " + surface] + [" " + match_case(d, surface) for d in distractors],
                "gold_specificity": spec,
            })
            taken += 1
    print(f"selected {len(items)} items; skipped {skipped} ({time.time() - t0:.0f}s)")
    if not items:
        raise SystemExit("No cloze items could be built. Check vocab_stats.npz and the settings.")

    train = pd.read_parquet(config.PROCESSED_DIR / "train.parquet", columns=["id", "title", "text"])
    quality_path = config.SELECTION_DIR / "quality.parquet"
    if quality_path.exists():
        contaminated = pd.read_parquet(quality_path, columns=["id", "contaminated"])
        bad = set(contaminated.loc[contaminated["contaminated"], "id"])
        train = train[~train["id"].isin(bad)]
        print(f"removed {len(bad)} train docs flagged as test/val leakage from the index")
    if args.train_limit:
        train = train.iloc[: args.train_limit]
    train = train.reset_index(drop=True)
    vectorizer, matrix = build_index(train)
    print(f"indexed {len(train):,} train docs ({time.time() - t0:.0f}s)")

    norm = lambda s: re.sub(r"\W+", " ", s.lower()).strip()
    train_titles = train["title"].map(norm).to_numpy()
    hits = retrieve(vectorizer, matrix, train_titles, [it["prefix"] for it in items],
                    [it["full_text"] for it in items], [norm(it["title"]) for it in items], args.k, args.dup_cos)
    texts = train["text"].to_numpy()
    ids = train["id"].to_numpy()
    for item, kept in zip(items, hits):
        item["rag_ids"] = [str(ids[j]) for j in kept]
        item["rag"] = [str(texts[j]) for j in kept]
        item["_rag_words"] = set().union(*(set(words(t)) for t in item["rag"])) if item["rag"] else set()
        item["gold_in_rag"] = item["gold_word"] in item["_rag_words"]

    # Control context: the retrieved abstracts of another item, same group, other category,
    # chosen so that they do not contain this item's answer.
    for group in GROUPS:
        members = [it for it in items if it["group"] == group]
        for item in members:
            options = [o for o in members if o["category"] != item["category"] and o["rag"]
                       and item["gold_word"] not in o["_rag_words"]]
            donor = options[rng.integers(len(options))] if options else None
            item["control"] = donor["rag"] if donor else []
            item["control_from"] = donor["doc_id"] if donor else None
    for item in items:
        if not item["rag"] or not item["control"]:
            skipped["no_retrieval"] += 1
    items = [it for it in items if it["rag"] and it["control"]]
    for n, item in enumerate(items):
        item["item_id"] = n
        del item["full_text"], item["_rag_words"]

    out = WORK_DIR / f"cloze_{args.split}.jsonl"
    with out.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item) + "\n")
    frame = pd.DataFrame(items)
    summary = {
        "split": args.split, "settings": vars(args), "items": len(items), "skipped": skipped,
        "items_by_group": frame["group"].value_counts().to_dict(),
        "categories_by_group": frame.groupby("group")["category"].nunique().to_dict(),
        "gold_in_retrieved_context_by_group": frame.groupby("group")["gold_in_rag"].mean().round(4).to_dict(),
        "examples": [{k: it[k] for k in ("group", "category", "candidates")} | {"prefix_end": it["prefix"][-160:]}
                     for it in items[:: max(1, len(items) // 6)][:6]],
    }
    write_json(REPORT_DIR / f"cloze_{args.split}_build.json", summary)
    print(json.dumps({k: summary[k] for k in ("items", "skipped", "items_by_group",
                                             "gold_in_retrieved_context_by_group")}, indent=2))
    print(f"wrote {out} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
