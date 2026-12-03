"""Step 5b (CPU): which words got easier or harder under tail-aware selection?

Uses the per-token losses saved by eval_losses.py (17M models only). Tokens are
grouped back into words, and each word is put in one class:

  domain term         a word much more typical of the paper's category than of the
                      rest of the corpus (same rule as the cloze targets)
  other content word  any other alphabetic word
  function word       English stop words (the, of, which, ...)
  number              contains a digit
  math/LaTeX          contains $ \\ ^ _ { }
  end-of-text         the document-end token
  punctuation/format  everything else

For each class and head/mid/tail group we report the mean word loss under
random and tail-aware (paired by seed), the difference, and what share of the
group's total loss change the class accounts for. We also list the domain
terms whose loss changed most.
"""
import argparse
import re
import warnings

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

from common import (GROUPS, REPORT_DIR, WORK_DIR, VocabStats, load_tokenizer, markdown_table, split_bin,
                    split_docs)

EDGE = re.compile(r"^[^a-z]+|[^a-z]+$")
ALPHA = re.compile(r"^[a-z][a-z\-]*[a-z]$")
MATH = set("$\\^_{}")


def base_class(text: str) -> tuple[str, str]:
    lower = text.strip().lower()
    if not lower:
        return "punctuation/format", ""
    if any(ch in MATH for ch in lower):
        return "math/LaTeX", ""
    if any(ch.isdigit() for ch in lower):
        return "number", ""
    core = EDGE.sub("", lower)
    if not ALPHA.match(core):
        return ("function word", core) if core in ENGLISH_STOP_WORDS else ("punctuation/format", "")
    if core in ENGLISH_STOP_WORDS:
        return "function word", core
    return "content", core


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--min-spec", type=float, default=3.0)
    parser.add_argument("--min-cat-df", type=int, default=5)
    parser.add_argument("--min-count", type=int, default=5, help="occurrences needed to list a word")
    args = parser.parse_args()

    loss_dir = WORK_DIR / "token_losses" / args.split
    seeds = sorted(int(p.stem.split("seed")[-1]) for p in loss_dir.glob("custom__random__seed*.npy")
                   if (loss_dir / p.name.replace("__random__", "__tail_aware__")).exists())
    if not seeds:
        raise SystemExit("Need custom__random__seed*.npy and custom__tail_aware__seed*.npy from eval_losses.py")

    tok, eot, _ = load_tokenizer("custom")
    data = np.fromfile(split_bin("custom", args.split), dtype=np.uint16).astype(np.int64)
    docs = split_docs("custom", args.split)
    pieces = np.array([(tok.id_to_token(i) or "") for i in range(tok.get_vocab_size())], dtype=object)
    starts_space = np.array([p.startswith(("Ġ", "Ċ")) for p in pieces])
    ends_newline = np.array([p.endswith("Ċ") for p in pieces])
    is_eot = data == eot
    new_word = starts_space[data] | is_eot
    new_word[1:] |= is_eot[:-1] | ends_newline[data[:-1]]
    new_word[0] = True
    word_id = np.cumsum(new_word) - 1
    n_words = int(word_id[-1]) + 1

    clean = np.array([p.replace("Ġ", " ").replace("Ċ", "\n") for p in pieces], dtype=object)
    text = pd.Series(clean[data]).groupby(word_id).agg("".join).to_numpy()
    first_pos = np.flatnonzero(new_word)
    doc_index = np.minimum(np.searchsorted(docs["end"].to_numpy(), first_pos, side="right"), len(docs) - 1)
    category = docs["primary_category"].to_numpy()[doc_index]
    group = docs["group"].to_numpy()[doc_index]

    unique, inverse = np.unique(text, return_inverse=True)
    classes = [base_class(t) for t in unique]
    word_class = np.array([c for c, _ in classes], dtype=object)[inverse]
    core = np.array([k for _, k in classes], dtype=object)[inverse]
    word_class[is_eot[first_pos]] = "end-of-text"

    stats = VocabStats()
    vocab_idx = np.array([stats.word_index.get(k, -1) if k else -1 for k in core])
    domain = np.zeros(n_words, dtype=bool)
    for cat in np.unique(category):
        mask_cat = (category == cat) & (word_class == "content") & (vocab_idx >= 0)
        dm = stats.domain_mask(cat, args.min_spec, args.min_cat_df)
        if dm is not None and mask_cat.any():
            domain[mask_cat] = dm[vocab_idx[mask_cat]]
    word_class[(word_class == "content") & domain] = "domain term"
    word_class[word_class == "content"] = "other content word"

    def word_losses(path):
        token = np.load(path).astype(np.float64)
        bad = np.bincount(word_id, weights=np.isnan(token), minlength=n_words) > 0
        total = np.bincount(word_id, weights=np.nan_to_num(token), minlength=n_words)
        total[bad] = np.nan
        return total

    per_seed, deltas = [], []
    for seed in seeds:
        r = word_losses(loss_dir / f"custom__random__seed{seed}.npy")
        t = word_losses(loss_dir / f"custom__tail_aware__seed{seed}.npy")
        d = t - r
        deltas.append(d)
        frame = pd.DataFrame({"class": word_class, "group": group, "r": r, "t": t, "d": d}).dropna()
        agg = frame.groupby(["group", "class"]).agg(words=("d", "size"), random=("r", "mean"),
                                                     tail_aware=("t", "mean"), delta=("d", "mean"), delta_sum=("d", "sum"))
        agg["share_of_group_change"] = agg["delta_sum"] / agg.groupby(level="group")["delta_sum"].transform("sum")
        per_seed.append(agg.assign(seed=seed))
    allseeds = pd.concat(per_seed).reset_index()
    out = allseeds.groupby(["group", "class"]).agg(
        words=("words", "first"), random=("random", "mean"), tail_aware=("tail_aware", "mean"),
        delta=("delta", "mean"), delta_sd=("delta", "std"), seeds_negative=("delta", lambda v: int((v < 0).sum())),
        share_of_group_change=("share_of_group_change", "mean")).reset_index()
    out["n_seeds"] = len(seeds)
    out.to_csv(REPORT_DIR / f"word_class_{args.split}.csv", index=False)

    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)       # words never scored are all-NaN
        mean_delta = np.nanmean(np.vstack(deltas), axis=0)
    words_frame = pd.DataFrame({"category": category, "group": group, "class": word_class, "word": core,
                                "delta": mean_delta}).dropna()
    words_frame = words_frame[words_frame["class"] == "domain term"]
    top = words_frame.groupby(["group", "category", "word"])["delta"].agg(["mean", "size"]).reset_index()
    top = top[top["size"] >= args.min_count]
    best = top.sort_values("mean").groupby("category").head(5)
    worst = top.sort_values("mean", ascending=False).groupby("category").head(5)
    pd.concat([best.assign(direction="improved"), worst.assign(direction="worsened")]).to_csv(
        REPORT_DIR / f"domain_words_{args.split}.csv", index=False)

    lines = [f"# Word-class breakdown, {args.split} split ({len(seeds)} seed pairs)", "",
             "delta = tail_aware - random mean loss per word (nats; negative = tail-aware better).", ""]
    for g in GROUPS:
        part = out[out["group"] == g].sort_values("share_of_group_change", ascending=False)
        lines += [f"## {g}", "", markdown_table(part[["class", "words", "random", "tail_aware", "delta",
                                                       "seeds_negative", "share_of_group_change"]]), ""]
    (REPORT_DIR / f"word_class_{args.split}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
