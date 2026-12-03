"""Step 5a (CPU): held-out loss metrics and paired strategy comparisons.

Reads reports/part4/doc_losses/<split>/*.parquet from eval_losses.py.

Metrics per checkpoint (all in nats; lower is better):
  overall          loss per token over all documents (the Part 3 primary metric)
  head/mid/tail    loss per token within each topic group
  macro_category   mean of per-category losses: every arXiv category counts once,
                   however many papers it has (the standard long-tail metric)
  macro_tail       the same, over tail categories only
  worst_group      the highest of head/mid/tail loss
  *_per_word       nats per whitespace word, the same quantities divided by words
                   instead of tokens. Needed to compare the custom tokenizer with
                   SmolLM2's, and groups whose words split into more tokens.

Comparisons: each strategy minus random, paired by training seed. Two
uncertainty intervals: across seeds (t interval, training randomness) and
across documents (bootstrap, evaluation-set sampling).
"""
import argparse

import numpy as np
import pandas as pd
import scipy.sparse as sp

from common import (GROUPS, REPORT_DIR, config, markdown_table, parse_run_name, seed_interval)

PRIMARY = ["overall", "head", "mid", "tail", "macro_category", "macro_tail", "worst_group",
           "overall_per_word", "tail_per_word"]


def load(split: str):
    paths = sorted((REPORT_DIR / "doc_losses" / split).glob("*.parquet"))
    if not paths:
        raise SystemExit("No doc_losses found. Run eval_losses.py first.")
    tables = {p.stem: pd.read_parquet(p) for p in paths}
    first = next(iter(tables.values()))
    docs = first[["id", "group", "primary_category"]].sort_values("id").reset_index(drop=True)
    text = pd.read_parquet(config.PROCESSED_DIR / f"{split}.parquet", columns=["id", "text"])
    text["words"] = text["text"].str.split().str.len()
    docs = docs.merge(text[["id", "words"]], on="id", how="left", validate="one_to_one")
    names = list(tables)
    nats = np.column_stack([tables[n].set_index("id").loc[docs["id"], "nats"].to_numpy() for n in names])
    tokens = np.column_stack([tables[n].set_index("id").loc[docs["id"], "tokens"].to_numpy() for n in names])
    return docs, names, nats, tokens


class Metrics:
    def __init__(self, docs: pd.DataFrame, min_docs: int):
        n = len(docs)
        self.groups = [g for g in GROUPS if (docs["group"] == g).any()]
        g_idx = docs["group"].map({g: i for i, g in enumerate(self.groups)}).to_numpy()
        self.G = sp.csr_matrix((np.ones(n), (g_idx, np.arange(n))), shape=(len(self.groups), n))
        counts = docs["primary_category"].value_counts()
        self.categories = sorted(counts[counts >= min_docs].index)
        keep = docs["primary_category"].isin(self.categories).to_numpy()
        c_idx = docs.loc[keep, "primary_category"].map({c: i for i, c in enumerate(self.categories)}).to_numpy()
        self.C = sp.csr_matrix((np.ones(keep.sum()), (c_idx, np.flatnonzero(keep))), shape=(len(self.categories), n))
        cat_group = docs.groupby("primary_category")["group"].first()
        self.tail_cats = np.array([cat_group[c] == "tail" for c in self.categories])
        self.words = docs["words"].to_numpy(dtype=np.float64)

    def __call__(self, nats, tokens, weight=None) -> dict[str, np.ndarray]:
        w = np.ones(len(nats)) if weight is None else weight
        wn, wt, ww = nats * w[:, None], tokens * w[:, None], (self.words * w)[:, None]
        out = {"overall": wn.sum(0) / wt.sum(0), "overall_per_word": wn.sum(0) / ww.sum()}
        g_n, g_t, g_w = self.G @ wn, self.G @ wt, self.G @ ww
        for i, g in enumerate(self.groups):
            out[g] = g_n[i] / g_t[i]
            out[f"{g}_per_word"] = g_n[i] / g_w[i, 0]
        out["worst_group"] = np.max(np.vstack([out[g] for g in self.groups]), axis=0)
        c_n, c_t = self.C @ wn, self.C @ wt
        with np.errstate(invalid="ignore", divide="ignore"):
            cat = np.where(c_t > 0, c_n / c_t, np.nan)   # a category can vanish from a bootstrap sample
        out["macro_category"] = np.nanmean(cat, axis=0)
        out["macro_tail"] = np.nanmean(cat[self.tail_cats], axis=0)
        out["_category"] = cat
        return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--min-docs", type=int, default=10, help="categories with fewer split docs are left out of macro metrics")
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    docs, names, nats, tokens = load(args.split)
    runs = pd.DataFrame([parse_run_name(n) for n in names])
    metrics = Metrics(docs, args.min_docs)
    point = metrics(nats, tokens)

    per_run = runs.assign(**{m: point[m] for m in point if not m.startswith("_")})
    per_run.to_csv(REPORT_DIR / f"loss_metrics_{args.split}_runs.csv", index=False)
    summary = per_run.groupby(["family", "strategy"])[PRIMARY].agg(["mean", "std"])
    summary.columns = [f"{m}_{s}" for m, s in summary.columns]
    summary.reset_index().to_csv(REPORT_DIR / f"loss_metrics_{args.split}_summary.csv", index=False)

    # Document bootstrap: the same resampled documents for every checkpoint.
    rng = np.random.default_rng(args.seed)
    boot = {m: [] for m in PRIMARY}
    for _ in range(args.bootstrap):
        weight = np.bincount(rng.integers(0, len(docs), len(docs)), minlength=len(docs)).astype(np.float64)
        sample = metrics(nats, tokens, weight)
        for m in PRIMARY:
            boot[m].append(sample[m])
    boot = {m: np.vstack(v) for m, v in boot.items()}   # (B, runs)

    rows = []
    for family, fam_runs in runs.groupby("family"):
        for strategy in sorted(set(fam_runs["strategy"]) - {"random"}):
            a = fam_runs[fam_runs["strategy"] == strategy].set_index("seed")
            b = fam_runs[fam_runs["strategy"] == "random"].set_index("seed")
            if strategy == "base":
                continue
            seeds = sorted(set(a.index) & set(b.index))
            if not seeds:
                continue
            idx_a = [names.index(f"{family}__{strategy}__seed{s}") for s in seeds]
            idx_b = [names.index(f"{family}__random__seed{s}") for s in seeds]
            for m in PRIMARY:
                diffs = point[m][idx_a] - point[m][idx_b]
                bdiff = (boot[m][:, idx_a] - boot[m][:, idx_b]).mean(axis=1)
                rows.append({"family": family, "comparison": f"{strategy} - random", "metric": m,
                             **seed_interval(diffs),
                             "boot_lo": float(np.percentile(bdiff, 2.5)), "boot_hi": float(np.percentile(bdiff, 97.5)),
                             "per_seed": " ".join(f"{d:+.4f}" for d in diffs)})
    paired = pd.DataFrame(rows)
    paired.to_csv(REPORT_DIR / f"loss_paired_{args.split}.csv", index=False)

    # Per-category deltas, tail_aware - random, mean over seeds (input to category_gains.py).
    custom = runs[runs["family"] == "custom"]
    cat = point["_category"]
    frame = pd.DataFrame({"primary_category": metrics.categories})
    frame["group"] = frame["primary_category"].map(docs.groupby("primary_category")["group"].first())
    frame["docs"] = frame["primary_category"].map(docs["primary_category"].value_counts())
    for strategy in sorted(custom["strategy"].unique()):
        cols = [names.index(n) for n in names if n.startswith(f"custom__{strategy}__")]
        frame[strategy] = cat[:, cols].mean(axis=1)
    if {"random", "tail_aware"} <= set(custom["strategy"]):
        seeds = sorted(set(custom[custom.strategy == "random"].seed) & set(custom[custom.strategy == "tail_aware"].seed))
        d = np.column_stack([cat[:, names.index(f"custom__tail_aware__seed{s}")] -
                             cat[:, names.index(f"custom__random__seed{s}")] for s in seeds])
        frame["tail_aware_minus_random"] = d.mean(axis=1)
        frame["tail_aware_minus_random_sd"] = d.std(axis=1, ddof=1) if len(seeds) > 1 else np.nan
    frame.to_csv(REPORT_DIR / f"category_deltas_{args.split}.csv", index=False)

    show = paired[paired["metric"].isin(["overall", "head", "mid", "tail", "macro_category", "macro_tail",
                                         "worst_group", "tail_per_word"])]
    show = show[["family", "comparison", "metric", "mean", "t_lo", "t_hi", "boot_lo", "boot_hi", "n_negative", "n_seeds"]]
    means = per_run.groupby(["family", "strategy"])[["overall", "head", "mid", "tail", "macro_category", "worst_group"]].mean().reset_index()
    text = [f"# Held-out loss, {args.split} split", "",
            "Mean over seeds (nats, lower is better).", "", markdown_table(means), "",
            "Paired differences against random (negative = strategy better). t interval is over seeds; "
            "boot interval is over documents.", "", markdown_table(show), ""]
    (REPORT_DIR / f"loss_summary_{args.split}.md").write_text("\n".join(text), encoding="utf-8")
    print("\n".join(text))


if __name__ == "__main__":
    main()
