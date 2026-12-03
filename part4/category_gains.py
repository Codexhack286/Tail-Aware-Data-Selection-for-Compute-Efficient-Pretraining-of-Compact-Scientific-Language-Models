"""Step 5d (CPU): which arXiv categories gain from tail-aware selection, and why?

For every category we take the change in loss (tail_aware - random, mean over
five seeds) and relate it to:

  log_sampling_ratio  log(token share in tail_aware / token share in random):
                      how much more often the category was seen in training
  js_from_head        Jensen-Shannon divergence (bits) between the category's word
                      distribution and that of the head categories: how
                      different its vocabulary is
  novel_word_rate     share of the category's word occurrences that are at least
                      10x more frequent in it than in the head categories
  tokens_per_word     how finely the tokenizer splits the category's text
  baseline_loss       the category's loss under random selection (room to improve)

Category size is not used as a separate predictor: with alpha = 0.5 sampling
the sampling ratio is almost a function of size, so the two are collinear.

Hypothesis (stated before the test-split run): categories gain more when they
are sampled more AND their vocabulary is further from the head; the vocabulary
effect remains after controlling for the sampling ratio and the baseline loss.

--source val   uses the committed five-seed validation results (no GPU needed)
--source test  uses reports/part4/category_deltas_test.csv from analyze_losses.py
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from common import REPORT_DIR, VocabStats, config, markdown_table, split_docs  # noqa: E402

FEATURES = ["log_sampling_ratio", "js_from_head", "novel_word_rate", "tokens_per_word", "baseline_loss"]
REGRESSORS = ["log_sampling_ratio", "js_from_head", "tokens_per_word", "baseline_loss"]
COLORS = {"head": "#4C72B0", "mid": "#DD8452", "tail": "#55A868"}


def vocabulary_features(stats: VocabStats) -> pd.DataFrame:
    tf = stats.cat_tf.astype(np.float64)
    head = np.array([stats.group[c] == "head" for c in stats.categories])
    p_head = tf[head].sum(axis=0) + 0.5
    p_head /= p_head.sum()
    rows = []
    for i, cat in enumerate(stats.categories):
        p = tf[i] + 0.5
        p /= p.sum()
        m = 0.5 * (p + p_head)
        js = 0.5 * np.sum(p * np.log2(p / m)) + 0.5 * np.sum(p_head * np.log2(p_head / m))
        novel = tf[i][(p / p_head) >= 10].sum() / max(tf[i].sum(), 1.0)
        rows.append({"primary_category": cat, "js_from_head": js, "novel_word_rate": novel})
    return pd.DataFrame(rows)


def fertility(split: str) -> pd.DataFrame:
    docs = split_docs("custom", split)
    text = pd.read_parquet(config.PROCESSED_DIR / f"{split}.parquet", columns=["id", "text"])
    docs = docs.merge(text, on="id", how="left")
    docs["tokens"] = docs["end"] - docs["start"] - 1          # minus the end-of-text token
    docs["words"] = docs["text"].str.split().str.len()
    agg = docs.groupby("primary_category")[["tokens", "words"]].sum()
    out = (agg["tokens"] / agg["words"]).rename("tokens_per_word").reset_index()
    return out.merge(docs["primary_category"].value_counts().rename("docs").reset_index(), on="primary_category")


def ols_hc3(y: np.ndarray, x: pd.DataFrame) -> pd.DataFrame:
    z = (x - x.mean()) / x.std(ddof=0)
    design = np.column_stack([np.ones(len(z)), z.to_numpy()])
    xtx_inv = np.linalg.inv(design.T @ design)
    beta = xtx_inv @ design.T @ y
    resid = y - design @ beta
    leverage = np.einsum("ij,jk,ik->i", design, xtx_inv, design)
    meat = design.T @ (design * (resid / (1 - leverage))[:, None] ** 2)
    se = np.sqrt(np.diag(xtx_inv @ meat @ xtx_inv))
    dof = len(y) - design.shape[1]
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), dof)
    r2 = 1 - resid.var() / y.var()
    return pd.DataFrame({"term": ["intercept"] + list(x.columns), "coef_per_sd": beta, "se_hc3": se,
                         "t": t, "p": p}).assign(r2=r2, n=len(y))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("val", "test"), default="val")
    parser.add_argument("--min-docs", type=int, default=20, help="categories with fewer eval docs are excluded")
    args = parser.parse_args()

    if args.source == "val":
        deltas = pd.read_csv(config.REPORTS_DIR / "5seed_experimental_results_per_category.csv")
    else:
        deltas = pd.read_csv(REPORT_DIR / "category_deltas_test.csv")
    deltas = deltas[["primary_category", "group", "random", "tail_aware", "tail_aware_minus_random"]].rename(
        columns={"random": "baseline_loss", "tail_aware_minus_random": "delta"})

    shares = pd.read_csv(config.REPORTS_DIR / "selection_audit_categories.csv").pivot_table(
        index="primary_category", columns="strategy", values="token_share")
    sampling = np.log(shares["tail_aware"] / shares["random"]).rename("log_sampling_ratio").reset_index()

    frame = (deltas.merge(sampling, on="primary_category", how="left")
             .merge(vocabulary_features(VocabStats()), on="primary_category", how="left")
             .merge(fertility(args.source), on="primary_category", how="left"))
    frame = frame[frame["docs"] >= args.min_docs].dropna(subset=FEATURES + ["delta"]).reset_index(drop=True)
    frame.to_csv(REPORT_DIR / f"category_gains_{args.source}_data.csv", index=False)

    corr = []
    for f in FEATURES:
        rho, p = stats.spearmanr(frame[f], frame["delta"])
        corr.append({"feature": f, "spearman_rho": rho, "p": p})
    corr = pd.DataFrame(corr)
    # Partial rank correlation of vocabulary distance with the gain, controlling
    # for sampling ratio and baseline loss.
    ranks = frame[FEATURES + ["delta"]].rank()
    controls = np.column_stack([np.ones(len(ranks)), ranks[["log_sampling_ratio", "baseline_loss"]]])
    resid = lambda v: v - controls @ np.linalg.lstsq(controls, v, rcond=None)[0]
    partial, partial_p = stats.pearsonr(resid(ranks["js_from_head"].to_numpy()), resid(ranks["delta"].to_numpy()))
    model = ols_hc3(frame["delta"].to_numpy(), frame[REGRESSORS])
    collinearity = frame[REGRESSORS].corr(method="spearman").round(2)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, feature, label in ((axes[0], "js_from_head", "Vocabulary distance from head categories (JS, bits)"),
                               (axes[1], "log_sampling_ratio", "log(tail-aware share / random share)")):
        for group, sub in frame.groupby("group"):
            ax.scatter(sub[feature], sub["delta"], s=12 + 2 * np.sqrt(sub["docs"]), alpha=0.75,
                       color=COLORS.get(group, "gray"), label=group)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xlabel(label)
        ax.set_ylabel("Loss change, tail-aware - random (nats)")
    axes[0].legend(title="group")
    fig.suptitle(f"Per-category effect of tail-aware selection ({args.source} split, {len(frame)} categories)")
    fig.tight_layout()
    fig_path = REPORT_DIR / "figures" / f"category_gains_{args.source}.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(fig_path, dpi=150)

    top = frame.sort_values("delta")[["primary_category", "group", "delta", "log_sampling_ratio",
                                      "js_from_head", "baseline_loss", "docs"]]
    lines = [f"# Why categories gain from tail-aware selection ({args.source} split)", "",
             f"{len(frame)} categories with at least {args.min_docs} evaluation documents. "
             "delta < 0 means tail-aware lowered the category's loss.", "",
             "## Rank correlation with delta (negative rho = more of the feature, more gain)", "",
             markdown_table(corr, 3), "",
             f"Partial rank correlation of vocabulary distance with delta, controlling for sampling ratio and "
             f"baseline loss: r = {partial:.3f} (p = {partial_p:.3g}).", "",
             "## Linear model, standardized predictors, HC3 robust standard errors", "",
             markdown_table(model, 4), "",
             "## Predictor correlations (Spearman)", "", markdown_table(collinearity.reset_index(), 2), "",
             "## Largest gains and losses", "", markdown_table(pd.concat([top.head(8), top.tail(8)]), 3), "",
             f"Figure: {fig_path.relative_to(REPORT_DIR)}", ""]
    (REPORT_DIR / f"category_gains_{args.source}.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
