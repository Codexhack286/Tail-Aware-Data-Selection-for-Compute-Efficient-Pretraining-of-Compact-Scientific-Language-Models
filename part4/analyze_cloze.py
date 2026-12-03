"""Step 5c (CPU): cloze accuracy, closed-book vs retrieval, tail-aware vs random.

Reads reports/part4/cloze_scores/<split>/*.parquet from score_cloze.py.

Per item and condition:
  acc        the true word gets the highest log-probability per byte among the
             four candidates (primary; per-byte scoring removes the advantage of
             short words, as acc_norm in lm-evaluation-harness)
  acc_raw    the same with summed log-probability
  gold_nll   negative log-probability of the true word per token (continuous,
             more statistical power than accuracy)

Questions answered (each per head/mid/tail group):
  1. Does tail-aware pretraining help on rare-topic terms without retrieval?   (closed)
  2. Does retrieval help, beyond simply adding text?                            (rag vs control)
  3. Does retrieval close the gap between strategies?                          (interaction:
     [tail_aware - random] with rag  minus  [tail_aware - random] closed-book)
"""
import argparse

import numpy as np
import pandas as pd

from common import GROUPS, REPORT_DIR, WORK_DIR, markdown_table, parse_run_name, seed_interval

METRICS = ("acc", "acc_raw", "gold_nll")


def load(split: str) -> pd.DataFrame:
    frames = []
    for path in sorted((REPORT_DIR / "cloze_scores" / split).glob("*.parquet")):
        frame = pd.read_parquet(path)
        scores = np.vstack(frame["scores"].to_numpy())
        chars = np.vstack(frame["cand_chars"].to_numpy())
        tokens = np.vstack(frame["cand_tokens"].to_numpy())
        frame["acc"] = (np.argmax(scores / chars, axis=1) == 0).astype(float)
        frame["acc_raw"] = (np.argmax(scores, axis=1) == 0).astype(float)
        frame["gold_nll"] = -scores[:, 0] / tokens[:, 0]
        frames.append(frame.drop(columns=["scores", "cand_chars", "cand_tokens"]).assign(**parse_run_name(path.stem)))
    if not frames:
        raise SystemExit("No cloze scores found. Run score_cloze.py first.")
    return pd.concat(frames, ignore_index=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    data = load(args.split)
    rng = np.random.default_rng(args.seed)

    cells = (data.groupby(["family", "strategy", "seed", "condition", "group"])[list(METRICS)].mean().reset_index())
    cells.to_csv(REPORT_DIR / f"cloze_{args.split}_cells.csv", index=False)
    table = cells.groupby(["family", "strategy", "condition", "group"])[list(METRICS)].agg(["mean", "std"])
    table.columns = [f"{m}_{s}" for m, s in table.columns]
    table = table.reset_index()
    table.to_csv(REPORT_DIR / f"cloze_{args.split}_summary.csv", index=False)

    # Paired comparisons. Items are shared by all checkpoints, so differences are
    # paired by item (bootstrap) and by seed (t interval).
    rows = []
    for family, fam in data.groupby("family"):
        strategies = sorted(set(fam["strategy"]) - {"random", "base"})
        for strategy in strategies:
            seeds = sorted(set(fam.loc[fam.strategy == strategy, "seed"]) & set(fam.loc[fam.strategy == "random", "seed"]))
            if not seeds:
                continue
            for group in GROUPS + ("all",):
                sub = fam if group == "all" else fam[fam["group"] == group]
                for metric in METRICS:
                    wide = sub[sub.strategy.isin([strategy, "random"]) & sub.seed.isin(seeds)].pivot_table(
                        index="item_id", columns=["condition", "strategy", "seed"], values=metric)
                    def diff(cond, frame=wide):
                        return np.column_stack([frame[(cond, strategy, s)] - frame[(cond, "random", s)] for s in seeds])
                    effects = {c: diff(c) for c in ("closed", "rag", "control")}
                    effects["rag - closed (interaction)"] = effects["rag"] - effects["closed"]
                    effects["rag - control (interaction)"] = effects["rag"] - effects["control"]
                    n_items = len(wide)
                    for name, d in effects.items():
                        boot = [d[rng.integers(0, n_items, n_items)].mean() for _ in range(args.bootstrap)]
                        rows.append({"family": family, "comparison": f"{strategy} - random", "group": group,
                                     "metric": metric, "effect": name, "items": n_items,
                                     **seed_interval(d.mean(axis=0)),
                                     "boot_lo": float(np.percentile(boot, 2.5)),
                                     "boot_hi": float(np.percentile(boot, 97.5))})
    paired = pd.DataFrame(rows)
    paired.to_csv(REPORT_DIR / f"cloze_{args.split}_paired.csv", index=False)

    # Retrieval effect within each model (rag - closed and rag - control), averaged over seeds.
    ret = []
    for (family, strategy, group), sub in data.groupby(["family", "strategy", "group"]):
        wide = sub.pivot_table(index=["item_id", "seed"], columns="condition", values="acc")
        ret.append({"family": family, "strategy": strategy, "group": group,
                    "closed": wide["closed"].mean(), "control": wide["control"].mean(), "rag": wide["rag"].mean(),
                    "rag_minus_closed": (wide["rag"] - wide["closed"]).mean(),
                    "rag_minus_control": (wide["rag"] - wide["control"]).mean()})
    retrieval = pd.DataFrame(ret)
    retrieval.to_csv(REPORT_DIR / f"cloze_{args.split}_retrieval_effect.csv", index=False)

    visible = (data[data.condition == "rag"].groupby(["family", "group"])["gold_visible"].mean().reset_index())
    chance = 0.25
    primary = paired[(paired.metric == "acc") & (paired.comparison == "tail_aware - random")]
    lines = [f"# Domain-term cloze, {args.split} split", "",
             f"Four-way choice, chance = {chance:.2f}. acc = per-byte log-probability choice.", "",
             "## Accuracy by model and condition (mean over seeds)", "",
             markdown_table(table.pivot_table(index=["family", "strategy", "group"], columns="condition",
                                              values="acc_mean").reset_index(), 3), "",
             "## Retrieval effect (accuracy points)", "", markdown_table(retrieval, 3), "",
             "## Tail-aware minus random (accuracy; positive = tail-aware better)", "",
             markdown_table(primary[["family", "group", "effect", "mean", "t_lo", "t_hi", "boot_lo", "boot_hi",
                                     "n_seeds", "items"]], 3), "",
             "## How often the answer word is in the retrieved text the model sees", "",
             markdown_table(visible, 3), ""]
    (REPORT_DIR / f"cloze_{args.split}_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
