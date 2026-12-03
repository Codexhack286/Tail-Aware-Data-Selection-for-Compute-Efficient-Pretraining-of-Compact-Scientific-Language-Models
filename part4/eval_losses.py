"""Step 2 (GPU): per-token and per-document loss of every checkpoint on a split.

Uses exactly the evaluation of Part 3 (non-overlapping 512-token windows over
the split's token file, bf16 autocast), so on --split val the overall loss
must reproduce each run's committed final validation loss. The script checks
this automatically and stops if it does not match.

Outputs, per checkpoint (skipped if they already exist, so re-running resumes):
  reports/part4/doc_losses/<split>/<run>.parquet   id, group, primary_category, nats, tokens
  data/part4/token_losses/<split>/<run>.npy        float16 loss of the token at each position
                                                    (custom 17M family only; NaN = not scored)
"""
import argparse
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from common import (GROUPS, REPORT_DIR, SEEDS, STRATEGIES, WORK_DIR, autocast, config, discover_runs,
                    ensure_dirs, load_model, pick_device, split_bin, split_docs)

COMMITTED_VAL = config.REPORTS_DIR / "5seed_experimental_results_runs.csv"


@torch.inference_mode()
def token_losses(model, data: np.ndarray, block: int, batch_size: int, device) -> np.ndarray:
    n_windows = (len(data) - 1) // block
    losses = np.full(len(data), np.nan, dtype=np.float32)
    for first in range(0, n_windows, batch_size):
        starts = np.arange(first, min(first + batch_size, n_windows), dtype=np.int64) * block
        x = np.stack([data[s : s + block] for s in starts]).astype(np.int64)
        y = np.stack([data[s + 1 : s + 1 + block] for s in starts]).astype(np.int64)
        with autocast(device):
            logits, _ = model(torch.from_numpy(x).to(device))
        loss = F.cross_entropy(logits.flatten(0, 1).float(), torch.from_numpy(y).to(device).flatten(),
                               reduction="none")
        positions = (starts[:, None] + 1 + np.arange(block)[None, :]).ravel()
        losses[positions] = loss.cpu().numpy()
    return losses


def per_document(losses: np.ndarray, docs: pd.DataFrame) -> pd.DataFrame:
    ends = docs["end"].to_numpy(dtype=np.int64)
    positions = np.flatnonzero(~np.isnan(losses))
    doc_index = np.searchsorted(ends, positions, side="right")
    keep = doc_index < len(docs)
    positions, doc_index = positions[keep], doc_index[keep]
    nats = np.bincount(doc_index, weights=losses[positions].astype(np.float64), minlength=len(docs))
    tokens = np.bincount(doc_index, minlength=len(docs))
    return docs[["id", "group", "primary_category"]].assign(nats=nats, tokens=tokens)


def check_against_committed(run: dict, overall: float, split: str) -> str:
    if split != "val" or run["family"] != "custom" or not COMMITTED_VAL.exists():
        return ""
    committed = pd.read_csv(COMMITTED_VAL)
    row = committed[(committed["strategy"] == run["strategy"]) & (committed["seed"] == run["seed"])]
    if row.empty:
        return "  (no committed value to compare)"
    expected = float(row["overall_loss"].iloc[0])
    diff = overall - expected
    if abs(diff) > 0.01:
        raise SystemExit(
            f"MISMATCH for {run['name']}: got {overall:.4f}, committed {expected:.4f}. "
            "Wrong checkpoint or token files. Stop and report this; do not run the test split.")
    return f"  matches committed val loss {expected:.4f} (diff {diff:+.4f})"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--families", nargs="+", default=["custom", "smollm2"], choices=["custom", "smollm2"])
    parser.add_argument("--strategies", nargs="+", default=list(STRATEGIES))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--batch-custom", type=int, default=32)
    parser.add_argument("--batch-smollm2", type=int, default=4)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    ensure_dirs()
    device = pick_device(args.device)
    runs = discover_runs(args.families, args.strategies, args.seeds)
    if not runs:
        raise SystemExit("No checkpoints found under runs/. See PART4_RUNBOOK.md, section 1.")
    print(f"device={device}  split={args.split}  checkpoints={len(runs)}")

    doc_dir = REPORT_DIR / "doc_losses" / args.split
    tok_dir = WORK_DIR / "token_losses" / args.split
    doc_dir.mkdir(parents=True, exist_ok=True)
    tok_dir.mkdir(parents=True, exist_ok=True)
    for run in runs:
        doc_path = doc_dir / f"{run['name']}.parquet"
        if doc_path.exists():
            print(f"skip {run['name']} (done)")
            continue
        t0 = time.time()
        data = np.memmap(split_bin(run["family"], args.split), dtype=np.uint16, mode="r")
        docs = split_docs(run["family"], args.split)
        model, block = load_model(run, device)
        batch = args.batch_custom if run["family"] == "custom" else args.batch_smollm2
        losses = token_losses(model, data, block, batch, device)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        table = per_document(losses, docs)
        overall = table["nats"].sum() / table["tokens"].sum()
        by_group = table.groupby("group")[["nats", "tokens"]].sum()
        group_text = " ".join(f"{g}={by_group.loc[g, 'nats'] / by_group.loc[g, 'tokens']:.4f}"
                              for g in GROUPS if g in by_group.index)
        note = check_against_committed(run, overall, args.split)
        if run["family"] == "custom":
            np.save(tok_dir / f"{run['name']}.npy", losses.astype(np.float16))
        table.to_parquet(doc_path, index=False)
        print(f"{run['name']:40s} overall={overall:.4f} {group_text}  ({time.time() - t0:.0f}s){note}", flush=True)


if __name__ == "__main__":
    main()
