"""Step 4 (GPU): score every cloze item with every checkpoint, in three conditions.

  closed   <eot> + text before the blank
  rag      retrieved abstract 1 <eot> retrieved abstract 2 <eot> + text before the blank
  control  same layout, but with another item's (irrelevant) retrieved abstracts

This is the layout the models saw in training: documents separated by one
end-of-text token. For each of the four candidate words we sum the model's
log-probability of its tokens. Everything is fitted into the 512-token window:
retrieved abstracts are cut from the end first, then the start of the prefix.

Output (resumable): reports/part4/cloze_scores/<split>/<run>.parquet
"""
import argparse
import json
import time

import numpy as np
import pandas as pd
import torch

from common import (REPORT_DIR, SEEDS, STRATEGIES, WORK_DIR, autocast, discover_runs, ensure_dirs,
                    load_model, load_tokenizer, pick_device, words)

CONDITIONS = ("closed", "rag", "control")
MIN_DOC_TOKENS = 24


def build_context(docs_ids: list[list[int]], prefix: list[int], eot: int, block: int, max_cand: int):
    """Return (context ids ending with the prefix, number of retrieved tokens kept)."""
    room = block - max_cand
    if len(prefix) + 1 > room:
        return prefix[-room:], 0
    avail = room - len(prefix) - 1        # 1 for the <eot> that opens the prefix document
    kept_docs = []
    remaining = [d for d in docs_ids if d]
    while remaining:
        share = avail // len(remaining)
        if share >= MIN_DOC_TOKENS:
            break
        remaining = remaining[:-1]        # too little room: drop the lowest-ranked document
    for doc in remaining:
        share = avail // len(remaining)
        kept_docs.extend(doc[: share - 1] + [eot])
    return kept_docs + [eot] + prefix, len(kept_docs)


@torch.inference_mode()
def score_batch(model, sequences, spans, device, pad):
    """Sum of log-probs of the candidate span [a, b) of each sequence."""
    width = max(len(s) for s in sequences)
    x = torch.full((len(sequences), width), pad, dtype=torch.long)
    for i, seq in enumerate(sequences):
        x[i, : len(seq)] = torch.tensor(seq)
    with autocast(device):
        logits, _ = model(x.to(device))
    out = []
    for i, (a, b) in enumerate(spans):
        logp = torch.log_softmax(logits[i, a - 1 : b - 1].float(), dim=-1)
        target = x[i, a:b].to(device)
        out.append(float(logp.gather(1, target[:, None]).sum()))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("val", "test"), required=True)
    parser.add_argument("--families", nargs="+", default=["custom", "smollm2"], choices=["custom", "smollm2"])
    parser.add_argument("--strategies", nargs="+", default=["random", "tail_aware"],
                        help=f"default: the two strategies compared; any of {STRATEGIES}")
    parser.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    parser.add_argument("--batch-custom", type=int, default=64, help="sequences per forward pass")
    parser.add_argument("--batch-smollm2", type=int, default=16)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    ensure_dirs()
    device = pick_device(args.device)
    items = [json.loads(line) for line in (WORK_DIR / f"cloze_{args.split}.jsonl").open(encoding="utf-8")]
    runs = discover_runs(args.families, args.strategies, args.seeds)
    out_dir = REPORT_DIR / "cloze_scores" / args.split
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device} items={len(items)} checkpoints={len(runs)}")

    encoded = {}
    for run in runs:
        out_path = out_dir / f"{run['name']}.parquet"
        if out_path.exists():
            print(f"skip {run['name']} (done)")
            continue
        t0 = time.time()
        family = run["family"]
        tok, eot, encode = load_tokenizer(family)
        if family not in encoded:     # tokenization is shared by all checkpoints of a family
            rows = []
            for item in items:
                cands = [encode(c) for c in item["candidates"]]
                rows.append({"prefix": encode(item["prefix"]), "cands": cands,
                             "rag": [encode(t) for t in item["rag"]],
                             "control": [encode(t) for t in item["control"]]})
            encoded[family] = rows
        model, block = load_model(run, device)
        batch = args.batch_custom if family == "custom" else args.batch_smollm2

        jobs, records = [], []
        for item, enc in zip(items, encoded[family]):
            max_cand = max(len(c) for c in enc["cands"])
            for condition in CONDITIONS:
                docs = [] if condition == "closed" else enc[condition]
                context, ctx_tokens = build_context(docs, enc["prefix"], eot, block, max_cand)
                visible = tok.decode(context[:ctx_tokens]) if ctx_tokens else ""
                record = {"item_id": item["item_id"], "condition": condition, "context_tokens": ctx_tokens,
                          "gold_visible": item["gold_word"] in set(words(visible)), "scores": [None] * 4,
                          "cand_tokens": [len(c) for c in enc["cands"]]}
                records.append(record)
                for j, cand in enumerate(enc["cands"]):
                    jobs.append((record, j, context + cand, (len(context), len(context) + len(cand))))

        jobs.sort(key=lambda job: len(job[2]))   # similar lengths per batch, less padding
        for first in range(0, len(jobs), batch):
            chunk = jobs[first : first + batch]
            scores = score_batch(model, [j[2] for j in chunk], [j[3] for j in chunk], device, eot)
            for (record, j, _, _), value in zip(chunk, scores):
                record["scores"][j] = value
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        frame = pd.DataFrame(records)
        meta = pd.DataFrame(items)[["item_id", "group", "category", "gold_word", "candidates"]]
        frame = frame.merge(meta, on="item_id", how="left")
        frame["cand_chars"] = frame["candidates"].map(lambda cs: [len(c.encode("utf-8")) for c in cs])
        frame = frame.drop(columns="candidates")
        frame.to_parquet(out_path, index=False)
        acc = frame.assign(ok=frame["scores"].map(lambda s: int(np.argmax(s) == 0)))
        summary = acc.groupby(["condition", "group"])["ok"].mean().unstack().round(3)
        print(f"{run['name']} ({time.time() - t0:.0f}s) raw accuracy:\n{summary.to_string()}\n", flush=True)


if __name__ == "__main__":
    main()
