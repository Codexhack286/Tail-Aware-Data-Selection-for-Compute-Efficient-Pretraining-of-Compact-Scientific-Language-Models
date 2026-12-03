"""Step 0 (seconds): check that every input file the Part 4 scripts need is present.

Run this first. It changes nothing. Fix anything marked MISSING before going on.
"""
import sys

from common import ROOT, SEEDS, SMOL_BASE, SMOL_SUBSETS, STRATEGIES, SUBSETS, config

required = {
    "processed corpus": [config.PROCESSED_DIR / f"{s}.parquet" for s in ("train", "val", "test")],
    "topics and quality scores": [config.SELECTION_DIR / "topics.parquet", config.SELECTION_DIR / "quality.parquet"],
    "17M token files": [SUBSETS / f for f in ("val.bin", "test.bin", "val_docs.parquet", "test_docs.parquet")],
    "17M checkpoints (random, tail_aware)": [ROOT / "runs" / s / f"seed{d}" / "model_last.pt"
                                             for s in ("random", "tail_aware") for d in SEEDS],
}
optional = {
    "17M checkpoints (quality, diversity, tail_only)": [ROOT / "runs" / s / f"seed{d}" / "model_last.pt"
                                                        for s in STRATEGIES if s not in ("random", "tail_aware")
                                                        for d in SEEDS],
    "SmolLM2 base": [SMOL_BASE / f for f in ("config.json", "tokenizer.json", "model.safetensors")],
    "SmolLM2 checkpoints": [ROOT / "runs" / "smollm2" / s / "seed42" / "model_last.pt" for s in ("random", "tail_aware")],
    "SmolLM2 token files": [SMOL_SUBSETS / f for f in ("val.bin", "test.bin", "val_docs.parquet", "test_docs.parquet",
                                                         "meta.json")],
}

ok = True
for title, groups in (("REQUIRED", required), ("OPTIONAL (SmolLM2 rows / extra strategies are skipped if absent)", optional)):
    print(f"\n{title}")
    for name, paths in groups.items():
        missing = [p for p in paths if not p.exists()]
        status = "ok" if not missing else f"MISSING {len(missing)}/{len(paths)}"
        print(f"  [{status:>14}] {name}")
        for p in missing[:6]:
            print(f"                   {p.relative_to(ROOT)}")
        if missing and groups is required:
            ok = False

try:
    import torch

    cuda = torch.cuda.is_available()
    print(f"\ntorch {torch.__version__}, CUDA available: {cuda}"
          + (f", GPU: {torch.cuda.get_device_name(0)}, bf16: {torch.cuda.is_bf16_supported()}" if cuda else ""))
    if not cuda:
        print("  WARNING: no GPU. Steps 2 and 4 would be very slow on CPU.")
except ImportError:
    print("\ntorch is not installed: run with  uv run --group train --group transfer ...")
    ok = False
try:
    import transformers  # noqa: F401
except ImportError:
    print("transformers is not installed: SmolLM2 rows need the 'transfer' group.")

print("\nREADY" if ok else "\nNOT READY: fix the REQUIRED items above.")
sys.exit(0 if ok else 1)
