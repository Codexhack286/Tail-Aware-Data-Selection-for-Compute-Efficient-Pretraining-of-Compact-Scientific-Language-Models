"""Shared paths and helpers for the Part 4 evaluation scripts.

Everything here is read-only with respect to training artifacts: checkpoints,
token files and manifests are loaded, never written.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import config  # noqa: E402

REPORT_DIR = config.REPORTS_DIR / "part4"      # small outputs: send these back
WORK_DIR = ROOT / "data" / "part4"             # large intermediates (git-ignored)
SUBSETS = config.SUBSETS_DIR                   # data/subsets
SMOL_SUBSETS = ROOT / "data" / "subsets_smollm2"
SMOL_BASE = ROOT / "runs" / "smollm2_base"

STRATEGIES = ("random", "quality", "diversity", "tail_aware", "tail_only")
SEEDS = (42, 43, 44, 45, 46)
GROUPS = ("head", "mid", "tail")

# Lower-case alphabetic words (hyphens allowed inside). Used for vocabulary
# statistics, word-level loss and cloze targets, so all three agree.
WORD_PATTERN = r"[a-z][a-z\-]*[a-z]"
WORD_RE = re.compile(WORD_PATTERN)


def words(text: str) -> list[str]:
    return WORD_RE.findall(text.lower())


def ensure_dirs() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    WORK_DIR.mkdir(parents=True, exist_ok=True)


def discover_runs(families=("custom", "smollm2"), strategies=STRATEGIES, seeds=SEEDS) -> list[dict]:
    """Return every finished checkpoint that exists locally.

    custom  : runs/<strategy>/seed<seed>/model_last.pt   (17.1M, own tokenizer)
    smollm2 : runs/smollm2/<strategy>/seed42/model_last.pt plus the untrained base
    """
    runs = []
    if "custom" in families:
        for strategy in strategies:
            for seed in seeds:
                path = ROOT / "runs" / strategy / f"seed{seed}" / "model_last.pt"
                if path.exists():
                    runs.append({"family": "custom", "strategy": strategy, "seed": seed, "path": path})
    if "smollm2" in families and (SMOL_BASE / "model.safetensors").exists():
        runs.append({"family": "smollm2", "strategy": "base", "seed": 0, "path": None})
        for strategy in ("random", "tail_aware"):
            if strategy not in strategies:
                continue
            for seed in seeds:
                path = ROOT / "runs" / "smollm2" / strategy / f"seed{seed}" / "model_last.pt"
                if path.exists():
                    runs.append({"family": "smollm2", "strategy": strategy, "seed": seed, "path": path})
    for run in runs:
        run["name"] = f"{run['family']}__{run['strategy']}__seed{run['seed']}"
    return runs


def load_model(run: dict, device):
    """Load a checkpoint for inference. Returns (model, block_size)."""
    import torch

    if run["family"] == "custom":
        from model import GPT

        model, _ = GPT.from_checkpoint(run["path"], map_location="cpu")
        block = model.config.block_size
    else:
        from smollm2 import CausalLM

        model = CausalLM(SMOL_BASE)
        block = 512
        if run["path"] is not None:
            checkpoint = torch.load(run["path"], map_location="cpu", weights_only=False)
            model.load_state_dict(checkpoint["model"])
            block = int(checkpoint["config"].get("block_size", 512))
    return model.to(device).eval(), block


def load_tokenizer(family: str):
    """Return (tokenizer, eot_id, encode_fn) for a model family."""
    from tokenizers import Tokenizer

    if family == "custom":
        tok = Tokenizer.from_file(str(config.TOKENIZER_DIR / "tokenizer.json"))
        eot = tok.token_to_id(config.EOT_TOKEN)
        return tok, eot, lambda text: tok.encode(text).ids
    tok = Tokenizer.from_file(str(SMOL_BASE / "tokenizer.json"))
    eot = json.loads((SMOL_BASE / "config.json").read_text(encoding="utf-8"))["eos_token_id"]
    return tok, eot, lambda text: tok.encode(text, add_special_tokens=False).ids


def pick_device(name: str = "auto"):
    import torch

    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(name)


def autocast(device):
    """bf16 autocast where supported, fp16 never (no grad scaler needed at eval,
    but fp16 logits can overflow), plain fp32 otherwise."""
    import contextlib

    import torch

    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def split_docs(family: str, split: str) -> pd.DataFrame:
    """Document offsets for a split, with primary_category and group attached."""
    base = SUBSETS if family == "custom" else SMOL_SUBSETS
    docs = pd.read_parquet(base / f"{split}_docs.parquet")
    if "primary_category" not in docs.columns:
        labels = pd.read_parquet(SUBSETS / f"{split}_docs.parquet", columns=["id", "primary_category"])
        docs = docs.merge(labels, on="id", how="left", validate="one_to_one")
    return docs.sort_values("start").reset_index(drop=True)


def split_bin(family: str, split: str) -> Path:
    return (SUBSETS if family == "custom" else SMOL_SUBSETS) / f"{split}.bin"


class VocabStats:
    """Per-category word document frequencies from build_vocab_stats.py (train only)."""

    def __init__(self, path: Path | None = None):
        z = np.load(path or WORK_DIR / "vocab_stats.npz")
        self.vocab = z["vocab"]
        self.word_index = {word: i for i, word in enumerate(self.vocab.tolist())}
        self.categories = z["categories"].tolist()
        self.cat_index = {cat: i for i, cat in enumerate(self.categories)}
        self.group = dict(zip(self.categories, z["groups"].tolist()))
        self.cat_df = z["cat_df"]
        self.cat_tf = z["cat_tf"]
        self.cat_docs = z["cat_docs"]
        self.total_df = self.cat_df.sum(axis=0)
        self.n_docs = int(self.cat_docs.sum())
        self._spec = {}

    def specificity(self, category: str) -> np.ndarray | None:
        """P(word in doc | category) / P(word in doc | other categories), smoothed.

        Values well above 1 mark words typical of the category. None if the
        category never occurs in train.
        """
        if category not in self.cat_index:
            return None
        if category not in self._spec:
            i = self.cat_index[category]
            df_c = self.cat_df[i].astype(np.float64)
            df_rest = self.total_df - df_c
            n_c = float(self.cat_docs[i])
            n_rest = float(self.n_docs - n_c)
            self._spec[category] = ((df_c + 0.5) / (n_c + 1.0)) / ((df_rest + 0.5) / (n_rest + 1.0))
        return self._spec[category]

    def domain_mask(self, category: str, min_spec: float, min_cat_df: int) -> np.ndarray | None:
        spec = self.specificity(category)
        if spec is None:
            return None
        return (spec >= min_spec) & (self.cat_df[self.cat_index[category]] >= min_cat_df)


def parse_run_name(name: str) -> dict:
    family, strategy, seed = name.split("__")
    return {"family": family, "strategy": strategy, "seed": int(seed.removeprefix("seed"))}


def seed_interval(diffs) -> dict:
    """Mean of per-seed paired differences with a t-based 95% interval over seeds."""
    from scipy import stats

    diffs = np.asarray(diffs, dtype=np.float64)
    n = len(diffs)
    mean = float(diffs.mean()) if n else float("nan")
    if n < 2:
        return {"mean": mean, "sd": float("nan"), "t_lo": float("nan"), "t_hi": float("nan"),
                "n_seeds": n, "n_negative": int((diffs < 0).sum())}
    sd = float(diffs.std(ddof=1))
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n))
    return {"mean": mean, "sd": sd, "t_lo": mean - half, "t_hi": mean + half,
            "n_seeds": n, "n_negative": int((diffs < 0).sum())}


def markdown_table(frame: pd.DataFrame, digits: int = 4) -> str:
    cols = list(frame.columns)
    fmt = lambda v: f"{v:.{digits}f}" if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in frame.itertuples(index=False)]
    return "\n".join(lines)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=_json_default), encoding="utf-8")


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, Path):
        return str(value)
    raise TypeError(type(value))
