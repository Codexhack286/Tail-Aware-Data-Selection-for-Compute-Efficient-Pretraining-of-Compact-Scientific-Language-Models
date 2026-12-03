# PART4_RUNBOOK.md: final evaluation (for the person running it)

**Who this is for:** whoever has the trained checkpoints and the GPU (the RTX 5050 machine).
**What it does:** evaluates the existing models. **Nothing is trained, and no existing file is changed.**
**Time:** about 3 hours of mostly unattended running (estimates; the 17M part is minutes).
**Rule:** do the smoke run on the **val** split first. Run the **test** split only after every smoke check passes, and run it **once**.

Run every command from the repository root, in PowerShell or a terminal. All scripts are in `part4/`.

---

## 0. Get the code

```powershell
git pull
uv sync --group train --group transfer
```

## 1. Check the inputs (seconds)

```powershell
uv run --group train --group transfer python part4/check_setup.py
```

It must end with `READY`. It lists any missing file. The files it needs are the
ones Part 3 already produced:

| Needed | Where |
|---|---|
| Processed corpus | `data/processed/{train,val,test}.parquet` (also on Kaggle `vroomvroom2006/processedryan`) |
| Topic labels, quality flags | `data/selection/topics.parquet`, `data/selection/quality.parquet` |
| 17M token files | `data/subsets/{val,test}.bin`, `data/subsets/{val,test}_docs.parquet` |
| 17M checkpoints | `runs/<strategy>/seed42..46/model_last.pt` (random and tail_aware required, others optional) |
| SmolLM2 (optional) | `runs/smollm2_base/`, `runs/smollm2/{random,tail_aware}/seed42/model_last.pt`, `data/subsets_smollm2/` |

If `data/selection/` or `data/subsets/` is missing, rebuild it as in [PART3.md](PART3.md) section 2
(`src/build_topics.py`, `src/score_quality.py`, `src/export_tokens.py`). If the SmolLM2 files are missing,
skip them: every script then simply leaves the SmolLM2 rows out.

## 2. Word statistics (CPU, ~3 min, run once)

```powershell
uv run --group train python part4/build_vocab_stats.py
```

Expected last line: about 440,000 train docs, about 150 categories, tens of thousands of words.

---

## 3. Smoke run on the val split (~15 min). Do not skip this.

```powershell
uv run --group train --group transfer python part4/eval_losses.py --split val --strategies random tail_aware --seeds 42
uv run --group train python part4/build_cloze.py --split val --per-group 100
uv run --group train --group transfer python part4/score_cloze.py --split val --seeds 42
uv run --group train python part4/analyze_losses.py --split val --bootstrap 100
uv run --group train python part4/token_classes.py --split val
uv run --group train python part4/analyze_cloze.py --split val --bootstrap 200
uv run --group train python part4/category_gains.py --source val
```

Check each of these. If any fails, **stop and send the full error text**; do not continue to the test split.

1. `eval_losses.py` prints `matches committed val loss` for both runs. It exits with
   `MISMATCH` if the checkpoint or token files differ from the ones in the Part 3 results.
2. `build_cloze.py` selects close to 300 items (100 per group). `gold_in_retrieved_context_by_group`
   is above 0 for every group.
3. `score_cloze.py` prints accuracy tables. Values above 0.25 (chance) for `rag` are expected; `closed`
   may be near chance for the 17M model. That is a result, not a bug.
4. The four analysis scripts finish and write `.md` files to `reports/part4/`.

Then delete the smoke outputs, so they cannot mix with the real run:

```powershell
Remove-Item -Recurse reports/part4/doc_losses/val, reports/part4/cloze_scores/val, data/part4/token_losses/val
```

(On Linux or macOS: `rm -rf reports/part4/doc_losses/val reports/part4/cloze_scores/val data/part4/token_losses/val`.)

---

## 4. Full run on the test split (~3 h, unattended)

The test split has never been used by any model or decision. This is its single use.

```powershell
uv run --group train --group transfer python part4/eval_losses.py --split test
uv run --group train python part4/build_cloze.py --split test
uv run --group train --group transfer python part4/score_cloze.py --split test
```

| Step | What runs | Estimate |
|---|---|---|
| `eval_losses.py` | all 25 17M checkpoints + 3 SmolLM2 models over 6M test tokens | ~40 min |
| `build_cloze.py` | builds ~3,000 items, TF-IDF index of the train split | ~10 min, ~4 GB RAM |
| `score_cloze.py` | 10 17M checkpoints (random and tail_aware, 5 seeds) + 3 SmolLM2 models | ~1.5–2 h |

Every GPU script **resumes**: if it is interrupted, run the same command again and it skips finished
checkpoints. If the GPU runs out of memory, add `--batch-custom 16 --batch-smollm2 4` to the command.

Then the analyses (CPU, a few minutes in total):

```powershell
uv run --group train python part4/analyze_losses.py --split test
uv run --group train python part4/token_classes.py --split test
uv run --group train python part4/analyze_cloze.py --split test
uv run --group train python part4/category_gains.py --source test
uv run --group train python part4/category_gains.py --source val
```

## 5. Send the results back

```powershell
Compress-Archive -Path reports/part4 -DestinationPath part4_results.zip
```

(Linux or macOS: `zip -r part4_results.zip reports/part4`.) Send `part4_results.zip` (tens of MB). Do **not**
send `data/part4/`; it holds large intermediate files and can be deleted afterwards. Also send the terminal
output of every command, or a note that each one finished without errors.

---

## What is being tested (fixed before the test run)

These hypotheses and metrics are stated now, before anyone sees test results, so they cannot be chosen
afterwards to fit the outcome.

**A. Held-out loss** (`eval_losses.py`, `analyze_losses.py`). The Part 3 result was measured on validation
only. Here it is checked on the untouched test split, with the metrics used for long-tail evaluation:

- Primary: tail loss and head loss (tail_aware − random, paired over 5 seeds).
- Secondary: overall loss, **macro-category loss** (each arXiv category counts once), worst-group loss,
  loss per word.
- Expected: tail loss lower in 5/5 seeds, head loss higher in 5/5, macro-category loss lower.

**B. Which words change** (`token_classes.py`). Expected: most of the tail gain comes from **domain terms**;
function words barely change.

**C. Which fields gain and why** (`category_gains.py`). Expected: fields gain more when their vocabulary is
further from the head (higher JS divergence). This effect should remain after controlling for how much more
often the field was sampled, and for its starting loss.

**D. Domain-term cloze, with and without retrieval** (`build_cloze.py`, `score_cloze.py`, `analyze_cloze.py`).
The task: a held-out abstract is cut just before a field-specific term, and the model chooses that term
among four from the same field. This is a downstream test that does not use perplexity. Three conditions:
no context, two retrieved train abstracts (retrieval-augmented), and two irrelevant abstracts (control for
extra text).

- Primary: accuracy (per-byte scoring), tail_aware − random, tail group, no context.
- Expected: tail-aware ahead on tail items without context; retrieval raises accuracy beyond the control;
  the tail-aware advantage shrinks when retrieval is added. In other words, retrieval partly substitutes
  for data selection.
- Any outcome is reportable. A null or reversed result is still a finding.

## Notes

- Scripts only **read** `runs/`, `data/subsets/`, `data/processed/`. They write only to `reports/part4/`
  and `data/part4/`.
- Retrieval searches the train split with TF-IDF. Train documents flagged in Part 2 as versions of val/test
  papers are removed from the index, and any retrieved text nearly identical to the held-out paper is dropped.
- All randomness is seeded (item sampling, distractors, bootstrap), so a rerun gives the same numbers.
