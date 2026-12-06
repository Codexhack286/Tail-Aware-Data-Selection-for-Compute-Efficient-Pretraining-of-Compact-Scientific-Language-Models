# Why categories gain from tail-aware selection (val split)

55 categories with at least 20 evaluation documents. delta < 0 means tail-aware lowered the category's loss.

## Rank correlation with delta (negative rho = more of the feature, more gain)

| feature | spearman_rho | p |
|---|---|---|
| log_sampling_ratio | -0.611 | 0.000 |
| js_from_head | -0.671 | 0.000 |
| novel_word_rate | -0.641 | 0.000 |
| tokens_per_word | -0.255 | 0.060 |
| baseline_loss | -0.312 | 0.020 |

Partial rank correlation of vocabulary distance with delta, controlling for sampling ratio and baseline loss: r = -0.381 (p = 0.00406).

## Linear model, standardized predictors, HC3 robust standard errors

| term | coef_per_sd | se_hc3 | t | p | r2 | n |
|---|---|---|---|---|---|---|
| intercept | -0.0501 | 0.0048 | -10.5077 | 0.0000 | 0.5448 | 55 |
| log_sampling_ratio | -0.0234 | 0.0076 | -3.0843 | 0.0033 | 0.5448 | 55 |
| js_from_head | -0.0123 | 0.0068 | -1.8041 | 0.0772 | 0.5448 | 55 |
| tokens_per_word | -0.0078 | 0.0036 | -2.1647 | 0.0352 | 0.5448 | 55 |
| baseline_loss | 0.0015 | 0.0075 | 0.1986 | 0.8434 | 0.5448 | 55 |

## Predictor correlations (Spearman)

| index | log_sampling_ratio | js_from_head | tokens_per_word | baseline_loss |
|---|---|---|---|---|
| log_sampling_ratio | 1.00 | 0.83 | 0.08 | 0.59 |
| js_from_head | 0.83 | 1.00 | 0.17 | 0.54 |
| tokens_per_word | 0.08 | 0.17 | 1.00 | 0.00 |
| baseline_loss | 0.59 | 0.54 | 0.00 | 1.00 |

## Largest gains and losses

| primary_category | group | delta | log_sampling_ratio | js_from_head | baseline_loss | docs |
|---|---|---|---|---|---|---|
| cond-mat.mtrl-sci | tail | -0.160 | 1.232 | 0.176 | 3.996 | 45 |
| physics.flu-dyn | tail | -0.137 | 1.282 | 0.215 | 3.830 | 33 |
| astro-ph.IM | tail | -0.136 | 1.274 | 0.193 | 3.967 | 30 |
| physics.chem-ph | tail | -0.127 | 1.252 | 0.201 | 3.951 | 33 |
| math.PR | tail | -0.116 | 1.071 | 0.305 | 3.799 | 22 |
| physics.comp-ph | tail | -0.112 | 1.217 | 0.188 | 3.826 | 40 |
| quant-ph | mid | -0.112 | 0.903 | 0.122 | 3.734 | 137 |
| physics.ao-ph | tail | -0.108 | 1.418 | 0.223 | 3.955 | 31 |
| cs.RO | head | -0.003 | 0.275 | 0.084 | 3.674 | 576 |
| cs.CR | mid | 0.008 | 0.281 | 0.083 | 3.753 | 462 |
| cs.IR | mid | 0.021 | 0.444 | 0.071 | 3.624 | 391 |
| cs.AI | head | 0.021 | -0.479 | 0.032 | 3.821 | 2451 |
| cs.LG | head | 0.026 | -1.025 | 0.018 | 3.576 | 7539 |
| cs.MM | tail | 0.026 | 1.199 | 0.186 | 3.505 | 36 |
| cs.CV | head | 0.044 | -0.476 | 0.045 | 3.539 | 2438 |
| cs.CL | head | 0.072 | -0.754 | 0.044 | 3.588 | 4434 |

Figure: figures\category_gains_val.png
