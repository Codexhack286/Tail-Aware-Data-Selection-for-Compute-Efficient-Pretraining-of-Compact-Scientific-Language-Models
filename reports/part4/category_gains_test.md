# Why categories gain from tail-aware selection (test split)

60 categories with at least 20 evaluation documents. delta < 0 means tail-aware lowered the category's loss.

## Rank correlation with delta (negative rho = more of the feature, more gain)

| feature | spearman_rho | p |
|---|---|---|
| log_sampling_ratio | -0.650 | 0.000 |
| js_from_head | -0.675 | 0.000 |
| novel_word_rate | -0.619 | 0.000 |
| tokens_per_word | -0.060 | 0.651 |
| baseline_loss | -0.406 | 0.001 |

Partial rank correlation of vocabulary distance with delta, controlling for sampling ratio and baseline loss: r = -0.307 (p = 0.017).

## Linear model, standardized predictors, HC3 robust standard errors

| term | coef_per_sd | se_hc3 | t | p | r2 | n |
|---|---|---|---|---|---|---|
| intercept | -0.0552 | 0.0043 | -12.7647 | 0.0000 | 0.5557 | 60 |
| log_sampling_ratio | -0.0252 | 0.0064 | -3.9069 | 0.0003 | 0.5557 | 60 |
| js_from_head | -0.0083 | 0.0066 | -1.2606 | 0.2128 | 0.5557 | 60 |
| tokens_per_word | -0.0021 | 0.0037 | -0.5639 | 0.5751 | 0.5557 | 60 |
| baseline_loss | -0.0034 | 0.0078 | -0.4344 | 0.6657 | 0.5557 | 60 |

## Predictor correlations (Spearman)

| index | log_sampling_ratio | js_from_head | tokens_per_word | baseline_loss |
|---|---|---|---|---|
| log_sampling_ratio | 1.00 | 0.86 | 0.01 | 0.61 |
| js_from_head | 0.86 | 1.00 | 0.04 | 0.61 |
| tokens_per_word | 0.01 | 0.04 | 1.00 | -0.05 |
| baseline_loss | 0.61 | 0.61 | -0.05 | 1.00 |

## Largest gains and losses

| primary_category | group | delta | log_sampling_ratio | js_from_head | baseline_loss | docs |
|---|---|---|---|---|---|---|
| cond-mat.mtrl-sci | tail | -0.146 | 1.232 | 0.176 | 3.994 | 45 |
| physics.chem-ph | tail | -0.140 | 1.252 | 0.201 | 4.100 | 27 |
| physics.flu-dyn | tail | -0.140 | 1.282 | 0.215 | 3.857 | 27 |
| physics.comp-ph | tail | -0.116 | 1.217 | 0.188 | 3.897 | 36 |
| astro-ph.IM | tail | -0.116 | 1.274 | 0.193 | 3.930 | 27 |
| physics.ao-ph | tail | -0.109 | 1.418 | 0.223 | 3.907 | 29 |
| physics.geo-ph | tail | -0.107 | 1.306 | 0.229 | 4.007 | 23 |
| q-fin.ST | tail | -0.103 | 1.297 | 0.217 | 3.854 | 31 |
| cmp-lg | tail | -0.003 | 1.106 | 0.239 | 4.107 | 29 |
| cs.CR | mid | 0.010 | 0.281 | 0.083 | 3.746 | 512 |
| cs.AI | head | 0.018 | -0.479 | 0.032 | 3.847 | 2440 |
| cs.IR | mid | 0.020 | 0.444 | 0.071 | 3.593 | 404 |
| cs.MM | tail | 0.022 | 1.199 | 0.186 | 3.366 | 31 |
| cs.LG | head | 0.024 | -1.025 | 0.018 | 3.569 | 7644 |
| cs.CV | head | 0.041 | -0.476 | 0.045 | 3.529 | 2379 |
| cs.CL | head | 0.071 | -0.754 | 0.044 | 3.565 | 4470 |

Figure: figures\category_gains_test.png
