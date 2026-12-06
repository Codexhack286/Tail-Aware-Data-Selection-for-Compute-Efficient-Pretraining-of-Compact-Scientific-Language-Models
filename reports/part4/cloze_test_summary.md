# Domain-term cloze, test split

Four-way choice, chance = 0.25. acc = per-byte log-probability choice.

## Accuracy by model and condition (mean over seeds)

| family | strategy | group | closed | control | rag |
|---|---|---|---|---|---|
| custom | random | head | 0.715 | 0.713 | 0.718 |
| custom | random | mid | 0.696 | 0.695 | 0.690 |
| custom | random | tail | 0.668 | 0.657 | 0.662 |
| custom | tail_aware | head | 0.701 | 0.711 | 0.707 |
| custom | tail_aware | mid | 0.720 | 0.703 | 0.708 |
| custom | tail_aware | tail | 0.697 | 0.695 | 0.696 |

## Retrieval effect (accuracy points)

| family | strategy | group | closed | control | rag | rag_minus_closed | rag_minus_control |
|---|---|---|---|---|---|---|---|
| custom | random | head | 0.715 | 0.713 | 0.718 | 0.003 | 0.005 |
| custom | random | mid | 0.696 | 0.695 | 0.690 | -0.006 | -0.005 |
| custom | random | tail | 0.668 | 0.657 | 0.662 | -0.006 | 0.005 |
| custom | tail_aware | head | 0.701 | 0.711 | 0.707 | 0.006 | -0.004 |
| custom | tail_aware | mid | 0.720 | 0.703 | 0.708 | -0.012 | 0.005 |
| custom | tail_aware | tail | 0.697 | 0.695 | 0.696 | -0.001 | 0.001 |

## Tail-aware minus random (accuracy; positive = tail-aware better)

| family | group | effect | mean | t_lo | t_hi | boot_lo | boot_hi | n_seeds | items |
|---|---|---|---|---|---|---|---|---|---|
| custom | head | closed | -0.014 | nan | nan | -0.031 | 0.003 | 1 | 1000 |
| custom | head | rag | -0.011 | nan | nan | -0.029 | 0.007 | 1 | 1000 |
| custom | head | control | -0.002 | nan | nan | -0.018 | 0.014 | 1 | 1000 |
| custom | head | rag - closed (interaction) | 0.003 | nan | nan | -0.013 | 0.020 | 1 | 1000 |
| custom | head | rag - control (interaction) | -0.009 | nan | nan | -0.021 | 0.003 | 1 | 1000 |
| custom | mid | closed | 0.024 | nan | nan | 0.005 | 0.041 | 1 | 1000 |
| custom | mid | rag | 0.018 | nan | nan | 0.001 | 0.035 | 1 | 1000 |
| custom | mid | control | 0.008 | nan | nan | -0.009 | 0.024 | 1 | 1000 |
| custom | mid | rag - closed (interaction) | -0.006 | nan | nan | -0.021 | 0.009 | 1 | 1000 |
| custom | mid | rag - control (interaction) | 0.010 | nan | nan | -0.002 | 0.023 | 1 | 1000 |
| custom | tail | closed | 0.029 | nan | nan | 0.009 | 0.049 | 1 | 1000 |
| custom | tail | rag | 0.034 | nan | nan | 0.014 | 0.054 | 1 | 1000 |
| custom | tail | control | 0.038 | nan | nan | 0.018 | 0.057 | 1 | 1000 |
| custom | tail | rag - closed (interaction) | 0.005 | nan | nan | -0.012 | 0.020 | 1 | 1000 |
| custom | tail | rag - control (interaction) | -0.004 | nan | nan | -0.016 | 0.008 | 1 | 1000 |
| custom | all | closed | 0.013 | nan | nan | 0.002 | 0.024 | 1 | 3000 |
| custom | all | rag | 0.014 | nan | nan | 0.003 | 0.024 | 1 | 3000 |
| custom | all | control | 0.015 | nan | nan | 0.004 | 0.025 | 1 | 3000 |
| custom | all | rag - closed (interaction) | 0.001 | nan | nan | -0.009 | 0.010 | 1 | 3000 |
| custom | all | rag - control (interaction) | -0.001 | nan | nan | -0.008 | 0.006 | 1 | 3000 |

## How often the answer word is in the retrieved text the model sees

| family | group | gold_visible |
|---|---|---|
| custom | head | 0.200 |
| custom | mid | 0.211 |
| custom | tail | 0.249 |
