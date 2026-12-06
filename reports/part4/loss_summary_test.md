# Held-out loss, test split

Mean over seeds (nats, lower is better).

| family | strategy | overall | head | mid | tail | macro_category | worst_group |
|---|---|---|---|---|---|---|---|
| custom | random | 3.6499 | 3.6051 | 3.7416 | 3.9506 | 3.8557 | 3.9506 |
| custom | tail_aware | 3.6636 | 3.6385 | 3.7081 | 3.8627 | 3.7901 | 3.8627 |

Paired differences against random (negative = strategy better). t interval is over seeds; boot interval is over documents.

| family | comparison | metric | mean | t_lo | t_hi | boot_lo | boot_hi | n_negative | n_seeds |
|---|---|---|---|---|---|---|---|---|---|
| custom | tail_aware - random | overall | 0.0137 | nan | nan | 0.0126 | 0.0148 | 0 | 1 |
| custom | tail_aware - random | head | 0.0333 | nan | nan | 0.0321 | 0.0345 | 0 | 1 |
| custom | tail_aware - random | mid | -0.0335 | nan | nan | -0.0358 | -0.0312 | 1 | 1 |
| custom | tail_aware - random | tail | -0.0879 | nan | nan | -0.0934 | -0.0827 | 1 | 1 |
| custom | tail_aware - random | macro_category | -0.0656 | nan | nan | -0.0686 | -0.0627 | 1 | 1 |
| custom | tail_aware - random | macro_tail | -0.0913 | nan | nan | -0.0967 | -0.0859 | 1 | 1 |
| custom | tail_aware - random | worst_group | -0.0879 | nan | nan | -0.0934 | -0.0827 | 1 | 1 |
| custom | tail_aware - random | tail_per_word | -0.1208 | nan | nan | -0.1287 | -0.1136 | 1 | 1 |
