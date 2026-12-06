# Word-class breakdown, test split (1 seed pairs)

delta = tail_aware - random mean loss per word (nats; negative = tail-aware better).

## head

| class | words | random | tail_aware | delta | seeds_negative | share_of_group_change |
|---|---|---|---|---|---|---|
| other content word | 1897884 | 5.9309 | 5.9727 | 0.0419 | 0 | 0.5253 |
| domain term | 166329 | 6.6422 | 6.8178 | 0.1755 | 0 | 0.1930 |
| function word | 1232291 | 2.5413 | 2.5625 | 0.0212 | 0 | 0.1730 |
| math/LaTeX | 12792 | 17.6104 | 18.1899 | 0.5794 | 0 | 0.0490 |
| number | 34453 | 11.2585 | 11.4210 | 0.1625 | 0 | 0.0370 |
| punctuation/format | 53802 | 4.3984 | 4.4736 | 0.0752 | 0 | 0.0268 |
| end-of-text | 18592 | 0.9220 | 0.8889 | -0.0331 | 1 | -0.0041 |

## mid

| class | words | random | tail_aware | delta | seeds_negative | share_of_group_change |
|---|---|---|---|---|---|---|
| domain term | 114715 | 6.6540 | 6.3599 | -0.2941 | 1 | 0.7965 |
| other content word | 452773 | 6.2486 | 6.2260 | -0.0226 | 1 | 0.2421 |
| number | 9792 | 11.2819 | 11.1940 | -0.0879 | 1 | 0.0203 |
| math/LaTeX | 4641 | 15.6858 | 15.6155 | -0.0703 | 1 | 0.0077 |
| punctuation/format | 14823 | 4.3282 | 4.3084 | -0.0198 | 1 | 0.0069 |
| end-of-text | 4954 | 0.9268 | 0.8913 | -0.0355 | 1 | 0.0041 |
| function word | 340769 | 2.5917 | 2.6014 | 0.0097 | 0 | -0.0777 |

## tail

| class | words | random | tail_aware | delta | seeds_negative | share_of_group_change |
|---|---|---|---|---|---|---|
| domain term | 24783 | 6.8214 | 6.2797 | -0.5417 | 1 | 0.5259 |
| other content word | 103543 | 6.8181 | 6.7157 | -0.1024 | 1 | 0.4154 |
| math/LaTeX | 1297 | 18.9763 | 18.3850 | -0.5913 | 1 | 0.0300 |
| number | 2300 | 11.7606 | 11.5738 | -0.1868 | 1 | 0.0168 |
| punctuation/format | 3340 | 4.4037 | 4.3514 | -0.0523 | 1 | 0.0068 |
| function word | 78284 | 2.6155 | 2.6136 | -0.0019 | 1 | 0.0058 |
| end-of-text | 1144 | 1.0247 | 1.0428 | 0.0181 | 0 | -0.0008 |
