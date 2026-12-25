# Results

Primary metric: filter-passing designs per GPU-hour, `fixed` normalised to 1.0. Every figure is mean over seeds with the range across seeds in brackets.

| Arm | Passing / GPU-hour | vs baseline | Passing designs | Backbone clusters | Wasted budget | Seeds |
| --- | --- | --- | --- | --- | --- | --- |
| `fixed` | 3.00 [0.00–6.33] | 1.00x | 9 [0–19] | 2.3 [0.0–4.0] | 0.60 [0.28–1.00] | 3 |
| `agent` | 10.80 [1.67–21.71] | 3.60x ⚠︎ | 32 [5–65] | 1.0 [1.0–1.0] | 0.35 [0.00–0.80] | 3 |
| `random` | 4.01 [0.00–9.35] | 1.34x ⚠︎ | 12 [0–28] | 2.0 [0.0–3.0] | 0.46 [0.00–1.00] | 3 |

⚠︎ marks an arm whose across-seed range overlaps the baseline's: the difference in means is not separated from seed noise.

## Warnings

- at least one run used the simulated backend: its scores are generated, not predicted, and must not be reported as results
- thresholds are not marked verified against the primary text; confirm them before publishing (see docs/thresholds.md)

## Every run

| Run | Arm | Seed | Passing | GPU-s | Passing/GPU-h | Clusters | Rounds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `20261225-000635-fixed-s0-20790e` | fixed | 0 | 19 | 10800 | 6.33 | 4 | 5 |
| `20261225-000636-fixed-s1-2074e9` | fixed | 1 | 0 | 10800 | 0.00 | 0 | 5 |
| `20261225-000636-fixed-s2-c55cc2` | fixed | 2 | 8 | 10800 | 2.67 | 3 | 5 |
| `20261225-000635-agent-s0-a8de63` | agent | 0 | 65 | 10776 | 21.71 | 1 | 5 |
| `20261225-000636-agent-s1-c32e56` | agent | 1 | 5 | 10776 | 1.67 | 1 | 9 |
| `20261225-000637-agent-s2-dc01ea` | agent | 2 | 27 | 10792 | 9.01 | 1 | 4 |
| `20261225-000636-random-s0-69a894` | random | 0 | 28 | 10776 | 9.35 | 3 | 6 |
| `20261225-000636-random-s1-c38c83` | random | 1 | 0 | 10798 | 0.00 | 0 | 5 |
| `20261225-000637-random-s2-11e854` | random | 2 | 8 | 10800 | 2.67 | 3 | 2 |