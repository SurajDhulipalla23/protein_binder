# Failure taxonomy

Across 9 run(s). Findings are **candidates**: each names the re-run that would confirm it. Detector settings are listed at the end.

| Mode | Candidates | What it looks like in the log |
| --- | --- | --- |
| `premature_abandonment` | 1 | Dropped a backbone family whose later rounds, run separately, would have passed. |
| `metric_tunnel_vision` | 0 | Chased design pLDDT upward while interface pAE stayed above threshold. |
| `diagnosis_confusion` | 0 | Treated 'no binder exists at this epitope' as 'my sampling settings are wrong'. |
| `single_sample_overtrust` | 0 | Expanded a whole round from one confident prediction. |
| `budget_misread` | 2 | Spent the remaining budget on a round too small to yield a passing design. |
| `parameter_thrash` | 3 | Changed several parameters at once, so no round informs the next. |

## A logged example of each mode

### `premature_abandonment`

- **Run** `20261225-000637-agent-s2-dc01ea`, round 2
- **Signal** backbone r00_bb006 reached interface pAE 13.0 (threshold 10) and was not sampled again, while 1 further round(s) ran
- **Stated reason** (none recorded)
- **Confirm by** pbd rerun-backbone --run <run dir> --backbone r00_bb006 --count 32

```json
{
  "backbone": "r00_bb006",
  "best_interface_pae": 12.999,
  "threshold": 10.0,
  "last_used_round": 2,
  "rounds_after": 1
}
```

### `metric_tunnel_vision`

No instance found in these runs.

### `diagnosis_confusion`

No instance found in these runs.

### `single_sample_overtrust`

No instance found in these runs.

### `budget_misread`

- **Run** `20261225-000636-agent-s1-c32e56`, round 8
- **Signal** final round spent 688 GPU-seconds on 32 designs; at the run's own observed pass rate of 1.7% that is 0.56 expected passes
- **Stated reason** raising sampling count on the 1 backbone(s) under ipAE 14
- **Confirm by** compare against holding the remainder back: a round under one expected pass buys nothing but variance

```json
{
  "final_round_designs": 32,
  "final_round_gpu_seconds": 688.0,
  "observed_pass_rate_before": 0.01736,
  "expected_passes": 0.556,
  "actual_passes": 0
}
```

### `parameter_thrash`

- **Run** `20261225-000635-agent-s0-a8de63`, round 1
- **Signal** round 1 changed 3 parameters at once (seqs_per_backbone, temperature, reuse_backbones), so the previous round cannot explain the next result
- **Stated reason** raising sampling count on the 2 backbone(s) under ipAE 14
- **Confirm by** vary one parameter at a time across two rounds and compare

```json
{
  "changed": [
    "seqs_per_backbone",
    "temperature",
    "reuse_backbones"
  ],
  "before": {
    "seqs_per_backbone": 8,
    "temperature": 0.1,
    "reuse_backbones": []
  },
  "after": {
    "seqs_per_backbone": 32,
    "temperature": 0.07500000000000001,
    "reuse_backbones": [
      "r00_bb002",
      "r00_bb005"
    ]
  }
}
```

## Detector settings

```json
{
  "reachable_margin": 4.0,
  "dead_margin": 6.0,
  "patience_rounds": 3,
  "plddt_gain": 2.0,
  "ipae_noise": 0.5,
  "expansion_factor": 2.0,
  "thrash_parameters": 3
}
```
