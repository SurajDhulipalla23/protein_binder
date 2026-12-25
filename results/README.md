# Results

## `simulated-demo/` — machinery, not results

Nine runs (three arms × three seeds) on the **simulated backend**. Committed so
the pipeline can be inspected end to end and the taxonomy re-derived without
re-running anything:

```bash
pbd analyze --runs-dir results/simulated-demo/runs
```

```bash
pbd taxonomy --runs-dir results/simulated-demo/runs
```

**The scores in these logs are invented.** They come from
`protein_binder.backends.simulated`, which has no model and no GPU behind it.
Nothing in `simulated-demo/results.md` is a claim about protein binder design.
What it does show is that the experiment's machinery works: a fixed budget is
enforced across three arms, every decision is logged with the evidence that
prompted it, and the analysis refuses to flatter its own numbers.

Each run directory holds `manifest.json`, `report.json`, `designs.jsonl`,
`rounds.jsonl` and `decisions.jsonl`. Structures are not committed — they are
large and regenerable from the seed in the manifest.

### What the demo shows about the method, not the science

Three things in `simulated-demo/results.md` are worth reading, because they are
properties of the analysis rather than of the simulator:

1. **The agent's 3.6x is flagged `⚠︎`.** Its across-seed range (1.67 – 21.71
   passes per GPU-hour) overlaps the fixed arm's (0.00 – 6.33). On the mean it
   looks like a clear win; on the spread it is not separated from seed noise.
   This is exactly the reading SPEC.md demands and exactly the one a
   mean-only table would hide.
2. **Seed variance dwarfs the arm difference.** The fixed arm scored 19, 0 and 8
   passing designs on three seeds of the same configuration. Any write-up
   quoting a single run of this pipeline, in either direction, would be quoting
   noise.
3. **The diversity collapse is the one clean signal.** The agent returned 1
   backbone cluster on every seed against the fixed arm's 2.3 average, with no
   overlap. The hypothesis in SPEC.md predicted exactly this, and it is the
   part the simulator was built to make possible rather than to guarantee.

Read (1) and (3) together: the thing the experiment can currently measure
cleanly is the *cost* of adaptation, not its benefit. If that holds on real
tools, the honest headline is about diversity, not about hit rate.

## Real runs

Nothing here yet. A real result needs, at minimum:

- the subprocess backend against installed RFdiffusion, ProteinMPNN and Boltz-2
- a settled target with published per-design experimental measurements
- the thresholds confirmed against the primary texts (see
  [docs/thresholds.md](../docs/thresholds.md))
- the retrospective check run against the released designs

Until then, no number in this directory belongs in a write-up, a CV line or a
conversation with a design company.
