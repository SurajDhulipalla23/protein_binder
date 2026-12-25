# Agentic protein binder design

An MCP server that exposes a de novo protein binder design pipeline to an agent
as six tools, and a matched-budget experiment asking whether an agent that
reads intermediate design scores spends a fixed GPU budget better than the
standard fixed pipeline.

**The research question.** Given a fixed GPU budget, does an agent that reads
intermediate scores and adapts its sampling produce more filter-passing binders
than a pipeline that generates blindly and filters once at the end?

**The hypothesis.** The agent beats the fixed pipeline on passing designs per
GPU-hour, and loses on diversity, because it collapses onto the first backbone
family that scores well.

**The primary artifact is the failure taxonomy, not the win rate.** A negative
result — the agent spends its budget worse — is reportable, and the interesting
output either way is *where* an agent misreads a scientific pipeline's
intermediate signals. See [SPEC.md](SPEC.md) for the full project spec.

---

## In-silico passes are not binders

Everything this repository measures is a filter verdict from a predictive
model. A design that "passes" has cleared thresholds on predicted confidence
and predicted interface error. It has not been expressed, purified or measured.
No wet-lab validation is in scope, and no claim here should be read as one.

The one place real measurements appear is the retrospective check
([`pbd retrospective`](docs/retrospective.md)), which scores *other people's*
released designs with this pipeline and compares the verdicts against their
published experimental results. That measures the filters, not this
repository's generator — and one of the five filters cannot be applied to a
released design at all, because it has no design backbone to superpose
against. [docs/retrospective.md](docs/retrospective.md) explains what to do
about that instead of quietly substituting a number.

## The context-window constraint behind the tool design

`predict_complex` returns five numbers — pLDDT, pTM, ipTM, interface pAE and
the design-to-refold RMSD — and writes the predicted structure to disk under a
handle. It never returns coordinates.

This is the whole reason an agent loop over this pipeline is possible. A PDB
file for a 400-residue complex is on the order of 300 KB of text, roughly
100,000 tokens. Two or three of those exhaust the context window and the loop
ends before it has adapted to anything. Every tool in the server follows the
same rule: **structures to disk, handles and summary statistics to the model.**

That is a concrete answer to what is actually hard about putting agents into
scientific workflows. The models are not the bottleneck; the interface between
a model's context and a pipeline's output volume is.

## What is here

```
src/protein_binder/
  mcp_server.py        the six tools; ToolSession holds the logic, testable without MCP
  engine.py            runs one design round, charges the budget, logs every decision
  budget.py            the GPU-second ledger; enforced, not merely reported
  filters.py           published thresholds and the per-filter breakdown
  structure.py         PDB parsing, Kabsch RMSD, interface pAE, clustering
  hotspots.py          hotspot definition by contact distance, with provenance
  diversity.py         backbone clustering for the diversity metric
  arms/                fixed, random-reallocation and agent policies
  analysis/            results table, failure taxonomy, retrospective check
  backends/
    simulated.py       deterministic simulator — no GPU, no weights
    subprocess_backend.py  RFdiffusion / ProteinMPNN / Boltz-2 / ESMFold wrappers

configs/               run configurations (simulated demo, real-target template)
docs/
  report.md            the write-up; results sections empty until real runs exist
  thresholds.md        what has to be confirmed for every published threshold
  retrospective.md     how the check against measured binding works, and its gap
results/
  simulated-demo/      nine committed runs on the simulated backend, as data
scripts/
  make_fixtures.py     regenerates the committed structure fixtures
  esmfold_score.py     ESMFold cross-check scorer, run in its own environment
```

### The six tools

| Tool | Inputs | Returns |
| --- | --- | --- |
| `diffuse_backbones` | hotspots, binder length range, count | run id, backbone handles |
| `design_sequences` | backbone id, count, sampling temperature | design ids, ProteinMPNN score each |
| `predict_complex` | design ids | pLDDT, pTM, ipTM, interface pAE, binder RMSD |
| `score_affinity` | design ids | predicted affinity and confidence, where a model supports it |
| `apply_filters` | threshold set | pass/fail counts, per-filter breakdown |
| `get_run_summary` | — | score distributions, GPU-seconds spent, budget remaining |

Every tool reports `budget_remaining_s`. A stage that cannot be paid for in
full is clipped rather than overspent, and the clip is reported — an agent is
never silently given a free round or quietly cut off.

## Quick start

```bash
uv venv && uv pip install -e ".[dev]"
```

Run the three arms against the bundled simulated backend:

```bash
.venv/bin/pbd matrix --config configs/simulated.yaml --seeds 0,1,2 --quiet
```

Nine runs take a couple of seconds. Build the results table and the taxonomy
from what they produced:

```bash
.venv/bin/pbd analyze --runs-dir runs --out results/results.md
```

```bash
.venv/bin/pbd taxonomy --runs-dir runs --out results/taxonomy.md
```

Confirm a premature-abandonment finding by actually re-running the backbone it
names, which is the only thing that settles the counterfactual:

```bash
.venv/bin/pbd rerun-backbone --run runs/<run-id> --backbone <backbone-id> --count 32
```

Serve the tools to an MCP client:

```bash
.venv/bin/pbd serve --config configs/simulated.yaml
```

### The simulated backend is a plumbing test, not a result

`configs/simulated.yaml` runs a deterministic simulator. It invents scores. It
exists so the server, the arms, the decision log, the taxonomy and CI can be
exercised without a rented GPU, and so the experiment's *machinery* can be
debugged before any GPU time is spent on it.

It does model the shape of the problem deliberately — heavy-tailed backbone
quality, an epitope ceiling that resampling cannot lift, and confidence metrics
that improve while the interface does not — because an agent loop tested
against uniform noise would demonstrate nothing. But no number it produces is a
prediction about any protein. Real runs need
`configs/real_target.yaml`, the subprocess backend, and the tools installed.

## Running against the real tools

1. Check out [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) and
   [ProteinMPNN](https://github.com/dauparas/ProteinMPNN), and install
   [Boltz-2](https://github.com/jwohlwend/boltz) in its own environment.
2. Download the target structure and a reference complex containing a known
   binder.
3. Define the hotspots by contact distance, not by eye:

```bash
.venv/bin/pbd hotspots --complex data/reference_complex.pdb --target-chain A --binder-chain B --cutoff 5.0
```

4. Paste the emitted `hotspots:` block into `configs/real_target.yaml` and
   commit the JSON definition alongside it, so the choice is reproducible.
5. Fix the per-arm budget in GPU-seconds *before* the first run and hold it
   across all three arms.

The week-1 gate from SPEC.md applies: reproduce one design round by hand before
writing or trusting anything above it. An agent on top of a broken pipeline
measures nothing. The subprocess wrappers build the documented command lines
but are not exercised by CI, which cannot run GPU tools — treat the first real
round as a test of the wrappers, not just of the pipeline.

## Open items before any of this is published

These are tracked honestly rather than quietly:

- **Thresholds are unverified.** Every number in `filters.PUBLISHED_SETS`
  carries `verified: False` and was taken from reported values, not from the
  primary text. `pbd analyze` prints a warning while that is true. See
  [docs/thresholds.md](docs/thresholds.md).
- **The target is not settled.** It needs published per-design experimental
  data, a crystal structure with a known binder, and a surface small enough for
  a mini-binder. `configs/real_target.yaml` is a template, not a decision.
- **Affinity prediction is not wired up for protein binders.** Boltz-2's
  affinity head targets protein–ligand complexes. `score_affinity` refuses
  rather than returning a plausible-looking number for a question the model was
  not asked. Confirm against current Boltz-2 documentation before relying on
  that refusal.
- **One target only.** The three arms share one epitope, so nothing here speaks
  to whether an agent's advantage generalises.

## Reproducing the analysis without re-running anything

Decision logs are committed as data under
[`results/simulated-demo/`](results/simulated-demo/). `pbd analyze` and
`pbd taxonomy` read finished run directories, so the results table and the
failure taxonomy can be re-derived from the logs alone:

```bash
.venv/bin/pbd taxonomy --runs-dir results/simulated-demo/runs
```

Worth reading in [`results/README.md`](results/README.md): on that demo the
agent's mean was 3.6x the baseline and the table still flags it, because its
across-seed range overlaps the baseline's completely. The fixed arm scored 19,
0 and 8 passing designs on three seeds of one configuration. The only signal
with no overlap is the diversity collapse the hypothesis predicted — so what
this experiment can currently measure cleanly is the *cost* of adaptation, not
its benefit.

The detector settings behind the taxonomy are printed with it, because the
counts move with those settings and a reader should be able to see by how much.

## Tests

```bash
.venv/bin/pytest
```

CI runs the filter code against a fixture set on every push, matching the
practice in the closed-loop stimulation repository, plus the budget ledger, the
structure metrics, the taxonomy detectors and a full three-arm run on the
simulated backend.

## The write-up

[docs/report.md](docs/report.md) holds the method, the design decisions and the
limitations in full. Its results sections are deliberately empty: filling them
from the simulated backend would produce a document that reads like a result
and is not one.

## License

MIT. Every wrapped tool is open source under a license permitting commercial
use; see the table in [SPEC.md](SPEC.md) and verify current terms before
publishing.
