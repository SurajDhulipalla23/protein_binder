# Does an agent spend a binder-design budget better than a fixed protocol?

**Status: draft. The results sections are empty on purpose.**

SPEC.md asks for a report of 1,500 to 2,500 words. This file is the part of it
that can be written honestly before any real run exists: the question, the
method, the design decisions and the limitations. The numbers are not here
because they do not exist yet, and filling the tables from the simulated
backend would produce a document that reads like a result and is not one.

Sections marked **[awaiting real runs]** are placeholders with the analysis
command that will fill them.

---

## 1. The question

De novo binder design pipelines spend almost all of their compute on candidates
that fail a filter applied at the very end. In the Bennett et al. work,
ProteinMPNN designs passed the AlphaFold2 interface filter in roughly 6.6% of
cases. Nothing in the standard protocol reacts to what the intermediate scores
say partway through: the pipeline generates blindly, filters once, and discards.

Given a fixed GPU budget, does an agent that reads intermediate design scores
and adapts its sampling produce more filter-passing binders than that fixed
pipeline?

The hypothesis, stated before any run: the agent wins on passing designs per
GPU-hour and loses on design diversity, because it collapses onto the first
backbone family that scores well.

## 2. Why the failure taxonomy is the primary artifact

A win rate from one target, three seeds and a simulated-score sanity check is a
weak claim however it lands. The durable output is the catalogue of *how* an
agent misreads a scientific pipeline's intermediate signals, because those
failure modes recur in any agent-over-instrument deployment and do not depend
on this target or this budget.

So the experiment is built to make failures classifiable rather than to make
the agent look good. Every decision is written to a log at decision time with
the evidence that prompted it and the policy's own stated reason, and the
taxonomy is derived afterwards by comparing the two. A reason recorded after
the fact would be a rationalisation; `stated_reason` is written before the
compute is spent.

## 3. Method

### 3.1 The tool surface, and the constraint that shaped it

The pipeline is exposed to the agent as six MCP tools: `diffuse_backbones`,
`design_sequences`, `predict_complex`, `score_affinity`, `apply_filters` and
`get_run_summary`.

`predict_complex` returns five numbers — pLDDT, pTM, ipTM, interface pAE and
the design-to-refold RMSD — and writes the predicted structure to disk under a
handle. It never returns coordinates.

This is the design decision worth reporting. A PDB file for a 400-residue
complex is roughly 300 KB of text, on the order of 100,000 tokens. Two or three
of them exhaust the context window, and the agent loop ends before it has
adapted to anything. Returning summary statistics instead of structures is not
an optimisation; it is the precondition for the loop existing. The general form
of the lesson: putting an agent over a scientific instrument is mostly a problem
of designing the *reduction* from the instrument's output to something a model
can hold in its head, and that reduction is where the domain judgement lives.
Choosing which five numbers go in the return value is the scientific decision in
this project, not choosing the models.

### 3.2 The arms

Three arms at identical budget, target, hotspots and filters, differing only in
the policy that sets each round's parameters:

| Arm | Policy |
| --- | --- |
| Fixed | Unchanged parameters every round; the baseline everyone publishes against |
| Agent | Reads each round's scores, adapts, decides when to stop |
| Random reallocation | The same budget shuffled randomly across the same parameter settings, with no access to the scores |

The random arm is the control that separates "adapting helped" from "these
settings happened to be luckier". It draws from exactly the parameter grid the
agent may choose from, so neither arm has a wider menu than the other.

All three run through one engine, so a difference in the primary metric cannot
come from a difference in plumbing.

### 3.3 Budget accounting

The budget is a hard ledger, not a report. A stage is clipped to what the
remaining budget can pay for and then stops; no arm can overspend, and none can
be quietly cut off without that appearing in its log. Two accounting modes
exist — wall clock for real GPU runs, a per-stage cost model for simulated ones
— and a ledger refuses to be charged in the other mode. Pooling runs from
different modes would make the primary metric meaningless, so the analysis
warns rather than averaging.

### 3.4 Filters

Published thresholds, not invented ones: interface pAE < 10 (Bennett et al.),
design-to-refold RMSD < 2 Å (BoltzDesign1), and a BindCraft-style confidence
composite (pTM > 0.55, ipTM > 0.5, pLDDT > 80). The primary metric is reported
against the conjunction of all three.

Every one of these is currently marked unverified in the code, because each was
read from reported values rather than from the primary text, and several
variants circulate under similar names. `docs/thresholds.md` lists what has to
be confirmed for each, including the specific ambiguities: whether interface pAE
is averaged over one inter-chain block or both, whether the self-consistency
RMSD is CA-only, and which model's confidence distribution the composite was
calibrated on. The last of these does not go away even when the numbers are
confirmed: all three sets were calibrated on AlphaFold2, and this pipeline
refolds with Boltz-2 or ESMFold.

### 3.5 Agent implementations

Two, measuring slightly different things.

A deterministic heuristic policy reads the same summary statistics the tools
return and applies explicit rules. It is reproducible across nine runs and runs
in CI, so it is what the matrix uses.

A Claude policy sees the same numbers rendered as text and answers with the next
round's parameters and its reason for them. It is the arm the project is
actually about, and it is not reproducible.

The difference between these and a free-running agent driving the MCP server
directly is worth stating plainly: constraining the agent to one decision per
round removes most of its opportunities to waste budget. Both implemented arms
therefore flatter the agent relative to the deployment they stand in for.

## 4. Results **[awaiting real runs]**

> Generate with:
> ```
> pbd analyze --runs-dir runs --out docs/results.md
> ```

| Arm | Passing / GPU-hour | vs baseline | Passing designs | Backbone clusters | Wasted budget |
| --- | --- | --- | --- | --- | --- |
| Fixed | — | 1.00x | — | — | — |
| Agent | — | — | — | — | — |
| Random | — | — | — | — | — |

Report the across-seed range for every figure, and mark any arm whose range
overlaps the baseline's. On the simulated demo the agent's mean was 3.6x the
baseline while its range overlapped the baseline's completely — a 3.6x that
means nothing. Expect to have to write that sentence about the real runs too.

## 5. Failure taxonomy **[awaiting real runs]**

> Generate with:
> ```
> pbd taxonomy --runs-dir runs --out docs/taxonomy.md
> ```

Six candidate modes, each defined by what it looks like in the decision log:
premature abandonment, metric tunnel vision, diagnosis confusion, single-sample
overtrust, budget misread, and parameter thrash.

Two things to carry into the write-up:

**Findings are candidates, not confirmed failures.** "Premature abandonment" is
defined by what later rounds *would* have produced, which no log can show. Each
finding therefore names the re-run that would settle it, and
`pbd rerun-backbone` performs exactly that counterfactual — designing more
sequences on the abandoned backbone and reporting whether any pass. Compute
spent on a counterfactual is recorded in its own run directory and stays out of
the primary metric.

**The detector settings move the counts.** The margin that counts as "within
reach of the threshold" is a classifier parameter, not a scientific one. It is
printed with every taxonomy report, and the sensitivity of the counts to it
belongs in the report rather than in a footnote.

Modes are only evaluated for policies that read the scores. The fixed arm
abandons every backbone by construction and the random arm changes four
parameters at once by definition; charging either with misreading evidence would
turn the taxonomy into a restatement of which arm it ran on.

## 6. Retrospective check against measured binding **[awaiting real runs]**

The only part of this project that touches real measurements. Released designs
from a public competition are scored with the same pipeline and the same
thresholds, and the filter verdicts are compared against the published
experimental outcomes: precision, recall, base rate and enrichment.

The number to read is enrichment — precision over base rate. Bennett et al.
report close to tenfold for the interface pAE filter. An enrichment near 1.0
would mean the filter sorted nothing, and would make every pass rate elsewhere
in this report close to meaningless.

This measures the filters, not the generator: the released designs were produced
by other people's methods.

## 7. Limitations

**In-silico passes are not binders.** Every "pass" in this report is a
threshold verdict on a predictive model's output. Nothing was expressed,
purified or measured by this project. A reviewer at a design company will test
for that distinction early, and claiming more than the evidence supports costs
more than the project gains.

**One target, one epitope.** The three arms share a single target — Nipah virus
glycoprotein G, PDB 2VSM, hotspots derived from its ephrin-B2 interface — so
nothing here speaks to whether an agent's advantage generalises across epitopes.
This is the limitation most likely to be mistaken for a result.

**The target is cropped.** The comparison runs against the 157 residues within
12 Å of a hotspot, not the full 413-residue domain, because the full domain buys
only about seven expected passing designs per arm in six GPU-hours — less than
the seed spread below. All three arms get the identical cropped target, so the
comparison between them stays valid, but the cropped fragment is not a protein
that folds on its own and the target-side confidence numbers should not be read
as if it were. Surviving designs have to be re-scored against the full domain,
and those are different numbers. See docs/target.md.

**The retrospective's ground truth is a fitted proxy.** NiV-G is a tetramer; the
released affinities come from a standardised 1:1 fit over curves that the
data's own publishers say do not follow 1:1 kinetics. The validated construct is
also wider than the structure (residues 71–602 against 188–602), so designs
aimed at the N-terminal stalk are not comparable to anything this pipeline
produces. Any enrichment figure inherits both problems.

**Seed noise is large.** On the simulated demo, the fixed arm produced 19, 0 and
8 passing designs across three seeds of an identical configuration. Three seeds
is the stated minimum and is probably not enough to separate arms on the primary
metric; it may only be enough for the diversity metric, where the simulated
demo showed no overlap at all.

**The agent arms are constrained.** One decision per round, within a fixed round
structure and a shared parameter grid. A free-running agent over the MCP server
has more ways to waste a budget than any arm measured here.

**Thresholds are transplanted.** AlphaFold2-calibrated cutoffs applied to
Boltz-2 or ESMFold confidence distributions. The retrospective check is the only
evidence offered that they still sort anything.

**Affinity prediction is absent.** Boltz-2's affinity head targets
protein–ligand complexes, so `score_affinity` refuses for protein binders rather
than returning a plausible number for a question the model was not asked. The
interface readouts carry the whole interface signal.

## 8. What would change the conclusion

- A real-tool run where the agent's across-seed range clears the baseline's.
- A retrospective enrichment near 1.0, which would undercut the filters the
  whole comparison rests on.
- A second target showing the diversity collapse does or does not recur.
- Any of the six failure modes confirmed by counterfactual re-run rather than
  merely flagged.

## References

See the reference list in [SPEC.md](../SPEC.md). Every number taken from those
papers was read from their reported values rather than their primary text and
must be confirmed before this report goes out.
