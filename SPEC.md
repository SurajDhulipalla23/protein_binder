# Agentic protein binder design — project spec

Dec 23, 2026 · Suraj Dhulipalla

## Summary

Build an MCP server that exposes a de novo protein binder design pipeline to Claude as six tools, then test whether an agent reading intermediate scores spends a fixed GPU budget better than the standard fixed pipeline.

The standard protocol is known to be wasteful: in the Bennett et al. binder work, ProteinMPNN designs passed the AlphaFold2 interface filter in roughly 6.6% of cases. That gap is the headroom this project measures.

The deliverable is a public repository, a short write-up, and a taxonomy of where the agent fails. The failure taxonomy is the primary artifact, not the win rate.

## Research question

Given a fixed GPU budget, does an agent that reads intermediate design scores and adapts its sampling produce more filter-passing binders than a fixed pipeline that generates blindly and filters once at the end?

**Hypothesis.** An agent will beat the fixed pipeline on filter-passing designs per GPU-hour, but will lose on design diversity because it collapses onto the first backbone family that scores well.

**Why it is worth asking.** Binder design pipelines spend almost all their compute on candidates that fail a filter applied at the very end. Nothing in the standard protocol reacts to what the scores say partway through.

**What a negative result looks like.** The agent spends its budget worse than the fixed pipeline. That outcome is reportable and is the reason the failure taxonomy, not the win rate, is the primary artifact.

## Scope

**In scope**

- One target protein with published experimental binding results
- An MCP server wrapping existing open-source design tools, with no new model training
- An agent loop that adapts sampling parameters within a fixed compute budget
- Three evaluation arms at matched budget, and a decision log for every agent action
- A retrospective check of the in-silico filters against released experimental measurements

**Out of scope**

- Any wet-lab validation; every result here is computational
- Training or fine-tuning a structure, sequence or affinity model
- Multi-target generalisation, antibody design and small-molecule design
- Beating published binder-design methods on hit rate, which is not the question
- A hosted or productionised service

## Task definition

Design mini-binders (50 to 100 residues) against one target protein, starting from its structure and a set of hotspot residues on the surface to be bound.

**Target selection.** Pick a target whose designed binders have published experimental measurements, so the in-silico filters can be checked against reality afterwards. The Adaptyv Bio Nipah glycoprotein G competition is one such source, and its released designs give a ready-made retrospective set.

**Hotspots.** Define them by distance to residues contacting a known binder in a crystal structure, rather than by eye. Record the definition in the repository so the choice is reproducible.

**One design round.** A round is: generate N backbones, design S sequences per backbone, refold each sequence in complex with the target, score it, and apply the filters. A round is the unit the agent adapts between, and its cost in GPU-seconds is logged.

**Open question.** Which target to use is not settled. It needs published per-design experimental data, a crystal structure with a known binder, and a surface small enough that a mini-binder is plausible.

## MCP server tool surface

Six tools, each a thin wrapper over a subprocess. Every tool writes structures to disk and returns a handle plus summary statistics, never raw coordinates.

| Tool | Inputs | Returns |
| --- | --- | --- |
| `diffuse_backbones` | target PDB, hotspot residues, binder length range, count | run id, backbone paths |
| `design_sequences` | backbone path, sequence count, sampling temperature | sequence ids, ProteinMPNN score per sequence |
| `predict_complex` | sequence id, target | pLDDT, pTM, ipTM, interface pAE, binder-aligned RMSD |
| `score_affinity` | sequence id, target | predicted binding affinity, confidence |
| `apply_filters` | run id, threshold set | pass and fail counts, per-filter breakdown |
| `get_run_summary` | run id | score distributions, GPU-seconds spent, budget remaining |

**The design decision worth writing up.** Returning five numbers from `predict_complex` instead of a structure is what makes an agent loop possible at all: a PDB file of a 400-residue complex would exhaust the context window in a handful of calls.

State that constraint explicitly in the repository README. It is a concrete answer to what is actually hard about deploying AI agents in scientific workflows.

## The agent loop

Scores from each round decide what the next round samples. Each box is one MCP tool call; the loop ends when the budget is spent.

```mermaid
flowchart TD
    A[Diffuse backbones · RFdiffusion] --> B[Design sequences · ProteinMPNN]
    B --> C[Refold and score · ESMFold or Boltz-2]
    C --> D[Apply filters · pAE, RMSD, pLDDT]
    D --> E{Budget left?}
    E -- yes --> F[Adapt parameters · hotspots, length]
    E -- no --> G[Write report · scores, decision log]
    F -- next round --> A
```

The fixed arm runs the top row with unchanged parameters until the budget is spent. Only the agent takes the path back through *Adapt parameters*, and every step along it is written to the decision log.

## Success filters

Use published thresholds rather than inventing new ones, so results are comparable to the literature.

| Filter | Threshold | Source |
| --- | --- | --- |
| Interface confidence | interface pAE < 10 | [Bennett et al. 2022](https://www.biorxiv.org/content/10.1101/2022.06.15.495993v1.full.pdf) |
| Self-consistency | design to refold RMSD < 2 Å | [BoltzDesign1](https://www.biorxiv.org/content/10.1101/2025.04.06.647261v1.full.pdf) |
| Composite, BindCraft style | pTM > 0.55, ipTM > 0.5, design pLDDT > 80 | [Deep Learning for Protein Complex Prediction and Design](https://arxiv.org/pdf/2605.11189) |

Bennett et al. report that designs below the interface pAE threshold had close to ten times the experimental success rate of the overall population, which is why that filter anchors the set.

**Confirm before publishing.** These thresholds were read from the papers' own reporting of them. Check each against the primary text before the write-up goes out, since several variants circulate under similar names.

## Evaluation design

Three arms run at an identical GPU budget, with the same target, hotspots and filters.

| Arm | What it does | Why it is here |
| --- | --- | --- |
| Fixed pipeline | Standard protocol, fixed parameters, filter once at the end | The baseline everyone publishes against |
| Agent | Reads scores each round, adapts parameters, decides when to stop | The treatment |
| Random reallocation | Same budget shuffled randomly across the same parameter settings | Proves any gain is not just variance |

**Primary metric.** Filter-passing designs per GPU-hour, with the fixed pipeline normalised to 1.0.

**Secondary metrics.** Diversity of passing designs, measured as the number of distinct backbone clusters they come from; and the fraction of budget spent on rounds that produced no passing design.

**Repeats.** Three seeds per arm at minimum. Report the spread, not just the mean, because a single run of a stochastic pipeline says little.

**Retrospective check.** Score the released Adaptyv Bio designs with the same pipeline and compare filter verdicts against the published experimental results. This is the only part of the project that touches measured binding.

## Failure taxonomy and logging

The taxonomy is the primary artifact. It requires that every agent decision be logged with the evidence that prompted it, so failures can be classified after the fact rather than guessed at.

**Candidate failure modes**

| Mode | What it looks like in the log |
| --- | --- |
| Premature abandonment | Dropped a backbone family whose later rounds, run separately, would have passed |
| Metric tunnel vision | Chased design pLDDT upward while interface pAE stayed above threshold |
| Diagnosis confusion | Treated "no binder exists at this epitope" as "my sampling settings are wrong" |
| Single-sample overtrust | Expanded a whole round from one confident prediction |
| Budget misread | Spent the remaining budget on a round too small to yield a passing design |
| Parameter thrash | Changed several parameters at once, so no round informs the next |

**Decision log schema.** One JSON record per agent action:

```json
{
  "round": 3,
  "tool": "design_sequences",
  "params": {"backbone": "bb_017", "n": 48, "temperature": 0.2},
  "evidence": {"prev_round_pass_rate": 0.02, "best_ipae": 11.4},
  "stated_reason": "raising sampling count on the only family under ipAE 12",
  "gpu_seconds": 410,
  "budget_remaining_s": 7200
}
```

The `stated_reason` field is what makes classification possible: it records the agent's own account, which can then be compared against what the scores actually supported.

## Tooling, licenses and compute

Every component is open source under a license that permits commercial use, which matters for a portfolio piece aimed at companies.

| Tool | Role | License |
| --- | --- | --- |
| [RFdiffusion](https://github.com/RosettaCommons/RFdiffusion) | Backbone generation | BSD; released free for non-profit and for-profit use |
| [ProteinMPNN](https://github.com/dauparas/ProteinMPNN) | Inverse folding to sequence | MIT |
| [ESMFold](https://github.com/facebookresearch/esm) | Complex refolding and confidence scores | MIT |
| [Boltz-2](https://jclinic.mit.edu/boltz-2-towards-accurate-and-efficient-binding-affinity-prediction/) | Structure plus affinity prediction | MIT, including weights and training code |

**Avoid AlphaFold for refolding.** AlphaFold 3 weights carry use restrictions that complicate anything shown to commercial employers. ESMFold and Boltz-2 cover the same role with no such friction. Verify the current terms of each before publishing.

**Compute.** One rented A100 or RTX 4090. Boltz-2 runs affinity prediction in roughly 18 seconds on a single consumer GPU, so the budget is dominated by backbone diffusion and refolding, not affinity scoring.

**Budget.** Fix a per-arm budget in GPU-seconds before the first run and hold it across all three arms. Nine runs at three seeds per arm is the minimum, so size the budget so that the full matrix fits in the rental window.

## Milestones

Three weeks part-time, with a working baseline before any agent code is written.

1. **Week 1 — pipeline and server.** Install the tools, reproduce one design round by hand, confirm the filters run end to end, then wrap the six tools as an MCP server.
2. **Week 2 — arms and runs.** Implement the fixed and random arms, write the agent loop and its decision log, then run all three arms at three seeds each.
3. **Week 3 — analysis and write-up.** Classify every logged decision into the taxonomy, run the retrospective check against published measurements, and write the repository README and the short report.

**Gate after week 1.** If a single design round cannot be reproduced end to end, stop and fix that before writing any agent code. An agent on top of a broken pipeline measures nothing.

## Deliverables

- A public repository with the MCP server, the three arms, and the run scripts
- Decision logs for every run, committed as data so the taxonomy can be re-derived
- A results table: passing designs per GPU-hour and diversity, per arm, with spread across seeds
- The failure taxonomy, with a logged example of each mode
- The retrospective comparison against published experimental measurements
- A README that states the context-window constraint behind the tool design, and a short report of 1,500 to 2,500 words
- Continuous integration running the filter code against a small fixture set, matching the practice in the closed-loop stimulation repository

## Risks and limitations

**In-silico passes are not binders.** Everything measured here is a filter verdict from a predictive model. Say so plainly in the README and the report. Anyone reviewing this at a design company will test for that distinction early, and claiming more than the evidence supports costs more than the project gains.

**Other risks**

| Risk | Mitigation |
| --- | --- |
| The agent's gain is seed noise | Three seeds per arm and the random reallocation arm |
| No target with usable published data | Settle the target in week 1; fall back to a purely relative comparison across arms |
| GPU cost overruns | Fix the per-arm budget in GPU-seconds up front and enforce it in `get_run_summary` |
| Tool installation consumes the schedule | The week 1 gate exists for this; budget the whole first week for it |
| Filters disagree across refolding models | Report one model's verdicts as primary and the other's as a cross-check, never mixed |
| Agent decisions are unclassifiable after the fact | The `stated_reason` field in the decision log, written at decision time |

**A known weakness.** The three arms share one target, so the result says nothing about whether an agent's advantage generalises across epitopes. Name that limit in the report rather than letting a reviewer find it.

## References

- [Bennett et al., Improving de novo protein binder design with deep learning](https://www.biorxiv.org/content/10.1101/2022.06.15.495993v1.full.pdf) — the interface pAE filter and its relationship to experimental success
- [Watson et al., De novo design of protein structure and function with RFdiffusion](https://doi.org/10.1038/s41586-023-06415-8)
- [Dauparas et al., Robust deep learning-based protein sequence design using ProteinMPNN](https://doi.org/10.1126/science.add2187)
- [Boltz-2: Towards Accurate and Efficient Binding Affinity Prediction](https://jclinic.mit.edu/boltz-2-towards-accurate-and-efficient-binding-affinity-prediction/)
- [BoltzDesign1](https://www.biorxiv.org/content/10.1101/2025.04.06.647261v1.full.pdf) — self-consistency and cross-model consistency success definitions
- [Deep Learning for Protein Complex Prediction and Design](https://arxiv.org/pdf/2605.11189) — BindCraft-style composite thresholds
- [Baker Lab announcement, RFdiffusion free and open source](https://www.bakerlab.org/2023/03/30/rf-diffusion-now-free-and-open-source/) — license terms
- [Australian Protein Design Initiative binder design workshop](https://australian-protein-design-initiative.github.io/binder-design-workshop/rfdiffusion_background.html) — a worked RFdiffusion to ProteinMPNN to AlphaFold2 protocol

The papers above were read through their abstracts and reported thresholds, not in full. Confirm every number taken from them against the primary text before publishing.
