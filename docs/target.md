# The target

Nipah virus glycoprotein G (NiV-G), from PDB **2VSM**, with hotspots derived
from its ephrin-B2 interface. Settled 2026-12-24.

SPEC.md left this open and listed three requirements. NiV-G is the candidate
that meets all three at once, and this document records what was checked, what
the choice costs, and what still is not verified.

## Why this target

**Published per-design experimental data.** Adaptyv Bio's Nipah competition
released wet-lab measurements for roughly 1,200 designs on 2026-01-21, with
per-design binding affinity, expression and neutralisation data downloadable
from Proteinbase. This is the retrospective set — the only place in the project
where measured binding appears. See the caveats below before treating it as
ground truth.

**A crystal structure with a known binder.** 2VSM is the NiV-G β-propeller
(chain A, residues 188–602) in complex with ephrin-B2 (chain B, residues
28–165) at 1.80 Å. Ephrin-B2 is NiV-G's natural host receptor, not a designed
mini-binder — which is exactly what makes it useful. It marks the
receptor-binding site with a real, measured interface rather than a predicted
one, so hotspots can be derived by contact distance as SPEC.md requires.

**A surface a mini-binder can cover.** Ephrin-B2 contacts 35 residues of
chain A. Its buried core is six, which is the right order for RFdiffusion
hotspots.

## Reproducing the setup

```bash
python scripts/fetch_target.py
```

This downloads 2VSM from RCSB, verifies three sha256 checksums, strips solvent
and glycans, writes the prepared structures into `data/`, re-derives the
hotspots, and exits non-zero if they no longer match the committed config.

The structures themselves are not committed — `.gitignore` keeps `*.pdb` out,
and RCSB already serves the source. What is committed is everything needed to
reproduce them byte for byte: the accession, the three checksums in the script,
the preparation rules, and the resulting provenance record in
`data/nipah_g_hotspots.json`. If RCSB re-releases the entry, the checksum fails
loudly rather than the pipeline silently running against a different structure.

## The hotspots

```
A389  A490  A504  A530  A559  A581
```

Derived as: residues of chain A with any heavy atom within 5.0 Å of chain B,
ranked by how many ephrin-B2 heavy atoms each sits within 5.0 Å of, top six,
reported in residue order. Burial counts are recorded in the config comment and
in `data/nipah_g_hotspots.json`.

These are **Y389, Q490, W504, Q530, Q559 and Y581** — the residues that
published descriptions of the NiV-G/ephrin-B2 interface centre on. That
agreement is a check on the derivation, not an input to it: the ranking saw
only atom counts, and the residue identities were read out afterwards.

**Why ranked by burial and not by residue number.** The original rule kept the
first N contacts in residue order. On the synthetic fixture that was harmless,
because its interface was one contiguous patch. On a real 35-residue interface
it returned A238–A242 and A305 — the rim of the epitope, being whichever end of
the chain the interface happens to start at. Nothing about those residues is
wrong, but nothing makes them hotspots either. Ranking by buried atom count
returns the core. The count is a cheap stand-in for buried surface area, not an
SASA calculation, and the ranking it produced is recorded so a reader can
disagree with it.

**Two bugs this target surfaced**, both invisible to the synthetic fixture:

1. 2VSM assigns 705 waters, 56 N-acetylglucosamines and 4 isopropanols to
   chains A and B. `contact_residues` counted every atom in a chain, so
   interface waters were being returned as hotspot residues of the target.
   Interface work has to ask "is this part of the protein", which is not the
   same question as "is this in chain A". Now filtered, with a regression test
   using a deliberately bridging water.
2. The provenance comment described the geometry backwards — "chain B contacts
   within 5.0 Å of chain A" for what is actually chain A residues near chain B.

## The crop, and what it costs

`configs/nipah_g_cropped.yaml` is the config to run. It uses a target cropped
to the 157 residues within 12 Å of a hotspot, instead of the full 413.

The reason is arithmetic, and `pbd preflight` shows it:

| Config | Designs in budget | Expected passing | Verdict |
| --- | --- | --- | --- |
| `nipah_g.yaml` (413 residues) | ~109 | ~7 per arm | inside seed noise |
| `nipah_g_cropped.yaml` (157 residues) | ~406 | ~27 per arm | workable |

Refolding is ~75% of every round, and at full-domain size six GPU-hours buys
about seven passing designs per arm. Seed-to-seed spread on a *single*
configuration is already that big — the simulated demo's fixed arm scored 19, 0
and 8 across three seeds — so a run at that size could not separate the arms
from noise whatever it returned. It would be a plumbing test wearing an
experiment's clothes.

**What the crop costs is real.** The cropped target is a fragment of a
β-propeller. A refolding model asked to fold it in isolation is being asked
about a structure that does not exist on its own, and its confidence estimates
for the target side of the complex should not be trusted. Two consequences:

- Use the crop for the compute-bound comparison *between arms*, which is the
  experiment. All three arms get the identical cropped target, so the
  comparison stays internally valid.
- Re-score surviving designs against `configs/nipah_g.yaml`'s full domain
  before claiming anything about a specific design. Those are different
  numbers, and mixing them is the same error as mixing folding models.

Cropping targets for RFdiffusion is standard — its own PPI examples do it — but
the refolding half is where the approximation bites, and that is not something
this repository has measured.

## Caveats on the retrospective set

The Adaptyv data is the only measured binding in the project, and four things
limit what it can settle.

**The published KD is a fitted proxy.** NiV-G is a tetramer, and Proteinbase
states plainly that most binding curves do not follow clean 1:1 kinetics; the
ranking KD is "derived from standardized 1:1 fitting" over curves that bivalent
and conformational models also fit. The ground-truth label is therefore itself
a model output, not a direct measurement. An enrichment computed against it
inherits that.

**The counts disagree across sources.** Proteinbase's own page says 1,196
designs tested, 1,028 expressed and 111 binding in its text, while its sidebar
says 1,201 validated and 116 binders; a Seqera write-up reports 1,030 and 103.
These are probably different release snapshots. Use the downloaded file's own
row count and say which snapshot it is, rather than quoting any of these.

**The construct is wider than the structure.** Adaptyv validated against the
NiV-G extracellular domain, residues 71–602. 2VSM covers 188–602. Designs that
targeted the N-terminal stalk, 71–187, are binding a region this structure does
not contain and this pipeline never sees. They are not comparable to designs
aimed at the receptor-binding site, and filtering the retrospective set to
designs plausibly aimed at the β-propeller is an unsolved problem here.

**No organiser-specified epitope.** Competitors chose their own epitopes.
The retrospective therefore compares our filters against designs aimed at
various parts of NiV-G, while our pipeline only ever designs against one
epitope. That weakens it from "do our filters predict binding for this
campaign" to "do our filters predict binding for NiV-G binders generally".

Combined with the fact that `binder_rmsd` cannot be computed for a released
sequence at all (see [retrospective.md](retrospective.md)), the retrospective
should be read as a check on the interface-pAE filter, not on the composite.

## Not verified

- **No tool has been run against this config.** `pbd check` confirms paths
  exist; nothing here has executed RFdiffusion, ProteinMPNN or Boltz-2. On this
  machine `pbd check` reports all three absent.
- **The cost model is estimated, not measured.** `cost_model.calibrated: false`
  in both configs, and `pbd preflight` repeats it on every run. The figures are
  scaled by a square-of-length assumption for the attention term and ignore
  everything else. Replacing them with a timed round is the week-1 gate.
- **The filter thresholds are still unverified** against their primary sources.
  See [thresholds.md](thresholds.md). They were calibrated on AlphaFold2 and are
  being applied to Boltz-2 output here, which is an open question on this
  target as much as on any other.
- **The Adaptyv file's format and licence** are not stated on the pages that
  describe it. Check both before redistributing anything derived from it.

## The week-1 gate

In order:

```bash
python scripts/fetch_target.py
pbd check --config configs/nipah_g_cropped.yaml
pbd preflight --config configs/nipah_g_cropped.yaml
```

Then, by hand and before trusting the pipeline above it: generate one backbone,
design one sequence, refold it, and check that the five numbers the pipeline
reports match what the tools' own output files say. Time that round, put the
measured per-stage seconds into `cost_model`, set `calibrated: true`, and
re-run `pbd preflight`. If the round count has moved materially, resize the
round before spending the rental, not after.
