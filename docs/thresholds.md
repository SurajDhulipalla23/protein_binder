# Threshold provenance

Every threshold in `protein_binder.filters.PUBLISHED_SETS` carries
`verified: False` and will keep carrying it until someone reads the number out
of the primary text and records the citation here. `pbd analyze` prints a
warning while any set is unverified, and `tests/test_filters.py` fails if a set
is marked verified without this file being updated.

This is not pedantry. Several variants of each of these thresholds circulate
under similar names — different pAE definitions, RMSD over different atom sets,
pLDDT on the 0–1 or 0–100 scale — and a filter applied with the wrong variant
produces a number that looks publishable and means something else.

## What has to be checked, and what to check it against

| Filter | Value in the code | Source to check | What specifically to confirm |
| --- | --- | --- | --- |
| `interface_pae` | < 10 | [Bennett et al. 2022](https://www.biorxiv.org/content/10.1101/2022.06.15.495993v1.full.pdf) | Whether the cutoff is stated as 10, and whether their "interface pAE" is the mean over inter-chain pairs in **both** directions or one. `structure.interface_pae` averages both blocks; a one-sided definition gives a different number on the same prediction. |
| `self_consistency_rmsd` | < 2 Å | [BoltzDesign1](https://www.biorxiv.org/content/10.1101/2025.04.06.647261v1.full.pdf) | Whether it is CA-only or all-backbone-atom, and whether it is the binder chain alone after superposing the binder, or the binder after superposing the complex. This code uses CA, binder chain only, binder-aligned. |
| `ptm` | > 0.55 | [arXiv 2605.11189](https://arxiv.org/pdf/2605.11189) | Whether the composite is stated with these three values together, and which model's pTM they were calibrated on. |
| `iptm` | > 0.5 | same | As above. ipTM is model-specific; a BindCraft-calibrated cutoff is not automatically right for Boltz-2. |
| `plddt` | > 80 | same | Whether it is the binder's pLDDT or the complex's, and the scale. Boltz reports 0–1; `_plddt_0_100` rescales. |

## Comparison direction

All five comparisons are strict (`<` for maxima, `>` for minima), so a design
sitting exactly on a threshold fails. `tests/fixtures/filter_cases.json`
pins this for every filter. If a source states a threshold inclusively, change
the fixture and the code together — not one of them.

## Once a set is verified

1. Set `verified=True` on that `ThresholdSet`.
2. Add a row below with the page or figure the number came from.
3. Update `test_every_published_threshold_is_unverified_until_checked`.

### Verified thresholds

*(none yet)*

| Filter | Value | Source | Located at | Checked by | Date |
| --- | --- | --- | --- | --- | --- |

## A standing caveat

The three sets were calibrated on AlphaFold2 predictions. This pipeline refolds
with Boltz-2 or ESMFold, so even a correctly transcribed threshold is being
applied to a different model's confidence distribution. The retrospective check
(`pbd retrospective`) is the only thing in this repository that tests whether
these thresholds still sort real binders from non-binders when computed this
way — and it tests the filters on other people's designs, not on anything
generated here. Report the enrichment it produces next to any pass rate, or the
pass rate means very little.
