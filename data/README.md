# data/

Prepared target structures. **Mostly not committed** — run
`python scripts/fetch_target.py` to materialise it.

| File | Committed | What it is |
| --- | --- | --- |
| `nipah_g_hotspots.json` | yes | provenance for the derived hotspots |
| `2vsm.pdb` | no | 2VSM as RCSB serves it |
| `nipah_g_reference_complex.pdb` | no | chains A+B, polymer atoms only |
| `nipah_g_target.pdb` | no | chain A only, 413 residues |
| `nipah_g_target_cropped.pdb` | no | chain A within 12 Å of a hotspot, 157 residues |

The structures are regenerable and RCSB already hosts the source, so committing
a few hundred kilobytes of coordinates would add nothing a checksum does not.
What *is* committed is enough to reproduce them byte for byte: the accession and
three sha256 values in `scripts/fetch_target.py`, the preparation rules in the
same file, and the hotspot record here. The script fails loudly on a checksum
mismatch rather than letting the pipeline run against a structure the committed
hotspots were not derived from.

`nipah_g_hotspots.json` is the file [SPEC.md](../SPEC.md) asks for when it says
the hotspot definition must be recorded in the repository so the choice is
reproducible. It carries the reference complex and its checksum, the two chain
ids, the cutoff, how many contacts were found, and the rule that cut 35 down to
6 with the per-residue burial counts.

See [docs/target.md](../docs/target.md) for why this target, what the crop
costs, and what has not been verified.
