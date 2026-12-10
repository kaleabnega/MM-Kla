# SiteContext-Kla inference

`proteins.fasta` contains the complete reference sequence for one validation
protein, and `sites.csv` names two one-based candidate lysine positions.
`example_output.csv` is the output of this command with the seed-42 checkpoint
on the study's Slurm GPU environment. The checkpoint's original saved
validation scores are in `reference_scores_seed_42.csv`; the two outputs
differ by less than 0.00003 due to numerical execution differences. Small
differences can also occur across hardware or library versions.

From `experiment/pcbert_kla_clean` after installing `requirements.txt`:

```bash
python scripts/predict_sitecontext_kla.py \
  --proteins examples/proteins.fasta \
  --sites examples/sites.csv \
  --checkpoint ../../artifacts/checkpoints/sitecontext-kla/seed_42/model.pt \
  --snapshot /path/to/models--facebook--esm2_t30_150M_UR50D/snapshots/a695f6045e2e32885fa60af20c13cb35398ce30c \
  --output examples/predictions.csv \
  --device auto
```

The snapshot must be the pinned revision of
`facebook/esm2_t30_150M_UR50D` and include tokenizer/configuration files and
`model.safetensors`. The script uses the same 1,000-residue chunks with
100-residue overlap and the same embedding-stitching rule as training. A GPU
is recommended; CPU inference is supported but can be slow for large proteins.
The command does not download model files or overwrite an existing output.

Input FASTA identifiers may be accessions or UniProt-style `sp|ACCESSION|NAME`
headers. Candidate rows must use the exact CSV header shown in `sites.csv`.
Every site must be a lysine with 25 canonical amino acids on each side;
terminal, non-lysine, noncanonical-window, duplicate, and missing-protein
sites are rejected. The full sequence may contain `X` outside candidate
windows. Repeated sites on the same protein reuse one ESM2 encoding.

`score` is a ranking score, not a calibrated probability. `call_at_0.5` is a
convenience decision under the study's fixed threshold. To reproduce the
five independent runs, invoke the command separately with each checkpoint
in [the artifact catalog](../../../artifacts/checkpoints/README.md). Do not
average their scores and present that as a reported single-model result.
