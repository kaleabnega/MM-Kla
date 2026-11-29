# CLEAR-Lactyl structure feasibility audit

`project_clear_structure_audit.sbatch` checks the locked 51-residue windows against
the pinned human reference proteome, then queries the official AlphaFold Database
prediction API. A model covers a site only when its reported residue range and
sequence agree exactly with that reference. The audit also samples coordinate
files to inspect site pLDDT and count confidence-filtered contacts outside the
51-residue sequence window. It does not train a predictor or score the held-out
test partition.

The complete manifest contains 29,431 sites on 4,402 proteins. Eighty-five
proteins, containing 2,517 sites, exceed 2,700 residues; their AlphaFold
predictions may require separate fragment handling. Metadata coverage alone
does not establish contact reliability. The sampled coordinate results are
diagnostic, not an estimate of all-site structural quality.

The Slurm job uses four CPUs, 12 GiB RAM, no GPU, and the existing isolated HPC
Python environment. It refuses to run outside a Slurm compute allocation and
checks the locked input hashes and repository commit. The compute node must
have access to `https://alphafold.ebi.ac.uk/`. Responses and sampled structures
are cached under `outputs/hpc_clear_structure_audit/results/`; reruns can reuse
the cache if the same run directory is retained.

The output `report.json` separates API errors, model-sequence mismatch or
unavailability, and site coverage for each split and label. Coordinate-file
errors are recorded per sampled site. Contact counts use C-alpha distances
at most 10 Angstrom, site and contact pLDDT at least 70, and sequence
separation greater than 25 residues. These thresholds are audit settings,
not selected against validation performance. Predicted contacts should not be
treated as experimentally observed interactions; inter-domain confidence
requires more than local pLDDT.

The sources for model files and confidence interpretation are the
[AlphaFold Database API](https://alphafold.ebi.ac.uk/api-docs) and the
[EMBL-EBI documentation](https://www.ebi.ac.uk/training/online/courses/navigating-alphafold-database/understanding-the-structure-prediction-page/downloading-files/).
