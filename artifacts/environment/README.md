# Training environment

`sitecontext-training.freeze.txt` is the dependency snapshot recorded with
the five-seed SiteContext-Kla training run. It is provided for environment
reconstruction, while `experiment/pcbert_kla_clean/requirements.txt` lists
the project's direct dependency ranges. The CUDA build of PyTorch in the
snapshot is specific to the HPC setup and may require a different wheel on
another system. The pretrained ESM2-150M model weights are a separate,
revision-pinned dependency; see the checkpoint catalog.
