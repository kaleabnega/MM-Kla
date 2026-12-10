#!/usr/bin/env bash
#SBATCH --job-name=sitecontext-profile
#SBATCH --partition=cvlab-a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURMD_NODENAME:-}" &&
   "${SLURM_JOB_PARTITION:-}" == cvlab-a5000 ]] || exit 2

HPC_DIR="$(pwd -P)"
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}"
PYTHON="${VENV_DIR}/bin/python"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
PROTEOME="${PROJECT_DIR}/downloaded-dataset/UP000005640_9606.fasta.gz"
SNAPSHOT="/share-home/sgp2_kli/.cache/huggingface/hub/models--facebook--esm2_t30_150M_UR50D/snapshots/a695f6045e2e32885fa60af20c13cb35398ce30c"
SITECONTEXT_ROOT="${PROJECT_DIR}/outputs/hpc_selected_site_followup_ablations_five_seeds/results/mean_protein_context"
LOCAL_ROOT="${PROJECT_DIR}/outputs/hpc_r2_five_seed_heldout/local_only"
ESM2_ROOT="${PROJECT_DIR}/outputs/hpc_mean_context_ablations_array/results/esm2_only"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Set EXPECTED_COMMIT to the pushed commit}"
RUN_ROOT="${RUN_ROOT:?Set a new output root}"

[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ &&
   "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${PYTHON}" && -f "${VENV_DIR}/.ready" &&
   -f "${SNAPSHOT}/model.safetensors" && ! -e "${RUN_ROOT}" ]] || exit 2
for root in "${SITECONTEXT_ROOT}" "${LOCAL_ROOT}" "${ESM2_ROOT}"; do
    [[ -f "${root}/seed_42/model.pt" && -f "${root}/seed_42/report.json" &&
       -f "${root}/seed_42/validation_predictions.csv" ]] || exit 2
done
printf '%s  %s\n' \
    '7bf570becb2fc2dcf3878d20d7bb8ed276dd7ddc8658c23b664a0a39b8388d00' "${LOCK}" \
    'f3fbb6dddf346fd0086d693f783ec476ec802eb56586ed3225a2eda82f72551b' "$(dirname "${LOCK}")/model_manifest.csv" \
    '64299d01e8f41fb6ef03cdf7ec051d3d4e5f041003b6b0fa75b09d439af79dce' "${PROTEOME}" \
    | sha256sum --check --status

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1
"${PYTHON}" -m unittest discover -s "${PROJECT_DIR}/tests" \
    -p test_positional_mean_context_ablations.py -v
mkdir -p "${RUN_ROOT}"
printf 'job_id=%s\nnode=%s\ncommit=%s\nprofile_seed=42\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" \
    > "${RUN_ROOT}/job_metadata.txt"
nvidia-smi
"${PYTHON}" -u "${PROJECT_DIR}/scripts/profile_sitecontext_kla_controls.py" \
    --lock "${LOCK}" --proteome "${PROTEOME}" --snapshot "${SNAPSHOT}" \
    --sitecontext-root "${SITECONTEXT_ROOT}" --local-root "${LOCAL_ROOT}" \
    --esm2-root "${ESM2_ROOT}" --output-dir "${RUN_ROOT}/results" --device cuda:0
