#!/usr/bin/env bash
#SBATCH --job-name=sitecontext-eval
#SBATCH --partition=cvlab-a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-2%2
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURMD_NODENAME:-}" &&
   "${SLURM_JOB_PARTITION:-}" == cvlab-a5000 ]] || exit 2

case "${SLURM_ARRAY_TASK_ID:-}" in
    0) COHORT=clear_heldout ;;
    1) COHORT=kladb_1to5 ;;
    2) COHORT=kladb_full ;;
    *) exit 2 ;;
esac

HPC_DIR="$(pwd -P)"
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}"
PYTHON="${VENV_DIR}/bin/python"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
CLEAR_PROTEOME="${PROJECT_DIR}/downloaded-dataset/UP000005640_9606.fasta.gz"
EXTERNAL_PROTEOME="${PROJECT_DIR}/outputs/kladb_human_preparation/candidate_proteins.fasta"
EXTERNAL_DIR="${PROJECT_DIR}/review_data/clear_kladb_external_v1"
SNAPSHOT="/share-home/sgp2_kli/.cache/huggingface/hub/models--facebook--esm2_t30_150M_UR50D/snapshots/a695f6045e2e32885fa60af20c13cb35398ce30c"
CHECKPOINT_ROOT="${PROJECT_DIR}/outputs/hpc_selected_site_followup_ablations_five_seeds/results/mean_protein_context"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Set EXPECTED_COMMIT to the pushed commit}"
RUN_ROOT="${RUN_ROOT:?Set a new output root}"
OUTPUT_ROOT="${RUN_ROOT}/${COHORT}"

[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ &&
   "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${PYTHON}" && -f "${VENV_DIR}/.ready" &&
   -f "${SNAPSHOT}/model.safetensors" && ! -e "${OUTPUT_ROOT}" ]] || exit 2
for seed in 42 123 777 2025 3407; do
    [[ -f "${CHECKPOINT_ROOT}/seed_${seed}/model.pt" &&
       -f "${CHECKPOINT_ROOT}/seed_${seed}/report.json" &&
       -f "${CHECKPOINT_ROOT}/seed_${seed}/validation_predictions.csv" ]] || exit 2
done
printf '%s  %s\n' \
    '7bf570becb2fc2dcf3878d20d7bb8ed276dd7ddc8658c23b664a0a39b8388d00' "${LOCK}" \
    'f3fbb6dddf346fd0086d693f783ec476ec802eb56586ed3225a2eda82f72551b' "$(dirname "${LOCK}")/model_manifest.csv" \
    '64299d01e8f41fb6ef03cdf7ec051d3d4e5f041003b6b0fa75b09d439af79dce' "${CLEAR_PROTEOME}" \
    | sha256sum --check --status
if [[ "${COHORT}" != clear_heldout ]]; then
    printf '%s  %s\n' \
        '6ccb7f01fec221980eaa82dd5020cb38fb724759f8d4ede18628354c9fa01c80' "${EXTERNAL_PROTEOME}" \
        '5a53809d4cb7c74f8b7ddb56a79e3c781ca901d6f04554084cae08de5389b38a' "${EXTERNAL_DIR}/audit.json" \
        | sha256sum --check --status
fi

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1
"${PYTHON}" -m unittest discover -s "${PROJECT_DIR}/tests" \
    -p test_positional_selected_followup_ablations.py -v
mkdir -p "${RUN_ROOT}"
printf 'job_id=%s\nnode=%s\ncommit=%s\ncohort=%s\nseeds=42,123,777,2025,3407\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" "${COHORT}" \
    > "${RUN_ROOT}/${COHORT}.job_metadata.txt"
nvidia-smi
"${PYTHON}" -u "${PROJECT_DIR}/scripts/evaluate_sitecontext_kla.py" \
    --cohort "${COHORT}" --lock "${LOCK}" \
    --clear-proteome "${CLEAR_PROTEOME}" \
    --external-proteome "${EXTERNAL_PROTEOME}" \
    --external-dir "${EXTERNAL_DIR}" --snapshot "${SNAPSHOT}" \
    --checkpoint-root "${CHECKPOINT_ROOT}" --output-root "${OUTPUT_ROOT}" \
    --device cuda:0
