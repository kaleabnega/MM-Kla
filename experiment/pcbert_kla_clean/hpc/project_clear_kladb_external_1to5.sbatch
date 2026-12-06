#!/usr/bin/env bash
#SBATCH --job-name=project-kladb-external
#SBATCH --partition=cvlab-a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=2-00:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURMD_NODENAME:-}" &&
   "${SLURM_JOB_PARTITION:-}" == cvlab-a5000 ]] || exit 2
HPC_DIR="$(pwd -P)"
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}"
TRANSKLA_DIR="${TRANSKLA_DIR:-${REPO_DIR}/../TransKla-source}"
PYTHON="${VENV_DIR}/bin/python"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
CLEAR_PROTEOME="${PROJECT_DIR}/downloaded-dataset/UP000005640_9606.fasta.gz"
EXTERNAL_PROTEOME="${PROJECT_DIR}/outputs/kladb_human_preparation/candidate_proteins.fasta"
EXTERNAL_DIR="${PROJECT_DIR}/review_data/clear_kladb_external_v1"
SNAPSHOT="/share-home/sgp2_kli/.cache/huggingface/hub/models--facebook--esm2_t30_150M_UR50D/snapshots/a695f6045e2e32885fa60af20c13cb35398ce30c"
ABLATIONS="${PROJECT_DIR}/outputs/hpc_positional_plm_site_ablations_five_seeds/results"
TRANSKLA="${PROJECT_DIR}/outputs/hpc_transkla_matched_five_seeds/results"
COMPARATORS="${PROJECT_DIR}/outputs/hpc_r2_comparators_five_seeds"
PREVIOUS="${PROJECT_DIR}/outputs/hpc_clear_lactyl_development"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Expected pushed commit is required}"
RUN_ROOT="${RUN_ROOT:?New external output directory is required}"

[[ "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${PYTHON}" && -f "${VENV_DIR}/.ready" &&
   -f "${COMPARATORS}/verified_runs.json" &&
   -f "${SNAPSHOT}/model.safetensors" && ! -e "${RUN_ROOT}" ]] || exit 2
printf '%s  %s\n' \
    '7bf570becb2fc2dcf3878d20d7bb8ed276dd7ddc8658c23b664a0a39b8388d00' "${LOCK}" \
    'f3fbb6dddf346fd0086d693f783ec476ec802eb56586ed3225a2eda82f72551b' "$(dirname "${LOCK}")/model_manifest.csv" \
    '64299d01e8f41fb6ef03cdf7ec051d3d4e5f041003b6b0fa75b09d439af79dce' "${CLEAR_PROTEOME}" \
    '6ccb7f01fec221980eaa82dd5020cb38fb724759f8d4ede18628354c9fa01c80' "${EXTERNAL_PROTEOME}" \
    'befc840e0ad1d5c25a8c0ba05da0455d678c95778a35c32a6066b24da194e698' "${EXTERNAL_DIR}/study_external_1to5.csv" \
    '5a53809d4cb7c74f8b7ddb56a79e3c781ca901d6f04554084cae08de5389b38a' "${EXTERNAL_DIR}/audit.json" \
    '3f0ac7070bbc94b82b08c063c9884a7d022974fcff0ca45012bd0b1483d75581' "${TRANSKLA_DIR}/train_TransKla.py" \
    | sha256sum --check --status
export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1
"${PYTHON}" -m unittest discover \
    -s "${PROJECT_DIR}/tests" -p test_clear_saved_evaluation.py -v
mkdir -p "${RUN_ROOT}"
printf 'job=%s\nnode=%s\ncommit=%s\ncohort=%s\nseeds=42,123,777,2025,3407\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" \
    "${EXTERNAL_DIR}/study_external_1to5.csv" > "${RUN_ROOT}/job_metadata.txt"
nvidia-smi
"${PYTHON}" -m pip freeze > "${RUN_ROOT}/requirements.freeze.txt"
"${PYTHON}" -u "${PROJECT_DIR}/scripts/evaluate_clear_kladb_external.py" \
    --lock "${LOCK}" --clear-proteome "${CLEAR_PROTEOME}" \
    --external-proteome "${EXTERNAL_PROTEOME}" \
    --external-manifest "${EXTERNAL_DIR}/study_external_1to5.csv" \
    --external-audit "${EXTERNAL_DIR}/audit.json" --snapshot "${SNAPSHOT}" \
    --ablation-root "${ABLATIONS}" --transkla-root "${TRANSKLA}" \
    --transkla-source "${TRANSKLA_DIR}/train_TransKla.py" \
    --previous-root "${PREVIOUS}" --comparator-root "${COMPARATORS}" \
    --output-root "${RUN_ROOT}/external" --device cuda:0
