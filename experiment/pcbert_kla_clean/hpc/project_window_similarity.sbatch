#!/usr/bin/env bash
#SBATCH --job-name=project-window-similarity
#SBATCH --partition=cvlab-a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=1-00:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURMD_NODENAME:-}" &&
   "${SLURM_JOB_PARTITION:-}" == cvlab-a5000 ]] || exit 2
HPC_DIR="$(pwd -P)"
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
PYTHON="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}/bin/python"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
EXTERNAL_AUDIT="${PROJECT_DIR}/review_data/clear_kladb_external_v1/audit.json"
CLEAR_PREDICTIONS="${PROJECT_DIR}/outputs/hpc_r2_five_seed_heldout_eval_41dc146/heldout"
FULL_PREDICTIONS="${PROJECT_DIR}/outputs/hpc_clear_kladb_external_full_03ce02d/external"
SAMPLE_PREDICTIONS="${PROJECT_DIR}/outputs/hpc_clear_kladb_external_1to5_e6dd640/external"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Expected pushed commit is required}"
RUN_ROOT="${RUN_ROOT:?New similarity output directory is required}"

[[ "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${PYTHON}" && -f "${CLEAR_PREDICTIONS}/summary.json" &&
   -f "${FULL_PREDICTIONS}/summary.json" &&
   -f "${SAMPLE_PREDICTIONS}/summary.json" && ! -e "${RUN_ROOT}" ]] || exit 2
printf '%s  %s\n' \
    '7bf570becb2fc2dcf3878d20d7bb8ed276dd7ddc8658c23b664a0a39b8388d00' "${LOCK}" \
    'f3fbb6dddf346fd0086d693f783ec476ec802eb56586ed3225a2eda82f72551b' "$(dirname "${LOCK}")/model_manifest.csv" \
    '5a53809d4cb7c74f8b7ddb56a79e3c781ca901d6f04554084cae08de5389b38a' "${EXTERNAL_AUDIT}" \
    'ea354cdf8d48a562dd5dfb7dc43237025ad7d60cf1c2bf5f4a6f7e6ebb078b71' "$(dirname "${EXTERNAL_AUDIT}")/study_external_full.csv" \
    'befc840e0ad1d5c25a8c0ba05da0455d678c95778a35c32a6066b24da194e698' "$(dirname "${EXTERNAL_AUDIT}")/study_external_1to5.csv" \
    | sha256sum --check --status
export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
"${PYTHON}" -m unittest discover -s "${PROJECT_DIR}/tests" \
    -p test_window_similarity.py -v
mkdir -p "${RUN_ROOT}"
printf 'job=%s\nnode=%s\ncommit=%s\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" \
    > "${RUN_ROOT}/job_metadata.txt"
nvidia-smi
"${PYTHON}" -u "${PROJECT_DIR}/scripts/analyze_window_similarity.py" \
    --clear-lock "${LOCK}" --external-audit "${EXTERNAL_AUDIT}" \
    --clear-predictions "${CLEAR_PREDICTIONS}" \
    --external-full-predictions "${FULL_PREDICTIONS}" \
    --external-sample-predictions "${SAMPLE_PREDICTIONS}" \
    --output-dir "${RUN_ROOT}/analysis" --device cuda:0
