#!/usr/bin/env bash
#SBATCH --job-name=sitecontext-conventional
#SBATCH --partition=cvlab-a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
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
PYTHON="${VENV_DIR}/bin/python"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Set EXPECTED_COMMIT to the pushed commit}"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
PROTEOME="${PROJECT_DIR}/downloaded-dataset/UP000005640_9606.fasta.gz"
ESM2_CACHE="${PROJECT_DIR}/outputs/hpc_r2_conventional_baselines/feature_cache/esm2_site_window_global.npy"
RUN_ROOT="${RUN_ROOT:-${PROJECT_DIR}/outputs/hpc_sitecontext_conventional_v1}"

[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ &&
   "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${PYTHON}" && -f "${VENV_DIR}/.ready" &&
   -f "${ESM2_CACHE}" && -f "${ESM2_CACHE%.npy}.json" &&
   ! -e "${RUN_ROOT}" ]] || exit 2

printf '%s  %s\n' \
    '7bf570becb2fc2dcf3878d20d7bb8ed276dd7ddc8658c23b664a0a39b8388d00' "${LOCK}" \
    'f3fbb6dddf346fd0086d693f783ec476ec802eb56586ed3225a2eda82f72551b' "$(dirname "${LOCK}")/model_manifest.csv" \
    '64299d01e8f41fb6ef03cdf7ec051d3d4e5f041003b6b0fa75b09d439af79dce' "${PROTEOME}" \
    | sha256sum --check --status

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK}"
"${PYTHON}" -m unittest discover -s "${PROJECT_DIR}/tests" \
    -p test_sitecontext_conventional.py -v
"${PYTHON}" -u "${PROJECT_DIR}/scripts/run_clear_sitecontext_conventional.py" \
    --lock "${LOCK}" --proteome "${PROTEOME}" \
    --esm2-cache "${ESM2_CACHE}" --output-root "${RUN_ROOT}"

printf 'job_id=%s\nnode=%s\ncommit=%s\ncache=%s\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" "${ESM2_CACHE}" \
    > "${RUN_ROOT}/job_metadata.txt"
"${PYTHON}" -m pip freeze > "${RUN_ROOT}/requirements.freeze.txt"
