#!/usr/bin/env bash
#SBATCH --job-name=project-imbalance-analysis
#SBATCH --partition=cvlab-a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURMD_NODENAME:-}" &&
   "${SLURM_JOB_PARTITION:-}" == cvlab-a5000 ]] || exit 2
HPC_DIR="$(pwd -P)"
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
PYTHON="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}/bin/python"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Pushed commit required}"
RUN_ROOT="${RUN_ROOT:?New output directory required}"
[[ "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${PYTHON}" && ! -e "${RUN_ROOT}" ]] || exit 2
mkdir -p "${RUN_ROOT}"
printf 'job=%s\nnode=%s\ncommit=%s\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" \
    > "${RUN_ROOT}/job_metadata.txt"
"${PYTHON}" -m unittest discover -s "${PROJECT_DIR}/tests" \
    -p test_imbalance_operating_points.py -v
"${PYTHON}" -u "${PROJECT_DIR}/scripts/analyze_imbalance_operating_points.py" \
    --clear-lock "${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json" \
    --external-audit "${PROJECT_DIR}/review_data/clear_kladb_external_v1/audit.json" \
    --clear-predictions "${PROJECT_DIR}/outputs/hpc_r2_five_seed_heldout_eval_41dc146/heldout" \
    --sample-predictions "${PROJECT_DIR}/outputs/hpc_clear_kladb_external_1to5_e6dd640/external" \
    --full-predictions "${PROJECT_DIR}/outputs/hpc_clear_kladb_external_full_03ce02d/external" \
    --ablation-root "${PROJECT_DIR}/outputs/hpc_positional_plm_site_ablations_five_seeds/results" \
    --transkla-root "${PROJECT_DIR}/outputs/hpc_transkla_matched_five_seeds/results" \
    --output "${RUN_ROOT}/analysis.json"
