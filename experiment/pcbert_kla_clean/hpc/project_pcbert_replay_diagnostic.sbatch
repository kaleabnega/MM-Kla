#!/usr/bin/env bash
#SBATCH --job-name=project-pcbert-replay
#SBATCH --partition=cvlab-a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURMD_NODENAME:-}" &&
   "${SLURM_JOB_PARTITION:-}" == cvlab-a5000 ]] || exit 2
HPC_DIR="$(pwd -P)"
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Expected commit is required}"
[[ "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" ]] || exit 2
PYTHON="${REPO_DIR}/../.venv-hpc-cu118/bin/python"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
SAVED="${PROJECT_DIR}/outputs/hpc_clear_lactyl_development/baseline/seed_42/results/clear_lactyl/runs/e3ed54d4313f"
OUTPUT="${PROJECT_DIR}/outputs/hpc_pcbert_replay_diagnostic_${SLURM_JOB_ID}/report.json"
[[ -x "${PYTHON}" && -f "${SAVED}/baseline_development.pt" &&
   -f "${SAVED}/validation_predictions.csv" && ! -e "${OUTPUT}" ]] || exit 2
export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1
"${PYTHON}" -u "${PROJECT_DIR}/scripts/diagnose_pcbert_replay.py" \
    --lock "${LOCK}" --saved "${SAVED}" --output "${OUTPUT}" \
    --training-commit e669d3ccfbf35e32275d513fa4ddd6aa1f91c6e7
