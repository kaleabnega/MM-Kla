#!/usr/bin/env bash
#SBATCH --job-name=project-r2-comparators
#SBATCH --partition=cvlab-a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=5-00:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURMD_NODENAME:-}" &&
   "${SLURM_JOB_PARTITION:-}" == cvlab-a5000 ]] || exit 2
HPC_DIR="$(pwd -P)"
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Expected pushed commit is required}"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
ROOT="${PROJECT_DIR}/outputs/hpc_r2_comparators_five_seeds"
PREVIOUS="${PROJECT_DIR}/outputs/hpc_clear_lactyl_development"
PYTHON="${VENV_DIR}/bin/python"
[[ "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${PYTHON}" && -f "${VENV_DIR}/.ready" ]] || exit 2
[[ -f "${PREVIOUS}/deepkla_aligned/seed_42/results/best_model.pt" ]] || exit 2
export HF_HUB_OFFLINE=1
mkdir -p "${ROOT}"
printf 'job=%s\nnode=%s\ncommit=%s\nseeds=42,123,777,2025,3407\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" > "${ROOT}/job_metadata.txt"
nvidia-smi
"${PYTHON}" -m pip freeze > "${ROOT}/requirements.freeze.txt"

for seed in 123 777 2025 3407; do
    for model in baseline hybridkla_architecture_aligned; do
        if [[ "${model}" == baseline && "${seed}" == 123 ]] &&
           compgen -G "${ROOT}/baseline/seed_123/results/clear_lactyl/runs/*/baseline_development.pt" > /dev/null; then
            echo "Reusing completed PCBert-Kla seed 123"
            continue
        fi
        RUN_MODEL="${model}" RUN_SEED="${seed}" OUTPUT_ROOT="${ROOT}" \
            bash "${HPC_DIR}/run_clear_development.sh"
    done
    "${PYTHON}" -u "${PROJECT_DIR}/scripts/run_deepkla_clear.py" \
        --clear-lock "${LOCK}" --output-dir "${ROOT}/deepkla_aligned/seed_${seed}/results" \
        --device cuda:0 --seed "${seed}" --epochs 30 --patience 5 --batch-size 64
done
for seed in 42 123 777 2025 3407; do
    "${PYTHON}" -u "${PROJECT_DIR}/scripts/run_attentionkla_clear_single.py" \
        --lock "${LOCK}" --output-dir "${ROOT}/attentionkla/seed_${seed}/development" \
        --device cuda:0 --seed "${seed}" --epochs 15 --patience 2
done
"${PYTHON}" -u "${PROJECT_DIR}/scripts/verify_r2_comparator_runs.py" \
    --lock "${LOCK}" --previous "${PREVIOUS}" \
    --new-root "${ROOT}"
