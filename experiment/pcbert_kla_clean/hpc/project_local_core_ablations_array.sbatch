#!/usr/bin/env bash
#SBATCH --job-name=project-local-core
#SBATCH --partition=cvlab-a5000
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=1-00:00:00
#SBATCH --array=0-4%2
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail
[[ -n "${SLURM_JOB_ID:-}" && -n "${SLURMD_NODENAME:-}" &&
   "${SLURM_JOB_PARTITION:-}" == cvlab-a5000 &&
   -n "${SLURM_ARRAY_TASK_ID:-}" ]] || {
    echo "Refusing to train outside a Slurm compute allocation." >&2; exit 2;
}
HPC_DIR="$(pwd -P)"
[[ -f "${HPC_DIR}/project_local_core_ablations_array.sbatch" ]] || exit 2
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
PROTEOME="${PROJECT_DIR}/downloaded-dataset/UP000005640_9606.fasta.gz"
SNAPSHOT="/share-home/sgp2_kli/.cache/huggingface/hub/models--facebook--esm2_t30_150M_UR50D/snapshots/a695f6045e2e32885fa60af20c13cb35398ce30c"
BASELINE_ROOT="${PROJECT_DIR}/outputs/hpc_selected_site_followup_ablations_five_seeds/results/mean_protein_context"
LOCAL_ONLY_ROOT="${PROJECT_DIR}/outputs/hpc_r2_five_seed_heldout/local_only"
RUN_ROOT="${PROJECT_DIR}/outputs/hpc_local_core_ablations_array"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Set EXPECTED_COMMIT to the pushed commit}"
VARIANTS=(
    no_local_bilstm masked_local_flanks shuffled_local_flanks
    no_local_refinements local_composition_only
)
VARIANT="${VARIANTS[SLURM_ARRAY_TASK_ID]:?Invalid array index}"

[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || exit 2
[[ "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${VENV_DIR}/bin/python" && -f "${VENV_DIR}/.ready" &&
   -f "${SNAPSHOT}/model.safetensors" &&
   ! -e "${RUN_ROOT}/results/${VARIANT}" ]] || exit 2
for seed in 42 123 777 2025 3407; do
    [[ -f "${BASELINE_ROOT}/seed_${seed}/report.json" &&
       -f "${BASELINE_ROOT}/seed_${seed}/validation_predictions.csv" &&
       -f "${LOCAL_ONLY_ROOT}/seed_${seed}/report.json" &&
       -f "${LOCAL_ONLY_ROOT}/seed_${seed}/validation_predictions.csv" ]] || exit 2
done
printf '%s  %s\n' \
    '7bf570becb2fc2dcf3878d20d7bb8ed276dd7ddc8658c23b664a0a39b8388d00' "${LOCK}" \
    'f3fbb6dddf346fd0086d693f783ec476ec802eb56586ed3225a2eda82f72551b' "$(dirname "${LOCK}")/model_manifest.csv" \
    '64299d01e8f41fb6ef03cdf7ec051d3d4e5f041003b6b0fa75b09d439af79dce' "${PROTEOME}" \
    | sha256sum --check --status

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1
"${VENV_DIR}/bin/python" -m unittest discover \
    -s "${PROJECT_DIR}/tests" -p test_positional_local_core_ablations.py -v
"${VENV_DIR}/bin/python" -m unittest discover \
    -s "${PROJECT_DIR}/tests" -p test_positional_mean_context_ablations.py -v
"${VENV_DIR}/bin/python" -m unittest discover \
    -s "${PROJECT_DIR}/tests" -p test_run_clear_mean_context_ablation_task.py -v
mkdir -p "${RUN_ROOT}/metadata" "${RUN_ROOT}/results"
printf 'job_id=%s\narray_task=%s\nnode=%s\ncommit=%s\nvariant=%s\nseeds=42,123,777,2025,3407\nheldout_test_scored=false\n' \
    "${SLURM_JOB_ID}" "${SLURM_ARRAY_TASK_ID}" "${SLURMD_NODENAME}" \
    "${EXPECTED_COMMIT}" "${VARIANT}" > "${RUN_ROOT}/metadata/${VARIANT}.txt"
"${VENV_DIR}/bin/python" -m pip freeze > "${RUN_ROOT}/metadata/${VARIANT}.requirements.txt"
nvidia-smi
"${VENV_DIR}/bin/python" -u "${PROJECT_DIR}/scripts/run_clear_mean_context_ablation_task.py" \
    --variant "${VARIANT}" --lock "${LOCK}" --proteome "${PROTEOME}" \
    --checkpoint-snapshot "${SNAPSHOT}" \
    --baseline-root "${BASELINE_ROOT}" --local-only-root "${LOCAL_ONLY_ROOT}" \
    --output-root "${RUN_ROOT}/results" --device cuda:0
