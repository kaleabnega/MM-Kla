#!/usr/bin/env bash
#SBATCH --job-name=project-site-followup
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
   "${SLURM_JOB_PARTITION:-}" == cvlab-a5000 ]] || {
    echo "Refusing to train outside a Slurm compute allocation." >&2; exit 2;
}
HPC_DIR="$(pwd -P)"
[[ -f "${HPC_DIR}/project_selected_site_followup_ablations_five_seeds.sbatch" ]] || exit 2
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
PROTEOME="${PROJECT_DIR}/downloaded-dataset/UP000005640_9606.fasta.gz"
SNAPSHOT="/share-home/sgp2_kli/.cache/huggingface/hub/models--facebook--esm2_t30_150M_UR50D/snapshots/a695f6045e2e32885fa60af20c13cb35398ce30c"
SELECTED_ROOT="${PROJECT_DIR}/outputs/hpc_positional_plm_site_ablations_five_seeds/results/no_multiscale_convolutions"
LOCAL_ONLY_ROOT="${PROJECT_DIR}/outputs/hpc_r2_five_seed_heldout/local_only"
RUN_ROOT="${PROJECT_DIR}/outputs/hpc_selected_site_followup_ablations_five_seeds"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Set EXPECTED_COMMIT to the pushed commit}"

[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || exit 2
[[ "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${VENV_DIR}/bin/python" && -f "${VENV_DIR}/.ready" &&
   -f "${SNAPSHOT}/model.safetensors" && ! -e "${RUN_ROOT}" ]] || exit 2
for seed in 42 123 777 2025 3407; do
    [[ -f "${SELECTED_ROOT}/seed_${seed}/report.json" &&
       -f "${SELECTED_ROOT}/seed_${seed}/validation_predictions.csv" &&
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
    -s "${PROJECT_DIR}/tests" -p test_positional_selected_followup_ablations.py -v
"${VENV_DIR}/bin/python" -m unittest discover \
    -s "${PROJECT_DIR}/tests" -p test_run_clear_selected_site_followup_ablations.py -v
mkdir -p "${RUN_ROOT}"
printf 'job_id=%s\nnode=%s\ncommit=%s\nseeds=42,123,777,2025,3407\nnew_variants=4\nnew_runs=20\nreused_local_only_runs=5\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" \
    > "${RUN_ROOT}/job_metadata.txt"
"${VENV_DIR}/bin/python" -m pip freeze > "${RUN_ROOT}/requirements.freeze.txt"
nvidia-smi
"${VENV_DIR}/bin/python" -u "${PROJECT_DIR}/scripts/run_clear_selected_site_followup_ablations.py" \
    --lock "${LOCK}" --proteome "${PROTEOME}" \
    --checkpoint-snapshot "${SNAPSHOT}" \
    --selected-root "${SELECTED_ROOT}" --local-only-root "${LOCAL_ONLY_ROOT}" \
    --output-root "${RUN_ROOT}/results" --device cuda:0
