#!/usr/bin/env bash
#SBATCH --job-name=project-site-ablate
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
[[ -f "${HPC_DIR}/project_positional_plm_site_ablations_five_seeds.sbatch" ]] || {
    echo "Submit from the hpc directory." >&2; exit 2;
}
PROJECT_DIR="$(cd "${HPC_DIR}/.." && pwd)"
REPO_DIR="$(cd "${PROJECT_DIR}/../.." && pwd)"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}"
LOCK="${PROJECT_DIR}/outputs/clear_lactyl_locked/split_audit.json"
PROTEOME="${PROJECT_DIR}/downloaded-dataset/UP000005640_9606.fasta.gz"
SNAPSHOT="/share-home/sgp2_kli/.cache/huggingface/hub/models--facebook--esm2_t30_150M_UR50D/snapshots/a695f6045e2e32885fa60af20c13cb35398ce30c"
FULL_42="${PROJECT_DIR}/outputs/hpc_positional_plm_site_skip_single_seed42/results/report.json"
FULL_OTHER="${PROJECT_DIR}/outputs/hpc_positional_plm_site_skip_five_seeds/results"
NO_SITE_42="${PROJECT_DIR}/outputs/hpc_positional_plm_global_single_seed42/results/report.json"
RUN_DIR="${PROJECT_DIR}/outputs/hpc_positional_plm_site_ablations_five_seeds"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?Set EXPECTED_COMMIT to the full pushed commit}"

[[ "${EXPECTED_COMMIT}" =~ ^[0-9a-f]{40}$ ]] || exit 2
[[ "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" ]] || {
    echo "Project checkout differs from expected clean commit." >&2; exit 2;
}
[[ -x "${VENV_DIR}/bin/python" && -f "${VENV_DIR}/.ready" &&
   -f "${SNAPSHOT}/model.safetensors" && -f "${FULL_42}" &&
   -f "${FULL_OTHER}/seed_3407/report.json" && -f "${NO_SITE_42}" &&
   ! -e "${RUN_DIR}" ]] || {
    echo "Pinned inputs are unavailable or output directory exists." >&2; exit 2;
}
printf '%s  %s\n' \
    '7bf570becb2fc2dcf3878d20d7bb8ed276dd7ddc8658c23b664a0a39b8388d00' "${LOCK}" \
    'f3fbb6dddf346fd0086d693f783ec476ec802eb56586ed3225a2eda82f72551b' "$(dirname "${LOCK}")/model_manifest.csv" \
    '64299d01e8f41fb6ef03cdf7ec051d3d4e5f041003b6b0fa75b09d439af79dce' "${PROTEOME}" \
    | sha256sum --check --status

export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HUB_OFFLINE=1
"${VENV_DIR}/bin/python" -m unittest discover \
    -s "${PROJECT_DIR}/tests" -p test_positional_plm_site_ablations.py -v
"${VENV_DIR}/bin/python" -m unittest discover \
    -s "${PROJECT_DIR}/tests" -p test_positional_plm_site_ablations_run.py -v
"${VENV_DIR}/bin/python" -m unittest discover \
    -s "${PROJECT_DIR}/tests" -p test_positional_plm_site_skip.py -v
mkdir -p "${RUN_DIR}"
printf 'job_id=%s\nnode=%s\ncommit=%s\nseeds=42,123,777,2025,3407\nnew_runs=24\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" \
    > "${RUN_DIR}/job_metadata.txt"
"${VENV_DIR}/bin/python" -m pip freeze > "${RUN_DIR}/requirements.freeze.txt"
"${VENV_DIR}/bin/python" -u "${PROJECT_DIR}/scripts/run_clear_positional_plm_site_ablations.py" \
    --lock "${LOCK}" --proteome "${PROTEOME}" \
    --checkpoint-snapshot "${SNAPSHOT}" \
    --full-seed42-report "${FULL_42}" --full-other-root "${FULL_OTHER}" \
    --no-site-seed42-report "${NO_SITE_42}" \
    --output-root "${RUN_DIR}/results" --device cuda:0
