#!/usr/bin/env bash
#SBATCH --job-name=project-r2-conventional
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
DATA_PROJECT="${DATA_PROJECT:-$(dirname "${REPO_DIR}")/MM-Kla/experiment/pcbert_kla_clean}"
VENV_DIR="${VENV_DIR:-${REPO_DIR}/../.venv-hpc-cu118}"
PYTHON="${VENV_DIR}/bin/python"
EXPECTED_COMMIT="${EXPECTED_COMMIT:?A pushed commit is required}"
LOCK="${DATA_PROJECT}/outputs/clear_lactyl_locked/split_audit.json"
PROTEOME="${DATA_PROJECT}/downloaded-dataset/UP000005640_9606.fasta.gz"
ESM2="/share-home/sgp2_kli/.cache/huggingface/hub/models--facebook--esm2_t30_150M_UR50D/snapshots/a695f6045e2e32885fa60af20c13cb35398ce30c"
PROTBERT="/share-home/sgp2_kli/.cache/huggingface/hub/models--Rostlab--prot_bert/snapshots/7a894481acdc12202f0a415dd567f6cfdb698908"
ROOT="${DATA_PROJECT}/outputs/hpc_r2_conventional_baselines"

[[ "$(git -C "${REPO_DIR}" rev-parse HEAD)" == "${EXPECTED_COMMIT}" &&
   -z "$(git -C "${REPO_DIR}" status --porcelain --untracked-files=no)" &&
   -x "${PYTHON}" && -f "${VENV_DIR}/.ready" &&
   -f "${ESM2}/model.safetensors" && -f "${PROTBERT}/pytorch_model.bin" &&
   ! -f "${ROOT}/summary.json" ]] || exit 2
printf '%s  %s\n' \
    '7bf570becb2fc2dcf3878d20d7bb8ed276dd7ddc8658c23b664a0a39b8388d00' "${LOCK}" \
    'f3fbb6dddf346fd0086d693f783ec476ec802eb56586ed3225a2eda82f72551b' "$(dirname "${LOCK}")/model_manifest.csv" \
    '64299d01e8f41fb6ef03cdf7ec051d3d4e5f041003b6b0fa75b09d439af79dce' "${PROTEOME}" \
    | sha256sum --check --status
export HF_HUB_OFFLINE=1
export PYTHONPATH="${PROJECT_DIR}/src:${PROJECT_DIR}/scripts${PYTHONPATH:+:${PYTHONPATH}}"
mkdir -p "${ROOT}"
printf 'job=%s\nnode=%s\ncommit=%s\nlock=%s\n' \
    "${SLURM_JOB_ID}" "${SLURMD_NODENAME}" "${EXPECTED_COMMIT}" "${LOCK}" \
    > "${ROOT}/job_metadata.txt"
"${PYTHON}" -m pip freeze > "${ROOT}/requirements.freeze.txt"
nvidia-smi
"${PYTHON}" -m unittest discover \
    -s "${PROJECT_DIR}/tests" -p test_clear_conventional_baselines.py -v
"${PYTHON}" -u "${PROJECT_DIR}/scripts/run_clear_conventional_baselines.py" \
    --lock "${LOCK}" --proteome "${PROTEOME}" \
    --esm2-snapshot "${ESM2}" --protbert-snapshot "${PROTBERT}" \
    --output-root "${ROOT}" --device cuda:0 --batch-size 16
