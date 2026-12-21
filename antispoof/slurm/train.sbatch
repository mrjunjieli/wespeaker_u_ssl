#!/bin/bash
# Parameterized LUMI-G training launcher for u_ssl_antispoof (dev-g / standard-g).
# Usage:
#   CONFIG=configs/triad_s1_frozen.yaml EXP_DIR=exp/triad_s1_frozen sbatch slurm/train.sbatch
#   CONFIG=configs/triad_s2_ft.yaml EXP_DIR=exp/triad_s2_ft INIT_FROM=exp/triad_s1_frozen/models/avg_model.pt sbatch -p standard-g --time=24:00:00 slurm/train.sbatch

#SBATCH -J ussl-train
#SBATCH -p dev-g
#SBATCH --account=${SLURM_ACCOUNT:-your_slurm_account}
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=logs/train_%x_%A.out
#SBATCH --error=logs/train_%x_%A.err

set -eo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${REPO_ROOT}/slurm/lib/lumi_common.sh"

lumi_init_env "ussl_train"
lumi_init_dist_master

cd "${REPO_ROOT}"
mkdir -p logs

if [[ -z "${CONFIG:-}" ]]; then
  echo "[train] ERROR: CONFIG is required, e.g. CONFIG=configs/triad_s1_frozen.yaml" >&2
  exit 2
fi

ARGS=(--config "${CONFIG}")
if [[ -n "${EXP_DIR:-}" ]]; then ARGS+=(--exp-dir "${EXP_DIR}"); fi
if [[ -n "${INIT_FROM:-}" ]]; then ARGS+=(--init-from "${INIT_FROM}"); fi
if [[ -n "${RESUME:-}" ]]; then ARGS+=(--resume "${RESUME}"); fi
if [[ -n "${SMOKE_STEPS:-}" ]]; then ARGS+=(--smoke-steps "${SMOKE_STEPS}"); fi
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_ARGS})
  ARGS+=("${EXTRA_ARR[@]}")
fi

CMD_STR="$(printf '%q ' "${ARGS[@]}")"
export CMD_STR
echo "[train] nnodes=${NNODES} nproc=${NPROC_PER_NODE} cpus=${SRUN_CPUS_PER_TASK} master=${MASTER_ADDR}:${MASTER_PORT} args=${CMD_STR}"

srun --nodes="${NNODES}" --ntasks-per-node=1 --cpus-per-task="${SRUN_CPUS_PER_TASK}" --kill-on-bad-exit=1 bash -lc '
  set -eo pipefail
  cd "${REPO_ROOT}"
  mkdir -p "${JOB_LOCAL_ROOT}/home/.cache" "${JOB_LOCAL_ROOT}/triton" "${JOB_LOCAL_ROOT}/xdg_cache" "${JOB_LOCAL_ROOT}/miopen"
  singularity exec "${SIF_IMAGE}" "${PYTHON_BIN}" -u -m torch.distributed.run \
    --nnodes="${NNODES}" \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank="${SLURM_NODEID}" \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    scripts/train.py '"${CMD_STR}"'
'
