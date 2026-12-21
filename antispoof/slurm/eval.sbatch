#!/bin/bash
# Parameterized LUMI-G evaluation launcher for u_ssl_antispoof.
# Usage:
#   CKPT=exp/triad_s2_ft/models/avg_model.pt SUITE=df_arena14 OUT_JSON=outputs/eval_df14.json sbatch slurm/eval.sbatch

#SBATCH -J ussl-eval
#SBATCH -p dev-g
#SBATCH --account=${SLURM_ACCOUNT:-your_slurm_account}
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=logs/eval_%x_%A.out
#SBATCH --error=logs/eval_%x_%A.err

set -eo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${REPO_ROOT}/slurm/lib/lumi_common.sh"

lumi_init_env "ussl_eval"
lumi_init_dist_master

cd "${REPO_ROOT}"
mkdir -p logs outputs

if [[ -z "${CKPT:-}" ]]; then
  echo "[eval] ERROR: CKPT is required" >&2
  exit 2
fi

ARGS=(--ckpt "${CKPT}" --suite "${SUITE:-df_arena14}")
if [[ -n "${SPLITS:-}" ]]; then
  # shellcheck disable=SC2206
  SPLITS_ARR=(${SPLITS})
  ARGS+=(--splits "${SPLITS_ARR[@]}")
fi
if [[ -n "${CALIBRATOR:-}" ]]; then ARGS+=(--calibrator "${CALIBRATOR}"); fi
if [[ -n "${BATCH_SIZE_4S:-}" ]]; then ARGS+=(--batch-size-4s "${BATCH_SIZE_4S}"); fi
if [[ -n "${NUM_WORKERS:-}" ]]; then ARGS+=(--num-workers "${NUM_WORKERS}"); fi
if [[ -n "${FIXED_BUCKETS:-}" ]]; then ARGS+=(--fixed-buckets "${FIXED_BUCKETS}"); fi
if [[ "${COMPILE_EVAL:-0}" == "1" || "${COMPILE_EVAL:-}" == "true" || "${COMPILE_EVAL:-}" == "TRUE" ]]; then
  ARGS+=(--compile)
fi
if [[ -n "${COMPILE_MODE:-}" ]]; then ARGS+=(--compile-mode "${COMPILE_MODE}"); fi
if [[ "${BF16_WEIGHTS:-0}" == "1" || "${BF16_WEIGHTS:-}" == "true" || "${BF16_WEIGHTS:-}" == "TRUE" ]]; then
  ARGS+=(--bf16-weights)
fi
if [[ -n "${EVAL_CACHE_ROOT:-}" ]]; then
  export EVAL_CACHE_ROOT
  ARGS+=(--eval-cache-root "${EVAL_CACHE_ROOT}")
fi
if [[ -n "${LIMIT:-}" ]]; then ARGS+=(--limit "${LIMIT}"); fi
if [[ -n "${OUT_JSON:-}" ]]; then ARGS+=(--out-json "${OUT_JSON}"); fi
if [[ -n "${EXTRA_ARGS:-}" ]]; then
  # shellcheck disable=SC2206
  EXTRA_ARR=(${EXTRA_ARGS})
  ARGS+=("${EXTRA_ARR[@]}")
fi

export PERSISTENT_COMPILE_CACHE PERSISTENT_COMPILE_CACHE_ROOT
CMD_STR="$(printf '%q ' "${ARGS[@]}")"
export CMD_STR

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
    scripts/eval.py '"${CMD_STR}"'
'
