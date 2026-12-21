#!/bin/bash
# 1-node dev-g Stage 1 (frozen) + Stage 2 (joint FT + grad ckpt) smoke / VRAM / throughput benchmark.
# Runs full Triad (Detection + 50Hz Region + 238-class Source) on 8x MI250X GCDs with real
# your_slurm_account PCM v2 + triad_v1 data and cleans up temporary .pt checkpoints at the end.

#SBATCH -J ussl-smoke-s1s2
#SBATCH -p dev-g
#SBATCH --account=${SLURM_ACCOUNT:-your_slurm_account}
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=logs/smoke_s1s2_%A.out
#SBATCH --error=logs/smoke_s1s2_%A.err

set -eo pipefail

REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
source "${REPO_ROOT}/slurm/lib/lumi_common.sh"

lumi_init_env "ussl_smoke"
lumi_init_dist_master

cd "${REPO_ROOT}"
mkdir -p logs

SMOKE_ROOT="exp/smoke_s1s2_${SLURM_JOB_ID:-local}"
S1_DIR="${SMOKE_ROOT}/s1_frozen"
S2_DIR="${SMOKE_ROOT}/s2_ft"
export SMOKE_ROOT S1_DIR S2_DIR

echo "=== [1/2] Stage 1 (frozen 24L W2V-BERT + GaussianDiag + Triad) smoke on ${NPROC_PER_NODE} GPUs ==="
srun --nodes=1 --ntasks-per-node=1 --cpus-per-task="${SRUN_CPUS_PER_TASK}" --kill-on-bad-exit=1 bash -lc '
  set -eo pipefail
  cd "${REPO_ROOT}"
  mkdir -p "${JOB_LOCAL_ROOT}/home/.cache" "${JOB_LOCAL_ROOT}/triton" "${JOB_LOCAL_ROOT}/xdg_cache" "${JOB_LOCAL_ROOT}/miopen"
  singularity exec "${SIF_IMAGE}" "${PYTHON_BIN}" -u -m torch.distributed.run \
    --nnodes=1 \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank=0 \
    --master_addr="${MASTER_ADDR}" \
    --master_port="${MASTER_PORT}" \
    scripts/train.py \
      --config configs/triad_s1_frozen.yaml \
      --exp-dir "${S1_DIR}" \
      --smoke-steps 15 \
      -o train.num_epochs=1 \
      -o train.steps_per_epoch=20 \
      -o train.batch_size=32 \
      -o train.log_interval=5 \
      -o train.dev_max_batches=4 \
      -o data.num_workers=4
'

echo "=== [2/2] Stage 2 (joint FT 24L W2V-BERT + grad ckpt + Triad) smoke on ${NPROC_PER_NODE} GPUs ==="
srun --nodes=1 --ntasks-per-node=1 --cpus-per-task="${SRUN_CPUS_PER_TASK}" --kill-on-bad-exit=1 bash -lc '
  set -eo pipefail
  cd "${REPO_ROOT}"
  mkdir -p "${JOB_LOCAL_ROOT}/home/.cache" "${JOB_LOCAL_ROOT}/triton" "${JOB_LOCAL_ROOT}/xdg_cache" "${JOB_LOCAL_ROOT}/miopen"
  singularity exec "${SIF_IMAGE}" "${PYTHON_BIN}" -u -m torch.distributed.run \
    --nnodes=1 \
    --nproc_per_node="${NPROC_PER_NODE}" \
    --node_rank=0 \
    --master_addr="${MASTER_ADDR}" \
    --master_port="$((MASTER_PORT + 1))" \
    scripts/train.py \
      --config configs/triad_s2_ft.yaml \
      --exp-dir "${S2_DIR}" \
      --init-from "${S1_DIR}/models/avg_model.pt" \
      --smoke-steps 15 \
      -o train.num_epochs=1 \
      -o train.steps_per_epoch=40 \
      -o train.batch_size=16 \
      -o train.grad_accum_steps=1 \
      -o train.log_interval=5 \
      -o train.dev_max_batches=4 \
      -o data.num_workers=4
'

echo "=== Smoke summaries ==="
cat "${S1_DIR}/train_summary.json"
echo ""
cat "${S2_DIR}/train_summary.json"
echo ""

echo "=== Cleaning up temporary .pt checkpoints ==="
find "${SMOKE_ROOT}" -name "*.pt" -type f -delete
echo "Remaining files in ${SMOKE_ROOT}:"
find "${SMOKE_ROOT}" -maxdepth 3 -ls
