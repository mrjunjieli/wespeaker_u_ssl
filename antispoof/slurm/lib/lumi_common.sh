#!/usr/bin/env bash
# Shared LUMI runtime helper for u_ssl_antispoof (your_slurm_account).
# Uses CSC PyTorch 2.7.0 ROCm 6.2.4 SIF with self-contained Slingshot CXI libfabric & RCCL.

lumi_init_env() {
  local job_tag="${1:-u_ssl}"
  export REPO_ROOT="${REPO_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
  export SLURM_ACCOUNT="${SLURM_ACCOUNT:-${SLURM_JOB_ACCOUNT:-your_slurm_account}}"
  export SIF_IMAGE="${SIF_IMAGE:-/appl/local/csc/soft/ai/images/pytorch_2.7.0_lumi_libfabric_replace_rccl.sif}"
  export PYTHON_BIN="${PYTHON_BIN:-/usr/bin/python3}"
  export SINGULARITY_BIND="${SINGULARITY_BIND:-/pfs,/scratch,/projappl,/project,/flash,/appl,/users}"

  if [[ ! -f "${SIF_IMAGE}" ]]; then
    echo "[lumi_common] ERROR: SIF_IMAGE not found: ${SIF_IMAGE}" >&2
    return 2
  fi

  export PYTHONPATH="${REPO_ROOT}/..:${REPO_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}"
  export HF_HOME="${HF_HOME:-${SCRATCH:-/tmp}/hf_cache}"
  export HF_HUB_OFFLINE=1
  export TRANSFORMERS_OFFLINE=1
  export TOKENIZERS_PARALLELISM=false

  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

  # ROCm / RCCL / Slingshot CXI settings for LUMI-G
  export MPICH_GPU_SUPPORT_ENABLED=1
  export NCCL_SOCKET_IFNAME="${NCCL_SOCKET_IFNAME:-hsn0,hsn1,hsn2,hsn3}"
  export NCCL_NET_GDR_LEVEL="${NCCL_NET_GDR_LEVEL:-PHB}"
  export NCCL_ENABLE_DMABUF_SUPPORT=1
  export RCCL_MSCCL_ENABLE=0
  export RCCL_DEBUG="${RCCL_DEBUG:-0}"
  export TORCH_NCCL_HIGH_PRIORITY=1
  export CXI_FORK_SAFE=1
  export CXI_FORK_SAFE_HP=1
  export FI_CXI_DISABLE_CQ_HUGETLB=1
  export FI_CXI_DEFAULT_CQ_SIZE=131072
  export FI_MR_CACHE_MONITOR=userfaultfd
  export PYTORCH_HIP_ALLOC_CONF="${PYTORCH_HIP_ALLOC_CONF:-max_split_size_mb:512}"
  export MIOPEN_FIND_MODE="${MIOPEN_FIND_MODE:-2}"

  export TMPDIR=/tmp
  local tmp_base="${SLURM_TMPDIR:-/tmp}"
  local job_id="${SLURM_JOB_ID:-local_$$}"
  export JOB_LOCAL_ROOT="${tmp_base}/${job_tag}_${job_id}"
  mkdir -p "${JOB_LOCAL_ROOT}/home/.cache" "${JOB_LOCAL_ROOT}/triton" "${JOB_LOCAL_ROOT}/xdg_cache" "${JOB_LOCAL_ROOT}/miopen"
  export HOME="${JOB_LOCAL_ROOT}/home"
  export XDG_CACHE_HOME="${JOB_LOCAL_ROOT}/xdg_cache"
  export TRITON_CACHE_DIR="${JOB_LOCAL_ROOT}/triton"

  export PERSISTENT_COMPILE_CACHE="${PERSISTENT_COMPILE_CACHE:-1}"
  export PERSISTENT_COMPILE_CACHE_ROOT="${PERSISTENT_COMPILE_CACHE_ROOT:-${SCRATCH:-/tmp}/.cache/u_ssl_compile}"
  if [[ "${PERSISTENT_COMPILE_CACHE}" == "1" ]]; then
    mkdir -p "${PERSISTENT_COMPILE_CACHE_ROOT}"
    export TORCHINDUCTOR_FX_GRAPH_CACHE="${TORCHINDUCTOR_FX_GRAPH_CACHE:-1}"
  fi
}

lumi_init_dist_master() {
  export NNODES="${NNODES:-${SLURM_NNODES:-1}}"
  export SRUN_CPUS_PER_TASK="${SRUN_CPUS_PER_TASK:-${SLURM_CPUS_PER_TASK:-56}}"
  local slurm_gpus_raw="${SLURM_GPUS_ON_NODE:-}"
  local slurm_gpus_num=""
  if [[ "${slurm_gpus_raw}" =~ ^[0-9]+$ ]]; then
    slurm_gpus_num="${slurm_gpus_raw}"
  elif [[ "${slurm_gpus_raw}" =~ :([0-9]+)$ ]]; then
    slurm_gpus_num="${BASH_REMATCH[1]}"
  fi
  export NPROC_PER_NODE="${NPROC_PER_NODE:-${slurm_gpus_num:-8}}"

  local jid_num="${SLURM_JOB_ID:-0}"
  jid_num="${jid_num%%[^0-9]*}"
  jid_num="${jid_num:-0}"
  export MASTER_PORT="${MASTER_PORT:-$((29500 + (10#${jid_num} % 10000)))}"

  if [[ -z "${MASTER_ADDR:-}" ]]; then
    if [[ -n "${SLURM_JOB_NODELIST:-}" ]] && command -v scontrol >/dev/null 2>&1; then
      MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST}" | head -n 1)"
    else
      MASTER_ADDR="127.0.0.1"
    fi
  fi
  export MASTER_ADDR

  unset RANK LOCAL_RANK WORLD_SIZE
  if [[ "${NPROC_PER_NODE}" -eq 8 ]]; then
    unset ROCR_VISIBLE_DEVICES HIP_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES
  fi
}
