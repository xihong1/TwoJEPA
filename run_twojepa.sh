#!/usr/bin/env bash
# TwoJEPA: frozen ThinkJEPA top predictor + trainable bottom inverse-dynamics
# JEPA head.  Downstream-head-only training on the EgoDex causal cache.
#
# Phase 1 (epochs < TWOJEPA_STAGE1_EPOCHS): adjacent transitions inside the
#   observed 32-frame window, guided by ground-truth next frames.
# Phase 2: free-running bottom rollout over the TOP-predicted future 32
#   latents; residual actions accumulated onto the last observed pose.
set -euo pipefail

BUNDLE="${BUNDLE:-/mnt/d/syl/ThinkJEPA_data/thinkjepa_iso}"
PROJECT="${PROJECT:-/mnt/d/syl/twojepa}"
RUN_ROOT="${RUN_ROOT:-${PROJECT}/runs/twojepa_4gpu_b0b1b2b7_seed42}"
PYBIN="${PYBIN:-/mnt/d/my_conda/envs/thinkjepa/bin/python}"
# Frozen top ThinkJEPA predictor (best EgoDex run: ADE 0.066 @ epoch 161).
INIT_PREDICTOR_FROM="${INIT_PREDICTOR_FROM:-/mnt/d/syl/thinkjepa_work/runs/thinkjepa_4gpu_b4ga4_seed42/ckpt_best.pt}"

unset NCCL_NET_PLUGIN NCCL_NET_OFI_PROVIDER NCCL_PLUGIN_P2P
export NCCL_NET=Socket
export NCCL_IB_DISABLE=1
export NCCL_SOCKET_IFNAME=lo
export GLOO_SOCKET_IFNAME=lo
export NCCL_NVLS_ENABLE=0
export HF_HOME=/mnt/d/syl/thinkjepa_work/hf_home
export PYTORCH_ALLOC_CONF=expandable_segments:True

cd "${PROJECT}"
DATA_DIR="${BUNDLE}/supervision_hdf5" \
CACHE_DIR="${BUNDLE}/cache" \
TRAIN_MANIFEST="${BUNDLE}/manifests/portable_v1/train_cache.txt" \
VAL_MANIFEST="${BUNDLE}/manifests/portable_v1/test_cache.txt" \
SPLIT_META="${BUNDLE}/manifests/portable_v1/meta.json" \
OUT_DIR="${RUN_ROOT}" \
PYBIN="${PYBIN}" \
GPU_LIST="${GPU_LIST:-0,1,2,7}" \
NPROC_PER_NODE="${NPROC_PER_NODE:-4}" \
TRAIN_BATCH_SIZE="${TRAIN_BATCH_SIZE:-4}" \
TEST_BATCH_SIZE="${TEST_BATCH_SIZE:-4}" \
GRAD_ACCUM="${GRAD_ACCUM:-4}" \
NUM_WORKERS="${NUM_WORKERS:-4}" \
PREFETCH_FACTOR="${PREFETCH_FACTOR:-1}" \
EPOCHS="${EPOCHS:-40}" \
SEED="${SEED:-42}" \
CHECKPOINT_SELECTION="${CHECKPOINT_SELECTION:-best}" \
LR="${LR:-1e-3}" \
LAMBDA_TASK="${LAMBDA_TASK:-1.0}" \
LAMBDA_PRED="${LAMBDA_PRED:-0.0}" \
MAX_VISUAL_BATCHES="${MAX_VISUAL_BATCHES:-0}" \
NO_PRELOAD_CACHE_TO_MEMORY="${NO_PRELOAD_CACHE_TO_MEMORY:-1}" \
AUTO_RESUME="${AUTO_RESUME:-1}" \
DEBUG="${DEBUG:-0}" \
MAX_TRAIN_BATCHES="${MAX_TRAIN_BATCHES:-0}" \
MAX_EVAL_BATCHES="${MAX_EVAL_BATCHES:-0}" \
USE_FLOW_MATCHING=0 \
FREEZE_PREDICTOR=1 \
INIT_PREDICTOR_FROM="${INIT_PREDICTOR_FROM}" \
TWOJEPA=1 \
TWOJEPA_HIDDEN="${TWOJEPA_HIDDEN:-256}" \
TWOJEPA_ACTION_DIM="${TWOJEPA_ACTION_DIM:-32}" \
TWOJEPA_POSE_DIM="${TWOJEPA_POSE_DIM:-156}" \
TWOJEPA_DEPTH="${TWOJEPA_DEPTH:-4}" \
TWOJEPA_STAGE1_EPOCHS="${TWOJEPA_STAGE1_EPOCHS:-10}" \
TWOJEPA_FREE_RUNNING="${TWOJEPA_FREE_RUNNING:-1}" \
TWOJEPA_LAMBDA_HIDDEN="${TWOJEPA_LAMBDA_HIDDEN:-1.0}" \
TWOJEPA_LAMBDA_ACTION="${TWOJEPA_LAMBDA_ACTION:-1.0}" \
TWOJEPA_LAMBDA_TRAJ="${TWOJEPA_LAMBDA_TRAJ:-0.0}" \
TWOJEPA_CLIP="${TWOJEPA_CLIP:-1.0}" \
bash scripts/train.sh
