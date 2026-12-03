#!/usr/bin/env bash
set -euo pipefail

NUM_GPUS="${NUM_GPUS:-8}"
DATASET_CONFIG="${DATASET_CONFIG:-data/configs/train_shift_zoomin.yaml}"
MODEL_PATH="${MODEL_PATH:-ModelZoo/BAGEL-7B-MoT}"
RESUME_FROM="${RESUME_FROM:-$MODEL_PATH}"
RESULTS_DIR="${RESULTS_DIR:-results/shift_zoomin}"
CHECKPOINT_DIR="${CHECKPOINT_DIR:-$RESULTS_DIR/checkpoints}"
MASTER_PORT="${MASTER_PORT:-29500}"
LR="${LR:-2e-5}"
NUM_WORKERS="${NUM_WORKERS:-4}"

export WANDB_MODE="${WANDB_MODE:-disabled}"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Fine-tuning
torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node="$NUM_GPUS" \
  --master_addr=localhost \
  --master_port="$MASTER_PORT" \
  train/pretrain_unified_navit.py \
  --dataset_config_file "$DATASET_CONFIG" \
  --model_path "$MODEL_PATH" \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --resume_from "$RESUME_FROM" \
  --finetune_from_hf True \
  --auto_resume False \
  --resume_model_only True \
  --finetune_from_ema True \
  --log_every 1 \
  --save_first 10 \
  --save_every 500 \
  --save_limit 2 \
  --results_dir "$RESULTS_DIR" \
  --checkpoint_dir "$CHECKPOINT_DIR" \
  --lr "$LR" \
  --num_workers "$NUM_WORKERS" \
  --expected_num_tokens 10240 \
  --max_num_tokens 11520 \
  --max_num_tokens_per_sample 10240 \
  --num_replicate 1 \
  --num_shard "$NUM_GPUS" \
  --task_prompt sentence \
  --predict_reason True
