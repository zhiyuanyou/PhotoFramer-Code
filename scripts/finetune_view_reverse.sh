export WANDB_MODE=disabled
export PYTHONPATH=your_absolute_experiment_path:$PYTHONPATH

# Fine-tuning
torchrun \
  --nnodes=1 \
  --node_rank=0 \
  --nproc_per_node=7 \
  --master_addr=localhost \
  --master_port=29500 \
  train/pretrain_unified_navit.py \
  --dataset_config_file ./data/configs/train_view_reverse.yaml \
  --model_path your_absolute_model_path/AR/BAGEL-7B-MoT \
  --layer_module Qwen2MoTDecoderLayer \
  --max_latent_size 64 \
  --resume_from your_absolute_model_path/AR/BAGEL-7B-MoT \
  --finetune_from_hf True \
  --auto_resume False \
  --resume_model_only True \
  --finetune_from_ema True \
  --log_every 1 \
  --save_first 10 \
  --save_every 500 \
  --save_limit 2 \
  --results_dir results/view_reverse_40k_best3_poor10 \
  --checkpoint_dir results/view_reverse_40k_best3_poor10/checkpoints \
  --lr 2e-5 \
  --num_worker 4 \
  --expected_num_tokens 10240 \
  --max_num_tokens 11520 \
  --max_num_tokens_per_sample 10240 \
  --num_shard 7 \
  --task_prompt sentence \
  --predict_reason True
