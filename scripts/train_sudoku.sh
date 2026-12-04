#!/usr/bin/env bash
# Train the 6M masked-diffusion Sudoku model on a single GPU, using the upstream HKUNLP trainer.
# Prereqs: clone HKUNLP/diffusion-vs-ar, download its data bundle, and build the env from
# ../requirements.txt. Point DIFFVSAR_ROOT at the clone. ~6 h (300 epochs) on a 12 GB RTX 4070 SUPER.
#
#   gdown 1b0OIlYL76rVVuNYIfIb-L_Ptdg6k_y0c   # -> data bundle; unzip into $DIFFVSAR_ROOT/data
#
set -e
: "${DIFFVSAR_ROOT:=$HOME/genai/diffusion-vs-ar}"
cd "$DIFFVSAR_ROOT"

export WANDB_DISABLED=true
export TOKENIZERS_PARALLELISM=false
# The trainer calls dist.init_process_group('nccl') unconditionally; give it a single-process group.
export RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=20097
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# batch 256 x accum 4 = effective 1024 (matches the paper); ~7.8 GB, fits 12 GB. Larger OOMs because
# the GPT-2 attention is eager (memory ~ batch x seq^2).
CUDA_VISIBLE_DEVICES=0 python src/train_bash.py \
    --stage mdm --overwrite_output_dir \
    --cache_dir ./cache \
    --model_name_or_path model_config_tiny \
    --do_train \
    --dataset sudoku_train \
    --finetuning_type full \
    --cutoff_len 164 \
    --output_dir output/sudoku/full \
    --overwrite_cache \
    --per_device_train_batch_size 256 \
    --gradient_accumulation_steps 4 \
    --lr_scheduler_type cosine --warmup_ratio 0.01 \
    --num_train_epochs 300 \
    --logging_steps 20 --save_strategy steps --save_steps 1000 --save_total_limit 4 \
    --learning_rate 1e-3 \
    --preprocessing_num_workers 8 --dataloader_num_workers 4 \
    --fp16 --remove_unused_columns False \
    --diffusion_steps 20 --save_safetensors False \
    --token_reweighting True --time_reweighting linear --topk_decoding True \
    --alpha 0.25 --gamma 1
