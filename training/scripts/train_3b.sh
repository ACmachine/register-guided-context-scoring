#!/bin/bash
# Register-Guided Context Scoring Training Script for Qwen2.5-VL-3B
# Token-wise adaptive λ for fine-grained spatial control

# Distributed training configuration
export TORCH_DISTRIBUTED_RUN_TIMEOUT=3600
MASTER_ADDR=${MASTER_ADDR:-"127.0.0.1"}
MASTER_PORT=${MASTER_PORT:-$(shuf -i 20001-29999 -n 1)}
NNODES=${WORLD_SIZE:-1}
NPROC_PER_NODE=1

# DeepSpeed configuration
deepspeed=./scripts/zero2.json

# Model configuration
llm=/path/to/Qwen2.5-VL-3B-Instruct  # Change to your model path (must contain "3b")

# Training hyperparameters
lr=5e-5
batch_size=4
grad_accum_steps=16  # global batch = NPROC_PER_NODE x batch_size x grad_accum_steps = 64

# Training entry point (Register-Guided Context Scoring version)
entry_file=qwenvl/train/train.py

# Dataset configuration
datasets=chartqa,coco%10,ocr_vqa

# Output configuration
run_name="qwen25vl-register-guided-scorer-3b"
output_dir=./output/Register-Guided-Scorer-Qwen2.5-VL-3B

# ========== Register-Guided Context Scoring Specific Arguments ==========
num_registers=4              # Number of register tokens
register_init_scale=0.5      # Register initialization scale
lambda_hidden_dim=128        # Hidden dim for lambda predictor MLP (smaller for 3B)
lambda_init_scale=0.01       # Lambda predictor initialization scale (small for near-zero start)
softmax_temperature=1.0      # Temperature for register attention
diversity_weight=0           # Disabled
register_lr_multiplier=1.0   # Default LR (optimal configuration)

# Training arguments
args="
    --deepspeed ${deepspeed} \
    --model_name_or_path "${llm}" \
    --dataset_use ${datasets} \
    --data_flatten True \
    --tune_mm_vision False \
    --tune_mm_mlp False \
    --tune_mm_llm False \
    --tune_compressor True \
    --budget 0.2 \
    --num_registers ${num_registers} \
    --register_init_scale ${register_init_scale} \
    --lambda_hidden_dim ${lambda_hidden_dim} \
    --lambda_init_scale ${lambda_init_scale} \
    --softmax_temperature ${softmax_temperature} \
    --diversity_weight ${diversity_weight} \
    --register_lr_multiplier ${register_lr_multiplier} \
    --bf16 \
    --output_dir ${output_dir} \
    --num_train_epochs 1 \
    --reg_weight_start 0.1 \
    --reg_weight_end 2.0 \
    --per_device_train_batch_size ${batch_size} \
    --per_device_eval_batch_size $((batch_size*2)) \
    --gradient_accumulation_steps ${grad_accum_steps} \
    --max_pixels 50176 \
    --min_pixels 784 \
    --eval_strategy "no" \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --learning_rate ${lr} \
    --weight_decay 0 \
    --warmup_ratio 0.03 \
    --max_grad_norm 1 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --model_max_length 8192 \
    --gradient_checkpointing True \
    --dataloader_num_workers 4 \
    --run_name ${run_name} \
    --seed 42 \
    --data_seed 42 \
    --report_to none"

# Launch training
CUDA_VISIBLE_DEVICES="0" torchrun --nproc_per_node=${NPROC_PER_NODE} \
         --master_addr=${MASTER_ADDR} \
         --master_port=${MASTER_PORT} \
         ${entry_file} ${args}
