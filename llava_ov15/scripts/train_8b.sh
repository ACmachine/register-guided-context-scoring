#!/bin/bash
# Register-Guided Context Scoring Training Script for LLaVA-OneVision-1.5-8B
# Run from the llava_ov15/ directory.

MODEL_NAME=/path/to/LLaVA-OneVision-1.5-8B-Instruct  # Change to your model path

NUM_DEVICES=2
BATCH_PER_DEVICE=1
GLOBAL_BATCH_SIZE=256
GRAD_ACCUM_STEPS=$((GLOBAL_BATCH_SIZE / (BATCH_PER_DEVICE * NUM_DEVICES)))

export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

# Merged ChartQA + COCO (10%) + OCR-VQA annotations, see datasets/merge_jsonl.py
training_data=/path/to/datasets/chartqa_coco10_ocrvqa.jsonl
image_folder=/path/to/datasets
output_dir=./output/Register-Guided-Scorer-LLaVA-OV-1.5-8B

# ========== Register-Guided Context Scoring Specific Arguments ==========
NUM_REGISTERS=4
LAMBDA_HIDDEN_DIM=256
REGISTER_INIT_SCALE=0.5
LAMBDA_INIT_SCALE=0.01
SOFTMAX_TEMPERATURE=1.5
REGISTER_LR_MULTIPLIER=1.0

CUDA_VISIBLE_DEVICES="0,1" torchrun --nproc_per_node=$NUM_DEVICES src/train/train_sft.py \
    --model_id $MODEL_NAME \
    --data_path $training_data \
    --image_folder $image_folder \
    --remove_unused_columns False \
    --freeze_vision_tower True \
    --freeze_llm True \
    --freeze_merger True \
    --freeze_scorer False \
    --bf16 True \
    --fp16 False \
    --disable_flash_attn2 False \
    --output_dir $output_dir \
    --num_train_epochs 1 \
    --budgets 0.2 \
    --reg_weight_start 0.1 \
    --reg_weight_end 2.0 \
    --num_registers $NUM_REGISTERS \
    --lambda_hidden_dim $LAMBDA_HIDDEN_DIM \
    --register_init_scale $REGISTER_INIT_SCALE \
    --lambda_init_scale $LAMBDA_INIT_SCALE \
    --softmax_temperature $SOFTMAX_TEMPERATURE \
    --register_lr_multiplier $REGISTER_LR_MULTIPLIER \
    --per_device_train_batch_size $BATCH_PER_DEVICE \
    --gradient_accumulation_steps $GRAD_ACCUM_STEPS \
    --image_min_pixels 784 \
    --image_max_pixels 50176 \
    --learning_rate 5e-5 \
    --weight_decay 0. \
    --warmup_ratio 0.03 \
    --lr_scheduler_type "cosine" \
    --logging_steps 1 \
    --tf32 True \
    --gradient_checkpointing True \
    --max_grad_norm 1.0 \
    --report_to none \
    --lazy_preprocess True \
    --save_strategy "steps" \
    --save_steps 1000 \
    --save_total_limit 1 \
    --dataloader_num_workers 4 \
    --seed 42 \
    --data_seed 42
