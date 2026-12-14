#!/bin/bash
set -euo pipefail

model=$1
model_name=$2
size=$3
scorer_args=$4
method=${5:-register_guided}
if [[ ! $method =~ ^[a-z0-9_+]+$ ]]; then
    printf 'Invalid evaluation method %s\n' "$method" >&2
    exit 2
fi
model_path=${MODEL_PATH:?Set MODEL_PATH to a checkpoint directory or model ID}
root_dir=${RESULTS_DIR:-./results}
num_processes=${NUM_PROCESSES:-2}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export EVAL_TIME=${EVAL_TIME:-False}

tasks=(pope mme ocrbench docvqa_val textvqa_val ai2d_no_mask mmmu_val scienceqa_img)
budgets=(0.2 0.1 0.05)
if [[ -n ${EVAL_TASKS:-} ]]; then
    read -r -a tasks <<< "$EVAL_TASKS"
fi
if [[ -n ${EVAL_BUDGETS:-} ]]; then
    read -r -a budgets <<< "$EVAL_BUDGETS"
fi
if [[ $method == full ]]; then
    budgets=(1.0)
fi

for task in "${tasks[@]}"; do
    for budget in "${budgets[@]}"; do
        output_path="$root_dir/$task/$budget/${model_name}_${method}_${budget}_${size}"
        if [[ -f "$output_path/.complete" ]]; then
            printf 'Skipping completed run %s\n' "$output_path"
            continue
        fi

        mkdir -p "$output_path"
        model_args="pretrained=$model_path,method=$method,budgets=$budget,$scorer_args${EXTRA_MODEL_ARGS:+,$EXTRA_MODEL_ARGS}"
        python3 -m accelerate.commands.launch \
            --main_process_port="${MAIN_PROCESS_PORT:-28170}" \
            --mixed_precision=bf16 --num_processes="$num_processes" \
            -m lmms_eval --model "$model" --batch_size 1 --log_samples \
            --tasks "$task" --output_path "$output_path" \
            --log_samples_suffix "$task" --model_args "$model_args" \
            2>&1 | tee "$output_path/log_time.log"
        touch "$output_path/.complete"
    done
done
