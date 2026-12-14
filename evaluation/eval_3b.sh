#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

method=${EVAL_METHOD:-register_guided}
model_name=Qwen2.5-VL-3B
model_args=attn_implementation=flash_attention_2
if [[ $method == register_guided ]]; then
    model_name=Register-Guided-Scorer-Qwen2.5-VL-3B
    model_args+=",lambda_hidden_dim=128,num_registers=4,softmax_temperature=1.0"
fi

exec bash ./run_benchmarks.sh qwen2_5_vl_with_token_compression "$model_name" 3b "$model_args" "$method"
