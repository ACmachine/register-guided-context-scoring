#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"

exec bash ./run_benchmarks.sh qwen2_5_vl_with_token_compression \
    Register-Guided-Scorer-Qwen2.5-VL-7B 7b \
    "attn_implementation=flash_attention_2,lambda_hidden_dim=256,num_registers=4,softmax_temperature=1.5"
