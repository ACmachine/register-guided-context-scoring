#!/bin/bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"/..
export PYTHONPATH="$PWD:$PWD/src${PYTHONPATH:+:$PYTHONPATH}"

exec bash ../evaluation/run_benchmarks.sh llava_onevision1_5_with_token_compression \
    Register-Guided-Scorer-LLaVA-OV-1.5-8B 8b \
    "attn_implementation=flash_attention_2,lambda_hidden_dim=256,num_registers=4,softmax_temperature=1.5,max_pixels=3240000"
