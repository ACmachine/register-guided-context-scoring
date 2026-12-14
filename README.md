# Register-Guided Context Scoring

Official code for **Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs** (AAAI 2027).

## Method

A lightweight scorer on top of the frozen vision encoder predicts per-token importance with content-independent register anchors and per-token adaptive gating:

```
s_i = ℓ_i × (1 + Σ_m λ_{i,m} · softmax_m(g_{i,m} / τ))
```

Here `ℓ_i` is the mean attention logit from visual token `i` to all visual tokens, `g_{i,m}` is its attention logit to register `m`, and `λ_{i,m}` comes from a per-token gating MLP. For budget `b` and `N` visual tokens, the evaluation code keeps the top `max(1, floor(bN))` tokens in their original order.

Default paper setting: `M=4` registers, `τ=1.5`, training budget `0.2`.

## Repository Layout

```
training/                 # Scorer training on Qwen2.5-VL
  compression_method/     # Scorer + training forward
  qwenvl/                 # Data loaders and trainer entry
  scripts/train_7b.sh     # Qwen2.5-VL-7B
  scripts/train_3b.sh     # Qwen2.5-VL-3B
evaluation/               # Qwen2.5-VL inference wrapper + eval scripts
  token_compression/      # Scorer, generation model, and Qwen comparison methods
  qwen25vl/               # Vendored Qwen2.5-VL modeling (Apache-2.0 / Qwen Team)
  eval_7b.sh / eval_3b.sh
llava_ov15/               # LLaVA-OneVision-1.5-8B training and evaluation
  compression_method/     # Register-guided scorer + patched forwards
  llavaonevision1_5/      # Vendored LLaVA-OV-1.5 modeling
  scripts/train_8b.sh / eval_8b.sh
  lmms-eval/              # Drop-in LMMs-Eval model adapter
lmms-eval/                # Qwen2.5-VL LMMs-Eval adapter
datasets/                 # Dataset filtering / merging helpers
requirements.txt
requirements-llava.txt
```

## Environment

### Requirements

- Linux with an NVIDIA CUDA GPU
- Python `3.12`
- Git for installing LMMs-Eval
- PyTorch `2.6.0` and torchvision `0.21.0` with a CUDA build supported by your driver
- FlashAttention `2.7.4.post1` matched to PyTorch and CUDA. Building it from source requires the matching CUDA toolkit.
- Accelerate `1.9.0`, DeepSpeed `0.16.4`, and SentencePiece `0.2.0`
- LMMs-Eval pinned to the upstream commit that allows SentencePiece `0.2.0`. [LMMs-Eval commit `3d9ccbf`](https://github.com/EvolvingLMMs-Lab/lmms-eval/commit/3d9ccbf205206aeca9598a33d632e7f81c06cacf)
- Qwen2.5-VL uses Transformers `4.50.0` and [requirements.txt](requirements.txt).
- LLaVA-OneVision-1.5 uses Transformers `4.53.1` and [requirements-llava.txt](requirements-llava.txt).

### Installation

Use a separate environment for each model family. This example installs PyTorch for CUDA 12.6. The editable LMMs-Eval install keeps its task definitions in the environment's `src` directory.

```bash
conda create -n rgcs python=3.12 -y
conda activate rgcs
python -m pip install torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install --src "$CONDA_PREFIX/src" -r requirements.txt  # Use requirements-llava.txt for LLaVA-OneVision-1.5
python -m pip install packaging ninja
python -m pip install flash-attn==2.7.4.post1 --no-build-isolation
```

## Data

Download the training annotations and images from [Cambrian-10M on Hugging Face](https://huggingface.co/datasets/nyu-visionx/Cambrian-10M).

| Data | Download |
| --- | --- |
| Cambrian-737K annotations | [Cambrian737k.jsonl](https://huggingface.co/datasets/nyu-visionx/Cambrian-10M/resolve/main/jsons/Cambrian737k.jsonl) |
| ChartQA images | [chartqa.tar.gz](https://huggingface.co/datasets/nyu-visionx/Cambrian-10M/resolve/main/chartqa.tar.gz) |
| COCO images | [coco.tar.gz](https://huggingface.co/datasets/nyu-visionx/Cambrian-10M/resolve/main/coco.tar.gz) |
| OCR-VQA images | [ocr_vqa.tar.gz](https://huggingface.co/datasets/nyu-visionx/Cambrian-10M/resolve/main/ocr_vqa.tar.gz) |

Extract the three image archives into a common directory, preserving the relative image paths in the annotations.

- **Qwen2.5-VL** uses `datasets/filter_json.py` to split the Cambrian-737K annotations. Set the annotation and image paths in `training/qwenvl/data/__init__.py`. The training scripts sample 10% of the COCO annotations.
- **LLaVA-OV-1.5** uses `datasets/merge_jsonl.py` to combine the three annotation files. The `%10` suffix samples 10% of COCO. Set `training_data` and `image_folder` in `llava_ov15/scripts/train_8b.sh` to use the merged file and image directory.

```bash
python datasets/filter_json.py --input /path/to/Cambrian737k.jsonl --output-dir /path/to/annotations
python datasets/merge_jsonl.py \
    --inputs /path/to/annotations/chartqa_cambrian.jsonl \
             /path/to/annotations/coco_cambrian.jsonl%10 \
             /path/to/annotations/ocr_vqa_cambrian.jsonl \
    --output /path/to/annotations/chartqa_coco10_ocrvqa.jsonl
```

## Training

### Qwen2.5-VL (7B / 3B)

```bash
cd training
# Edit the script: set llm=/path/to/Qwen2.5-VL-7B-Instruct (or the 3B model)
bash scripts/train_7b.sh   # Qwen2.5-VL-7B
bash scripts/train_3b.sh   # Qwen2.5-VL-3B
```

The model size is selected from the model path, which must contain `7b` or `3b`.

| Argument | 7B | 3B |
|---|---|---|
| `num_registers` | 4 | 4 |
| `lambda_hidden_dim` | 256 | 128 |
| `softmax_temperature` | 1.5 | 1.0 |
| `budget` | 0.2 | 0.2 |
| `learning_rate` | 5e-5 | 5e-5 |
| `reg_weight_start` / `reg_weight_end` | 0.1 → 2.0 | 0.1 → 2.0 |
| global batch | 256 (2 GPUs × 8 × accum 16) | 64 (1 GPU × 4 × accum 16) |
| `seed` / `data_seed` | 42 | 42 |

### LLaVA-OneVision-1.5-8B

```bash
cd llava_ov15
# Edit scripts/train_8b.sh: set MODEL_NAME, training_data, image_folder
bash scripts/train_8b.sh
```

| Argument | 8B |
|---|---|
| `num_registers` | 4 |
| `lambda_hidden_dim` | 256 |
| `softmax_temperature` | 1.5 |
| `budget` | 0.2 |
| `learning_rate` | 5e-5 |
| `reg_weight_start` / `reg_weight_end` | 0.1 → 2.0 |
| global batch | 256 (2 GPUs × 1 × accum 128) |
| `seed` / `data_seed` | 42 |

Only the scorer (including registers and the gating MLP) is trainable; the vision encoder and LLM stay frozen. Each Qwen run saves the random register initialization to `register_initial.pt` in the output directory. Add `--freeze_registers True` (Qwen) to train the frozen-register control.

## Evaluation

### ScienceQA scoring patch

Apply the patch once per LMMs-Eval checkout before running either evaluation. It fixes scoring for responses such as `A. ...` and keeps the pinned MMMU evaluator in use. Run this command from the repository root. [Upstream ScienceQA fix](https://github.com/EvolvingLMMs-Lab/lmms-eval/pull/723)

```bash
git -C "$CONDA_PREFIX/src/lmms-eval" apply "$PWD/lmms-eval/scienceqa-scoring.patch"
```

Use a fresh `RESULTS_DIR` when rerunning ScienceQA so completed runs with the old scorer are evaluated again.

### Qwen2.5-VL

Copy `lmms-eval/qwen2_5_vl_with_token_compression.py` to `lmms_eval/models/` in the LMMs-Eval checkout at `$CONDA_PREFIX/src/lmms-eval`. Add `"qwen2_5_vl_with_token_compression": "Qwen2_5_VL_with_token_compression"` to `AVAILABLE_MODELS` in `lmms_eval/models/__init__.py`. Run from the repository root.

```bash
MODEL_PATH=/path/to/7b-checkpoint bash evaluation/eval_7b.sh
MODEL_PATH=/path/to/3b-checkpoint bash evaluation/eval_3b.sh
```

#### Qwen2.5-VL comparison methods

Select a method with `EVAL_METHOD`. Use a base model ID or directory for training-free methods, and a method-specific checkpoint for VisionSelector or Dynamic-LLaVA. The provided sweeps use one example per batch and default to FlashAttention 2.

| Source | `EVAL_METHOD` |
| --- | --- |
| Included | `register_guided`, `full`, `apet`, `prunesid`, `random`, `visionzip_official` |
| VisionSelector upstream source | `fastv`, `dart`, `divprune`, `prumerge+`, `visionzip`, `selector`, `dynamic` |
| Qwen port from your local research sources | `gots`, `zoo_prune` |

```bash
EVAL_METHOD=apet MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct EVAL_TASKS=pope EVAL_BUDGETS=0.05 \
    bash evaluation/eval_7b.sh
```

For the upstream methods, clone VisionSelector and set `RGCS_BASELINE_SOURCE` to the directory containing its compression modules. The same setting accepts a local `token_compression` directory with compatible modules. [VisionSelector evaluation source](https://github.com/JulietChoo/VisionSelector/tree/0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1/qwen-evaluation/token_compression)

```bash
git clone https://github.com/JulietChoo/VisionSelector.git ../VisionSelector
git -C ../VisionSelector checkout 0336cd58ddc29c443c7ad8d2f45f2911b37ab0e1
RGCS_BASELINE_SOURCE="$PWD/../VisionSelector/qwen-evaluation/token_compression" \
    EVAL_METHOD=fastv MODEL_PATH=Qwen/Qwen2.5-VL-7B-Instruct bash evaluation/eval_7b.sh
```

`full` evaluates the uncompressed model once per benchmark. `visionzip_official` uses the official Qwen VisionZip port, while `visionzip` uses the implementation supplied by VisionSelector. PruneSiD retains at least 16 tokens when the visual sequence is long enough. ApET defaults to a second-stage retention ratio of `1/3` and derives the first-stage ratio from the requested budget. Override the ratios with `EXTRA_MODEL_ARGS` when reproducing a specific setting.

The paper cites VisionSelector for the 10% and 20% results of prior training-free methods and for Dynamic-LLaVA. The scripts here run fresh evaluations. The external FastV port expects a single contiguous span of visual tokens.

### LLaVA-OneVision-1.5-8B

Copy `llava_ov15/lmms-eval/llava_onevision1_5_with_token_compression.py` to `lmms_eval/models/` in the LMMs-Eval checkout at `$CONDA_PREFIX/src/lmms-eval`. Add `"llava_onevision1_5_with_token_compression": "Llava_OneVision1_5_with_token_compression"` to `AVAILABLE_MODELS`. Run from the repository root.

```bash
MODEL_PATH=/path/to/8b-checkpoint bash llava_ov15/scripts/eval_8b.sh
```

By default, the scripts use `register_guided` with budgets `0.05`, `0.1`, and `0.2`. For `register_guided`, they pass `num_registers=4` and match the training values for `lambda_hidden_dim` and `softmax_temperature`. Use `EVAL_TASKS` and `EVAL_BUDGETS` to select space-separated subsets. On a single GPU, set `CUDA_VISIBLE_DEVICES=0 NUM_PROCESSES=1`. Logs and results go under `results/` by default. Successful runs get a `.complete` marker. Rerunning skips marked runs and retries failed ones.

Qwen evaluation also supports an adaptive budget based on the normalized entropy `H` of the softmax-normalized scores. The budget is `min_budget + (max_budget - min_budget) × H`.

```bash
MODEL_PATH=/path/to/7b-checkpoint RESULTS_DIR=./results-adaptive EVAL_BUDGETS=0.1 \
    EXTRA_MODEL_ARGS=adaptive_budget=True,min_budget=0.05,max_budget=0.1 bash evaluation/eval_7b.sh
```

The default sweep covers the eight image benchmarks in the main results table (POPE, MME, OCRBench, DocVQA, TextVQA, AI2D, MMMU, and ScienceQA). The paper also reports MVBench for video.

## Citation

```bibtex
@inproceedings{niu2027register,
  title     = {Register Tokens as Content-Independent References for Visual Token Compression in Multimodal LLMs},
  author    = {Niu, Nihao and Zhang, Jingyuan and Wu, Muyun and Yong, ZhiYe and Xu, Ke},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

The implementation builds on Qwen2.5-VL, Hugging Face Transformers, LLaVA-OneVision-1.5, and LMMs-Eval. See [third-party notices](THIRD_PARTY_NOTICES.md) for upstream sources and license copies.
