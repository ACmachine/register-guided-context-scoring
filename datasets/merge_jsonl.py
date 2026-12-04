"""Merge per-dataset JSONL annotations into one file for the LLaVA-OneVision-1.5 trainer.

Each input may carry a sampling rate suffix, e.g. coco_cambrian.jsonl%10 keeps a random
10% of that file, matching the `coco%10` setting of the Qwen2.5-VL training scripts.

Example:
    python merge_jsonl.py \
        --inputs /path/to/datasets/chartqa_cambrian.jsonl \
                 /path/to/datasets/coco_cambrian.jsonl%10 \
                 /path/to/datasets/ocr_vqa_cambrian.jsonl \
        --output /path/to/datasets/chartqa_coco10_ocrvqa.jsonl
"""

import argparse
import random
import re


def parse_input(spec):
    match = re.search(r"%(\d+)$", spec)
    if match:
        return spec[: match.start()], int(match.group(1)) / 100.0
    return spec, 1.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    merged = []
    for spec in args.inputs:
        path, rate = parse_input(spec)
        with open(path, "r", encoding="utf-8") as f:
            lines = [line for line in f if line.strip()]
        if rate < 1.0:
            lines = rng.sample(lines, int(len(lines) * rate))
        print(f"{path}: {len(lines)} samples")
        merged.extend(lines)

    rng.shuffle(merged)
    with open(args.output, "w", encoding="utf-8") as f:
        for line in merged:
            f.write(line if line.endswith("\n") else line + "\n")
    print(f"wrote {len(merged)} samples to {args.output}")


if __name__ == "__main__":
    main()
