import argparse
import json
from contextlib import ExitStack
from pathlib import Path
import sys


def filter_multimodal_datasets(input_file, output_dir, target_datasets, output_filename_base="cambrian"):
    """Split Cambrian JSONL image annotations by dataset name."""
    target_datasets = [name.lower() for name in target_datasets]
    counts = dict.fromkeys(target_datasets, 0)
    output_dir = Path(output_dir)

    with open(input_file, encoding="utf-8") as source, ExitStack() as files:
        output_dir.mkdir(parents=True, exist_ok=True)
        outputs = {
            name: files.enter_context(
                (output_dir / f"{name}_{output_filename_base}.jsonl").open("w", encoding="utf-8")
            )
            for name in target_datasets
        }

        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError as error:
                print(f"Skipping malformed JSON on line {line_number} of {input_file}: {error.msg}", file=sys.stderr)
                continue

            if not isinstance(record, dict):
                continue
            image = record.get("image")
            image_paths = [image] if isinstance(image, str) else image
            if not isinstance(image_paths, list):
                continue

            for name in target_datasets:
                if any(isinstance(path, str) and name in path.lower() for path in image_paths):
                    item = {"id": record.get("id"), "image": image, "conversations": record.get("conversations")}
                    outputs[name].write(json.dumps(item, ensure_ascii=False) + "\n")
                    counts[name] += 1
                    break

    for name, count in counts.items():
        print(f"{name}: {count} records in {output_dir / f'{name}_{output_filename_base}.jsonl'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split Cambrian image annotations into per-dataset JSONL files.")
    parser.add_argument("--input", default="datasets/Cambrian737k.jsonl")
    parser.add_argument("--output-dir", default="datasets")
    args = parser.parse_args()
    filter_multimodal_datasets(args.input, args.output_dir, ["ocr_vqa", "chartqa", "textvqa", "coco"])
