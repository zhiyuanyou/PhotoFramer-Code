#!/usr/bin/env python3
import json
from typing import Dict, Any, List


def replace_edit_with_orig(image_name: str) -> str:
    if image_name.endswith("_edit.jpg"):
        return image_name[:-9] + "_orig.jpg"
    return image_name


def process_entry(entry: Dict[str, Any]) -> Dict[str, Any]:
    pair: List[str] = entry["pair"]
    original_first_image: str = pair[0]
    replaced_first_image: str = replace_edit_with_orig(original_first_image)

    updated_entry: Dict[str, Any] = dict(entry)
    updated_entry["pair"] = [pair[0], replaced_first_image]
    return updated_entry


def transform_dataset(data: Dict[str, Any]) -> Dict[str, Any]:
    output: Dict[str, Any] = {}

    for top_key, group in data.items():
        new_group: Dict[str, Any] = {}
        for layout_key, entries in group.items():
            new_entries: List[Dict[str, Any]] = [
                process_entry(entry) for entry in entries
            ]
            new_group[layout_key] = new_entries

        output[top_key] = new_group

    return output


def main(source_path: str, output_path: str) -> None:
    with open(source_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    transformed = transform_dataset(data)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(transformed, f, ensure_ascii=False, indent=2)

    print(f"[OK] Wrote output to: {output_path}")


if __name__ == "__main__":
    SOURCE_JSON_PATH = "/mnt/localssd/Data-IAA/NextCam/results_reverse/checkpoint-0020000-ema/metas/train_viewchange_instruct_filter_vggt_4k.json"
    OUTPUT_JSON_PATH = "/mnt/localssd/Data-IAA/NextCam/results_reverse/checkpoint-0020000-ema/metas/train_viewchange_instruct_filter_vggt_ir_4k.json"
    main(SOURCE_JSON_PATH, OUTPUT_JSON_PATH)
