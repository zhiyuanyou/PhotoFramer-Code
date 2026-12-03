#!/usr/bin/env python3
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, Set


# select_index = 0  # 0: pair[0], 1: pair[1]
# INPUT_JSON_PATH = Path("your_absolute_dataset_path/CPCDataset/metas/test_shift_rotate_instruct_mergelqworst1_648.json")
# SELECT_DECODED_PATH = Path("your_absolute_dataset_path/CPCDataset/metas/select_shift_lq_decoded.txt")
select_index = 1
INPUT_JSON_PATH = Path("your_absolute_dataset_path/CPCDataset/metas/test_zoomin_instruct_664.json")
SELECT_DECODED_PATH = Path("your_absolute_dataset_path/CPCDataset/metas/select_zoomin_gt_decoded.txt")


def derive_output_path(input_json_path: Path, num: int) -> Path:
    # return input_json_path.with_name(f"test_shift_rotate_instruct_select_{num}.json")
    return input_json_path.with_name(f"test_zoomin_instruct_select_{num}.json")


def load_selected_lq_set(decoded_txt_path: Path) -> Set[str]:
    with decoded_txt_path.open("r", encoding="utf-8") as f:
        return {line.strip() for line in f if line.strip()}


def filter_json_by_select(input_json_path: Path, selected: Set[str], select_index: int) -> Dict[str, Any]:
    with input_json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    for top_key in list(data.keys()):
        groups = data[top_key]
        for size_key in list(groups.keys()):
            items = groups[size_key]
            filtered_items = [item for item in items if item["pair"][select_index] in selected]
            if filtered_items:
                groups[size_key] = filtered_items
            else:
                del groups[size_key]
        if not groups:
            del data[top_key]

    return data


def count_total_items(data: Dict[str, Any]) -> int:
    total = 0
    for groups in data.values():
        for items in groups.values():
            total += len(items)
    return total


def main() -> None:
    selected = load_selected_lq_set(SELECT_DECODED_PATH)
    filtered = filter_json_by_select(INPUT_JSON_PATH, selected, select_index)
    total = count_total_items(filtered)
    output_path = derive_output_path(INPUT_JSON_PATH, total)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump(filtered, f, ensure_ascii=False, indent=2)
    print(f"Wrote filtered JSON: {output_path}")


if __name__ == "__main__":
    main()
