#!/usr/bin/env python3
import json
import os
import sys


INPUT_JSON = "your_absolute_dataset_path/DL3DV/metas/pairs_vggt_15k.json"
OUTPUT_JSON = "your_absolute_dataset_path/DL3DV/metas/pairs_vggt_15k_for_refine.json"


def unique_in_order(iterable):
    seen = set()
    result = []
    for item in iterable:
        if item not in seen:
            seen.add(item)
            result.append(item)
    return result


def transform_pairs_to_best_images(data):
    out = {}
    for scene_id, scene_val in data.items():
        layouts_out = {}
        for ratio, pairs_list in scene_val.items():
            goods = []
            for item in pairs_list:
                assert len(item) == 2
                goods.append(item[1])
            goods_unique = unique_in_order(goods)
            items_out = [{"pair": [g, None], "text": None} for g in goods_unique]
            layouts_out[ratio] = items_out
        if layouts_out:
            out[scene_id] = layouts_out
    return out


def main():
    if not os.path.isfile(INPUT_JSON):
        print(f"Input file not found: {INPUT_JSON}", file=sys.stderr)
        sys.exit(1)

    with open(INPUT_JSON, "r", encoding="utf-8") as f:
        data = json.load(f)

    transformed = transform_pairs_to_best_images(data)

    os.makedirs(os.path.dirname(OUTPUT_JSON) or ".", exist_ok=True)
    with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
        json.dump(transformed, f, ensure_ascii=False, indent=2)

    print(
        "Done.\n"
        f"Input:  {INPUT_JSON}\n"
        f"Output: {OUTPUT_JSON}\n"
        f"Scenes: {len(transformed)}"
    )


if __name__ == "__main__":
    main()
