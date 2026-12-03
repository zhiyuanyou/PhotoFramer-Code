import json
import os
from typing import List, Tuple
from shutil import copy2


def read_pairs(json_path: str) -> List[Tuple[str, str]]:
    with open(json_path, "r") as f:
        data = json.load(f)
    return [(pair[0], pair[1]) for pair in data]


def main():
    JSON_PATH = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/metas/pairs_filter_vggt_3k.json"
    OUT_DIR = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/vis_filtered"
    LIMIT = 200

    os.makedirs(OUT_DIR, exist_ok=True)

    pairs = read_pairs(JSON_PATH)
    if len(pairs) == 0:
        print("No pairs found in JSON.")
        return

    pairs = pairs[: LIMIT]

    skipped = 0
    saved_pairs = 0
    for idx, (edit_path, orig_path) in enumerate(pairs):
        if not os.path.exists(edit_path) or not os.path.exists(orig_path):
            skipped += 1
            print(f"[skip] missing: edit={os.path.exists(edit_path)} orig={os.path.exists(orig_path)} | {edit_path} | {orig_path}")
            continue
        edit_base = os.path.basename(edit_path)
        orig_base = os.path.basename(orig_path)
        out_edit = os.path.join(OUT_DIR, f"{idx:06d}_{edit_base}")
        out_orig = os.path.join(OUT_DIR, f"{idx:06d}_{orig_base}")
        copy2(edit_path, out_edit)
        copy2(orig_path, out_orig)
        saved_pairs += 1
        if saved_pairs % 20 == 0:
            print(f"[progress] saved {saved_pairs} pairs, skipped {skipped}")

    print(f"Done. Saved {saved_pairs} pairs, skipped {skipped}.")


if __name__ == "__main__":
    main()
