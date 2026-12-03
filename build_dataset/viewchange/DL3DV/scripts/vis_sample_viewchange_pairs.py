#!/usr/bin/env python3
import json
import os
import random
import shutil
import sys


# Configuration
INPUT_JSON = "your_absolute_dataset_path/DL3DV/metas/train_viewchange_instruct_14k.json"
BASE_IMAGE_DIR = "your_absolute_dataset_path/DL3DV/dl3dv_jpg"
OUTPUT_DIR = "/mnt/localssd/DL3DV_viewchange_sample_100"
SPLIT_KEY = "16x9_h<w"
SAMPLE_SIZE = 100
SEED = 42


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def load_meta(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def iter_all_entries(meta: dict):
    for scene_id, scene_val in meta.items():
        if not isinstance(scene_val, dict):
            continue
        if SPLIT_KEY not in scene_val:
            # skip scenes without the desired layout key
            for layout_key, items in scene_val.items():
                if isinstance(items, list):
                    for entry in items:
                        yield scene_id, layout_key, entry
            continue
        for entry in scene_val[SPLIT_KEY]:
            yield scene_id, SPLIT_KEY, entry


def build_abs_path(scene_id: str, layout_key: str, relative_path: str) -> str:
    # relative_path is already like: {scene_id}/images_4/frame_xxx.jpg
    # Build absolute path directly from dataset root
    return os.path.join(BASE_IMAGE_DIR, relative_path)


def extract_frame_stem(path: str) -> str:
    base = os.path.basename(path)
    stem, _ = os.path.splitext(base)
    return stem  # e.g., frame_00276


def main():
    if not os.path.isfile(INPUT_JSON):
        print(f"Input JSON not found: {INPUT_JSON}", file=sys.stderr)
        sys.exit(1)

    meta = load_meta(INPUT_JSON)
    entries = list(iter_all_entries(meta))
    if not entries:
        print("No entries found in meta", file=sys.stderr)
        sys.exit(1)

    rng = random.Random(SEED)
    rng.shuffle(entries)

    ensure_dir(OUTPUT_DIR)

    kept = 0
    seen_names = set()

    for scene_id, layout_key, entry in entries:
        if kept >= SAMPLE_SIZE:
            break
        pair = entry.get("pair")
        text = entry.get("text")
        if not (isinstance(pair, list) and len(pair) == 2 and isinstance(text, str)):
            continue

        rel_orig = pair[0]
        rel_edit = pair[1]

        abs_orig = build_abs_path(scene_id, layout_key, rel_orig)
        abs_edit = build_abs_path(scene_id, layout_key, rel_edit)

        if not (os.path.isfile(abs_orig) and os.path.isfile(abs_edit)):
            # Skip missing files
            continue

        # Use the edit frame stem as the common base so that *_orig, *_edit, *_reason share stem
        base_stem = f"{scene_id}_{layout_key}_{extract_frame_stem(rel_edit)}"
        if base_stem in seen_names:
            continue

        out_orig = os.path.join(OUTPUT_DIR, f"{base_stem}_orig.jpg")
        out_edit = os.path.join(OUTPUT_DIR, f"{base_stem}_edit.jpg")
        out_reason = os.path.join(OUTPUT_DIR, f"{base_stem}_reason.txt")

        try:
            shutil.copy2(abs_orig, out_orig)
            shutil.copy2(abs_edit, out_edit)
            with open(out_reason, "w", encoding="utf-8") as f:
                f.write(text if text is not None else "")
        except Exception as e:
            # Clean partial outputs on failure
            for p in (out_orig, out_edit, out_reason):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except Exception:
                    pass
            print(f"Warning: failed to export one entry ({scene_id} {layout_key}): {e}", file=sys.stderr)
            continue

        seen_names.add(base_stem)
        kept += 1

    print(
        "Done.\n"
        f"Input:  {INPUT_JSON}\n"
        f"Images: {BASE_IMAGE_DIR}\n"
        f"Output: {OUTPUT_DIR}\n"
        f"Sampled pairs: {kept}"
    )


if __name__ == "__main__":
    main()


