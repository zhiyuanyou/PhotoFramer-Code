#!/usr/bin/env python3
import json
import os
from typing import Dict, Tuple, Optional
from PIL import Image


deqa_score_json = "/mnt/localssd/Data-IAA/NextCam/metas/deqa_score.json"
size_score_json = "/mnt/localssd/Data-IAA/NextCam/metas/size_score.json"
comp_score_json = "/mnt/localssd/Data-IAA/NextCam/metas/composition_score.json"
output_dir = "/mnt/localssd/Data-IAA/NextCam/metas"
images_dir = "/mnt/localssd/Data-IAA/NextCam/images_jpg"
deqa_threshold = 3.5
size_threshold = 200.0  # KB
comp_threshold = 2.5


def get_image_ratio_category(width: int, height: int) -> Tuple[Optional[str], float]:
    """
    Determine the image ratio category based on width and height.

    Categories:
    - "1x1" (ratio = 1.0)
    - "7x6_h>w", "7x6_h<w" (ratio = 6/7 ≈ 0.857, 7/6 ≈ 1.167)
    - "4x3_h>w", "4x3_h<w" (ratio = 3/4 = 0.75, 4/3 ≈ 1.333)
    - "3x2_h>w", "3x2_h<w" (ratio = 2/3 ≈ 0.667, 3/2 = 1.5)
    - "16x9_h>w", "16x9_h<w" (ratio = 9/16 = 0.5625, 16/9 ≈ 1.778)
    - "2x1_h>w", "2x1_h<w" (ratio = 1/2 = 0.5, 2/1 = 2.0)
    """

    ratio = width / height

    ratio_categories: Dict[str, float] = {
        "1x1": 1.0,
        "7x6_h<w": 7 / 6,
        "7x6_h>w": 6 / 7,
        "4x3_h<w": 4 / 3,
        "4x3_h>w": 3 / 4,
        "3x2_h<w": 3 / 2,
        "3x2_h>w": 2 / 3,
        "16x9_h<w": 16 / 9,
        "16x9_h>w": 9 / 16,
        "2x1_h<w": 2 / 1,
        "2x1_h>w": 1 / 2,
    }

    if ratio < 0.45 or ratio > 2.2:
        print(f"Outlier: {width}x{height} (ratio = {ratio})")
        return None, ratio

    min_diff = float("inf")
    best_category: Optional[str] = None
    for category, target_ratio in ratio_categories.items():
        diff = abs(ratio - target_ratio)
        if diff < min_diff:
            min_diff = diff
            best_category = category

    return best_category, ratio


def main() -> None:
    # Load deqa (filename -> score)
    with open(deqa_score_json, "r", encoding="utf-8") as f:
        deqa_scores = json.load(f)

    # Load size (filename -> KB)
    with open(size_score_json, "r", encoding="utf-8") as f:
        size_scores = json.load(f)

    # Load composition (list of {image, extracted_answer}) -> mapping
    with open(comp_score_json, "r", encoding="utf-8") as f:
        comp_data = json.load(f)
    comp_scores = {}
    for item in comp_data:
        name = item.get("image")
        val = item.get("extracted_answer")
        if name is not None and val is not None:
            comp_scores[name] = float(val)

    assert sorted(deqa_scores.keys()) == sorted(size_scores.keys()) == sorted(comp_scores.keys())

    # Filter filenames whose deqa > threshold and meet size/comp thresholds
    selected = []
    for name in deqa_scores.keys():
        deqa_val = float(deqa_scores[name])
        size_val = float(size_scores[name])
        comp_val = float(comp_scores[name])
        if deqa_val is not None and deqa_val < deqa_threshold:
            continue
        if size_val is not None and size_val < size_threshold:
            continue
        if comp_val is not None and comp_val < comp_threshold:
            continue
        selected.append(name)
    selected.sort()

    count = len(selected)
    num_k = int(round(count / 1000.0))
    out_path = os.path.join(output_dir, f"test_dist_{num_k}k.json")

    results: Dict[str, Dict[str, list]] = {}
    skipped_outliers = 0

    for filename in selected:
        image_path = os.path.join(images_dir, filename)
        with Image.open(image_path) as img:
            width, height = img.size

        category, _ = get_image_ratio_category(width, height)
        if category is None:
            skipped_outliers += 1
            continue

        image_name_no_suffix = os.path.splitext(filename)[0]
        entry = {
            "pair": [filename, None],
            "text": None,
        }
        results[image_name_no_suffix] = {category: [entry]}

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print(f"selected: {count}")
    print(f"Outliers skipped (ratio outside [0.45, 2.2]): {skipped_outliers}")
    print(f"Output: {out_path}")


if __name__ == "__main__":
    main()
