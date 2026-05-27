import os
import json
import random
import shutil


def main():
    random.seed(0)

    scores_json = "/mnt/localssd/Data-IAA/NextCam/metas/composition_score.json"
    images_dir = "/mnt/localssd/Data-IAA/NextCam/images_jpg"
    out_root = "/mnt/localssd/Data-IAA/NextCam/vis_comp_bins"

    with open(scores_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Normalize to mapping: filename -> score (float)
    scores = {}
    if isinstance(data, list):
        for item in data:
            if not isinstance(item, dict):
                continue
            fname = item.get("image")
            score_val = item.get("extracted_answer")
            if fname is None or score_val is None:
                continue
            try:
                scores[fname] = float(score_val)
            except Exception:
                continue
    elif isinstance(data, dict):
        for fname, score_val in data.items():
            try:
                scores[fname] = float(score_val)
            except Exception:
                continue

    # Define bins: [low, high)
    bins = [
        (1.0, 2.0),  # 76
        (2.0, 2.5),  # 1714, set 2.5 as the threshold for low-quality images
        (2.5, 3.5),  # 7665
        (3.5, 4.0),  # 767
        (4.0, 5.0 + 1e-8),  # 4, include 5.0
    ]
    bin_names = [
        "1-2",
        "2-2.5",
        "2.5-3.5",
        "3.5-4",
        "4-5",
    ]

    os.makedirs(out_root, exist_ok=True)
    for name in bin_names:
        os.makedirs(os.path.join(out_root, name), exist_ok=True)

    # Assign images to bins
    assignments = {name: [] for name in bin_names}
    for fname, s in scores.items():
        for (lo, hi), name in zip(bins, bin_names):
            if lo <= s < hi:
                assignments[name].append(fname)
                break

    # Report counts
    for name in bin_names:
        print(f"bin {name}: total {len(assignments[name])}")

    # Sample up to 40 and copy
    for name in bin_names:
        files = assignments[name]
        sample = files if len(files) <= 40 else random.sample(files, 40)
        print(f"bin {name}: sampled {len(sample)}")
        dst_dir = os.path.join(out_root, name)
        for img_name in sample:
            src = os.path.join(images_dir, img_name)
            if os.path.exists(src):
                dst = os.path.join(dst_dir, img_name)
                shutil.copy2(src, dst)


if __name__ == "__main__":
    main()
