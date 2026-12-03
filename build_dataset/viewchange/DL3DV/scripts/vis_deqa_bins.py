import os
import json
import random
import shutil


def main():
    random.seed(0)

    scores_json = "your_absolute_dataset_path/DL3DV/metas/deqa_score.json"
    images_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg"
    out_root = "your_absolute_dataset_path/DL3DV/vis_deqa_bins"

    with open(scores_json, "r", encoding="utf-8") as f:
        scores = json.load(f)

    # Define bins: [low, high)
    bins = [
        (1.0, 2.0),  # 0
        (2.0, 3.0),  # 7
        (3.0, 3.5),  # 77, set 3.5 as the threshold for low-quality images
        (3.5, 4.0),  # 506
        (4.0, 5.0 + 1e-8),  # 2867, include 5.0
    ]
    bin_names = [
        "1-2", 
        "2-3", 
        "3-3.5", 
        "3.5-4", 
        "4-5", 
    ]

    os.makedirs(out_root, exist_ok=True)
    for name in bin_names:
        os.makedirs(os.path.join(out_root, name), exist_ok=True)

    # Assign images to bins
    assignments = {name: [] for name in bin_names}
    for fname, score in scores.items():
        try:
            s = float(score)
        except Exception:
            continue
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
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                shutil.copy2(src, dst)


if __name__ == "__main__":
    main()
