import os
import json
import random
import shutil


def main():
    random.seed(0)

    sizes_json = "your_absolute_dataset_path/DL3DV/metas/size_score.json"
    images_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg"
    out_root = "your_absolute_dataset_path/DL3DV/vis_size_bins"

    with open(sizes_json, "r", encoding="utf-8") as f:
        sizes = json.load(f)

    # Define size bins in KB: [low, high)
    bins = [
        (0.0, 100.0),
        (100.0, 200.0),
        (200.0, 400.0),
        (400.0, float("inf")),
    ]
    bin_names = [
        "0-100KB",  # 79, set 100KB as the threshold for low-quality images
        "100-200KB",  # 1723
        "200-400KB",  # 1655
        "400KB+",  # 0
    ]

    os.makedirs(out_root, exist_ok=True)
    for name in bin_names:
        os.makedirs(os.path.join(out_root, name), exist_ok=True)

    # Assign images to bins
    assignments = {name: [] for name in bin_names}
    for fname, size_kb in sizes.items():
        try:
            s = float(size_kb)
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
