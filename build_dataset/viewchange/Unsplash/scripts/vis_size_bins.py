import os
import json
import random
import shutil


def main():
    random.seed(0)

    sizes_json = "your_absolute_dataset_path/Unsplash/metas/size_score.json"
    images_dir = "your_absolute_dataset_path/Unsplash/images_1024"
    out_root = "your_absolute_dataset_path/Unsplash/vis_size_bins"

    with open(sizes_json, "r", encoding="utf-8") as f:
        sizes = json.load(f)

    # Define size bins in KB: [low, high)
    bins = [
        (0.0, 50.0),
        (50.0, 100.0),
        (100.0, 200.0),
        (200.0, 400.0),
        (400.0, 800.0),
        (800.0, 1600.0),
        (1600.0, float("inf")),
    ]
    bin_names = [
        "0-50KB",  # 156
        "50-100KB",  # 1418
        "100-200KB",  # 7011, 200KB should be the threshold for low-quality images
        "200-400KB",  # 11918
        "400-800KB",  # 4421
        "800-1600KB",  # 53
        "1600KB+",  # 20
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
                shutil.copy2(src, dst)


if __name__ == "__main__":
    main()
