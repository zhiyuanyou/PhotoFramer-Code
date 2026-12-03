import json
from collections import defaultdict
import os

def load_json(path):
    with open(path, "r") as f:
        return json.load(f)

def save_json(data, path):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)

def group_by_image(metas):
    grouped = defaultdict(list)
    for meta in metas:
        grouped[meta["image"]].append(meta)
    return grouped

def sample_metas_per_image(metas, sample_rate=0.2):
    if len(metas) <= 2:
        return metas

    # 按 mos_norm_global 升序排序
    metas_sorted = sorted(metas, key=lambda x: x["mos_norm_global"])
    min_meta = metas_sorted[0]
    max_meta = metas_sorted[-1]

    # 中间部分
    remaining = metas_sorted[1:-1]
    num_to_sample = max(0, int(len(metas) * sample_rate) - 2)
    if num_to_sample <= 0 or not remaining:
        return [min_meta, max_meta]

    # greedy 离散选择
    selected = []
    selected.append(remaining[0])
    selected.append(remaining[-1])

    while len(selected) < num_to_sample:
        best_meta = None
        best_dist = -1
        for m in remaining:
            if m in selected:
                continue
            dists = [abs(m["mos_norm_global"] - s["mos_norm_global"]) for s in selected]
            min_dist = min(dists)
            if min_dist > best_dist:
                best_meta = m
                best_dist = min_dist
        if best_meta:
            selected.append(best_meta)
        else:
            break

    return [min_meta, max_meta] + selected[:num_to_sample]

def process_and_save(input_path, output_path, sample_rate=0.2):
    print(f"Processing {input_path} ...")
    data = load_json(input_path)
    grouped = group_by_image(data)

    sampled = []
    for image, metas in grouped.items():
        sampled_metas = sample_metas_per_image(metas, sample_rate)
        sampled.extend(sampled_metas)

    print(f"Sampled {len(sampled)} items from {len(data)} total metas.")
    save_json(sampled, output_path)
    print(f"Saved {len(sampled)} to {output_path}")


# === 主程序 ===
if __name__ == "__main__":
    process_and_save("../metas/train_gaic_245k.json", "../metas/train_gaic_48k_sampled.json")
    process_and_save("../metas/test_gaic_43k.json", "../metas/test_gaic_8k_sampled.json")
