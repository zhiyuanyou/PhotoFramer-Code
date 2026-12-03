import os
import json


def main():
    images_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg"
    pair_json = "your_absolute_dataset_path/DL3DV/metas/pairs_vggt_15k.json"
    with open(pair_json, "r") as f:
        pair_data = json.load(f)
    best_paths = set()
    for img_name in pair_data:
        for ratio in pair_data[img_name]:
            pair_list = pair_data[img_name][ratio]
            for pair in pair_list:
                best_paths.add(pair[1])
    image_paths = sorted(list(best_paths))
    print(f"num_images={len(image_paths)}")

    output_json = "your_absolute_dataset_path/DL3DV/metas/size_score.json"

    results = {}

    for p in image_paths:
        size_bytes = os.path.getsize(os.path.join(images_dir, p))
        size_kb = round(size_bytes / 1024.0, 2)
        results[p] = size_kb

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
