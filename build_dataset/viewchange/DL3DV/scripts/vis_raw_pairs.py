import json
import os
from PIL import Image
import random
random.seed(131)


if __name__ == "__main__":
    data_dir = "your_absolute_dataset_path/DL3DV/dl3dv_processed"
    scene_ids = os.listdir(data_dir)

    pairs = []
    for scene_id in scene_ids:
        raw_pairs_json = os.path.join(data_dir, scene_id, "raw_pairs_com_iaa.json")
        if not os.path.exists(raw_pairs_json):
            continue
        with open(raw_pairs_json, "r") as f:
            data = json.load(f)
        metas_best = data["best"]
        metas_poor = data["poor"]

        for meta_best in metas_best:
            image_best = meta_best["image"]
            image_best_path = os.path.join(data_dir, scene_id, "images_540", image_best)
            for meta_poor in metas_poor:
                image_poor = meta_poor["image"]
                image_poor_path = os.path.join(data_dir, scene_id, "images_540", image_poor)
                pairs.append([
                    image_poor_path,
                    image_best_path,
                ])

    save_dir = "your_absolute_dataset_path/DL3DV/vis_raw_pairs_com_iaa"
    os.makedirs(save_dir, exist_ok=True)
    num_samples = 100
    pairs = random.sample(pairs, num_samples)
    for idx, pair in enumerate(pairs):
        image_poor = Image.open(pair[0]).convert("RGB")
        image_best = Image.open(pair[1]).convert("RGB")
        image_concat = Image.new("RGB", (image_poor.width + image_best.width, image_poor.height))
        image_concat.paste(image_poor, (0, 0))
        image_concat.paste(image_best, (image_poor.width, 0))
        image_concat.save(os.path.join(save_dir, f"pair_{idx:03d}.jpg"), quality=95, optimize=True)
