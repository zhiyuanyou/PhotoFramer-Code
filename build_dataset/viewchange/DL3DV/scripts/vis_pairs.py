import json
import os
import random
random.seed(131)
from PIL import Image


if __name__ == "__main__":
    json_path = "your_absolute_dataset_path/DL3DV/metas/pairs_vggt_15k.json"
    with open(json_path, "r") as f:
        data = json.load(f)

    num_pairs = 100
    pairs_all = []
    for scene_id in data:
        for ratio in data[scene_id]:
            pairs = data[scene_id][ratio]
            pairs_all += pairs

    save_dir = "your_absolute_dataset_path/DL3DV/vis_pairs"
    image_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg"
    os.makedirs(save_dir, exist_ok=True)
    pairs = random.sample(pairs_all, num_pairs)
    for idx, pair in enumerate(pairs):
        image_poor = Image.open(os.path.join(image_dir, pair[0])).convert("RGB")
        image_best = Image.open(os.path.join(image_dir, pair[1])).convert("RGB")
        image_concat = Image.new("RGB", (image_poor.width + image_best.width, image_poor.height))
        image_concat.paste(image_poor, (0, 0))
        image_concat.paste(image_best, (image_poor.width, 0))
        image_concat.save(os.path.join(save_dir, f"pair_{idx:03d}.jpg"), quality=95, optimize=True)
