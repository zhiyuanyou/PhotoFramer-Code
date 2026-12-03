import json
import os
import random
random.seed(131)
from collections import defaultdict
from PIL import Image
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils_rotate import random_rotation


save_dir = "/mnt/localssd/Data-IAA/GAIC/crops_x4_rotate"
hr_dir = "/mnt/localssd/Data-IAA/GAIC/SR/results_x4_png"
# json_path = "/mnt/localssd/Data-IAA/GAIC/metas/train_gaic_259k.json"
json_path = "/mnt/localssd/Data-IAA/GAIC/metas/test_gaic_29k.json"

with open(json_path) as fr:
    metas = json.load(fr)

# 按image分组
meta_dict = defaultdict(list)
for meta in metas:
    meta_dict[meta["image"]].append(meta)

def process_one_image(img_path, meta_list, cfg_rotation):
    img_name = os.path.splitext(os.path.basename(img_path))[0]
    candidates = (
        Path(hr_dir) / split / (img_name + extension)
        for split in ("train", "val", "test")
        for extension in (".png", ".jpg", ".jpeg")
    )
    hr_path = next((path for path in candidates if path.is_file()), None)
    if hr_path is None:
        print(f"Image not found under {hr_dir}: {img_name}")
        return

    img = Image.open(hr_path).convert('RGB')
    w, h = img.width, img.height

    for meta in meta_list:
        x1, y1, x2, y2 = meta["box"]
        x1_, y1_, x2_, y2_ = 4 * x1, 4 * y1, 4 * x2, 4 * y2
        if x2_ > w or y2_ > h:
            print(f"Box out of bounds in {img_path}")
            continue

        ratio_tag = meta["ratio_tag"]
        mos = meta["mos_norm_global"]

        if mos >= 4.0:
            crop = img.crop((x1_, y1_, x2_, y2_))
            h_, w_ = y2_ - y1_, x2_ - x1_
            crop_name = f"{img_name}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}.jpg"
        else:
            crop, angle = random_rotation(cfg_rotation, meta["box"], img)
            h_, w_ = crop.height, crop.width
            if angle == 0:
                crop_name = f"{img_name}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}.jpg"
            else:
                assert abs(angle) > 0.2, f"angle: {angle}"
                angle = round(angle, 2)
                crop_name = f"{img_name}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}_rot{angle}.jpg"

        save_path = os.path.join(save_dir, img_name, ratio_tag, crop_name)
        if os.path.exists(save_path):
            continue

        if min(h_, w_) > 1024:
            ratio = 1024. / min(h_, w_)
            new_size = (round(w_ * ratio), round(h_ * ratio))
            crop = crop.resize(new_size, resample=Image.LANCZOS)

        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        crop.save(save_path, quality=95, subsampling=0, optimize=True)


if __name__ == "__main__":
    cfg_rotation = {
        "max_degree": 15,
        "degree_list": [10, 5, 0],
        "prob_list": [0.5, 0.35, 0.2],
        "sr_scale": 4,
    }

    max_workers = 64
    print(f"Using {max_workers} threads...")

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_one_image, img_path, meta_list, cfg_rotation)
            for img_path, meta_list in meta_dict.items()
        ]

        for i, future in enumerate(as_completed(futures)):
            _ = future.result()
            print(f"Finished {i} / {len(futures)} images")
