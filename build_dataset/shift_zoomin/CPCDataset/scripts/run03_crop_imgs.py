import json
import os
import random
random.seed(131)
from collections import defaultdict
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils_rotate import random_rotation


save_dir = "your_absolute_dataset_path/CPCDataset/crops_x4_rotate"
hr_dir = "your_absolute_dataset_path/CPCDataset/results_x4"
json_path = "your_absolute_dataset_path/CPCDataset/metas/mos_optim_polynomial.json"

with open(json_path) as fr:
    metas = json.load(fr)

# 按image分组
meta_dict = defaultdict(list)
for meta in metas:
    meta_dict[meta["image"]].append(meta)

def get_ratio_tag(h, w):
    """根据高宽比确定ratio_tag"""
    aspect_ratio = w / h
    
    # 定义阈值来判断比例类型
    if 0.95 <= aspect_ratio <= 1.05:  # 接近1:1
        return "1x1"
    elif 1.28 <= aspect_ratio <= 1.38:  # 接近4:3，宽>高
        return "4x3_h<w"
    elif 0.70 <= aspect_ratio <= 0.80:  # 接近3:4，高>宽
        return "4x3_h>w" 
    elif 1.72 <= aspect_ratio <= 1.82:  # 接近16:9，宽>高
        return "16x9_h<w"
    else:
        raise ValueError(f"Unknown ratio: {aspect_ratio}")

def process_one_image(img_path, meta_list, cfg_rotation):
    img_name = os.path.splitext(os.path.basename(img_path))[0]
    hr_path = os.path.join(hr_dir, img_name + ".jpg")

    if not os.path.exists(hr_path):
        print(f"Image not found: {hr_path}")
        return

    try:
        img = Image.open(hr_path).convert('RGB')
        w, h = img.width, img.height
    except Exception as e:
        print(f"Error opening image: {hr_path}")
        return

    for meta in meta_list:
        x1, y1, x2, y2 = meta["box"]
        x1_, y1_, x2_, y2_ = 4 * x1, 4 * y1, 4 * x2, 4 * y2
        if x2_ > w or y2_ > h:
            raise ValueError(f"Box out of bounds in {img_path}")

        crop = img.crop((x1_, y1_, x2_, y2_))
        h_, w_ = y2_ - y1_, x2_ - x1_

        ratio_tag = get_ratio_tag(h_, w_)
        mos = meta["mos"]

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
        else:
            h_ = h_ // 16 * 16
            w_ = w_ // 16 * 16
            crop = crop.resize((w_, h_), resample=Image.LANCZOS)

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
