#!/usr/bin/env python3
import glob
import json
import os
import random
random.seed(131)
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils_rotate import random_rotation


def calculate_ratio_tag(box):
    """定义比例判断函数"""
    h = box[3] - box[1]
    w = box[2] - box[0]
    suffix = "h>w" if h > w else "h<w"
    ratio = max(w, h) / min(w, h)
    if 1. <= ratio < 1.1:    # common
        return '1x1'    # = 1.
    elif 1.1 <= ratio < 1.23:    # rare
        return f'7x6_{suffix}'    # = 1.17
    elif 1.23 <= ratio < 1.43:    # common
        return f'4x3_{suffix}'    # = 1.33
    elif 1.43 <= ratio < 1.68:    # less
        return f'3x2_{suffix}'    # = 1.5
    elif 1.68 <= ratio < 1.88:    # common
        return f'16x9_{suffix}'    # = 1.78
    elif 1.88 <= ratio <= 2.3:    # common, half: 1.88-2.0, half: 2.0-2.3
        return f'2x1_{suffix}'    # = 2.
    else:
        return None


def process_one_crop(img, crop_box, img_name_no_ext, vote, save_dir, cfg_rotation):
    """处理单个crop"""
    
    # crop_box格式: [x1, y1, x2, y2]
    x1, y1, x2, y2 = crop_box
    
    # 计算ratio_tag
    ratio_tag = calculate_ratio_tag(crop_box)
    
    # 如果ratio过大，跳过这个box
    if ratio_tag is None:
        return False

    # 坐标x4（因为图像是4倍超分）
    x1_, y1_, x2_, y2_ = 4 * x1, 4 * y1, 4 * x2, 4 * y2

    # 根据投票设置MOS：vote为5则mos为5.0，vote为0则mos为1.0
    if vote == 5:
        mos = 5.0
        # 裁剪
        crop = img.crop((x1_, y1_, x2_, y2_))
        crop_h, crop_w = y2_ - y1_, x2_ - x1_
        crop_name = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}.jpg"
    else:
        mos = 1.0
        # 裁剪并随机rotate
        crop, angle = random_rotation(cfg_rotation, crop_box, img)
        crop_h, crop_w = crop.height, crop.width
        if angle == 0:
            crop_name = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}.jpg"
        else:
            assert abs(angle) > 0.2, f"angle: {angle}"
            angle = round(angle, 2)
            crop_name = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}_rot{angle}.jpg"

        crop_name_check = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}*.jpg"
        crop_paths_check = glob.glob(os.path.join(save_dir, img_name_no_ext, ratio_tag, crop_name_check))
        if len(crop_paths_check) == 1:
            return True
        elif len(crop_paths_check) >= 2:
            raise ValueError(f"Multiple crops found: {crop_name_check}")

    save_path = os.path.join(save_dir, img_name_no_ext, ratio_tag, crop_name)
    if os.path.exists(save_path):
        return True

    # 如果裁剪尺寸过大，缩放到1024
    if min(crop_h, crop_w) > 1024:
        ratio = 1024. / min(crop_h, crop_w)
        new_size = (round(crop_w * ratio), round(crop_h * ratio))
        crop = crop.resize(new_size, resample=Image.LANCZOS)
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    crop.save(save_path, quality=95, subsampling=0, optimize=True)
    return True


def resolve_released_image(images_dir, filename):
    """Find a released image by name, accepting a different extension."""
    direct = os.path.join(images_dir, filename)
    if os.path.isfile(direct):
        return direct
    stem = os.path.splitext(filename)[0]
    matches = []
    for extension in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = os.path.join(images_dir, stem + extension)
        if os.path.isfile(candidate):
            matches.append(candidate)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Multiple images match {stem} under {images_dir}: {matches}")
    raise FileNotFoundError(f"Image not found for {filename} under {images_dir}")


def process_one_image(image_data, images_dir, save_dir, cfg_rotation):    
    url = image_data["url"]
    img_filename = os.path.basename(url)
    img_path = resolve_released_image(images_dir, img_filename)
    img_name_no_ext = os.path.splitext(os.path.basename(img_path))[0]
    img = Image.open(img_path).convert('RGB')

    crops = image_data["crops"]
    processed_count = 0

    for crop_idx, crop_data in enumerate(crops):
        crop_1 = crop_data["crop_1"]
        crop_0 = crop_data["crop_0"]
        vote_for_1 = crop_data["vote_for_1"]
        vote_for_0 = crop_data["vote_for_0"]
        
        if process_one_crop(img, crop_1, img_name_no_ext, vote_for_1, save_dir, cfg_rotation):
            processed_count += 1
            
        if process_one_crop(img, crop_0, img_name_no_ext, vote_for_0, save_dir, cfg_rotation):
            processed_count += 1
    
    return processed_count


def main():
    cfg_rotation = {
        "max_degree": 15,
        "degree_list": [10, 5, 0],
        "prob_list": [0.5, 0.35, 0.2],
        "sr_scale": 4,
    }

    json_path = "your_absolute_dataset_path/FlickrCrop/metas/filtered_5vs0_valid.json"
    images_dir = "your_absolute_dataset_path/FlickrCrop/results_x4"
    save_dir = "your_absolute_dataset_path/FlickrCrop/crops_x4_rotate"
    os.makedirs(save_dir, exist_ok=True)

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    total_crop_pairs = sum(len(img_data["crops"]) for img_data in data)
    total_crops = total_crop_pairs * 2
    print(f"总crop数量: {total_crops}")
    
    max_workers = 32
    print(f"使用 {max_workers} 个线程处理...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_one_image, image_data, images_dir, save_dir, cfg_rotation)
            for image_data in data
        ]
        
        completed = 0
        total_processed_crops = 0
        for future in as_completed(futures):
            processed_crops = future.result()
            total_processed_crops += processed_crops
            completed += 1
            if completed % 100 == 0 or completed == len(futures):
                print(f"已完成: {completed}/{len(futures)} 张图像，已处理 {total_processed_crops} 个crops")
    
    print(f"\n=== 全部处理完成 ===")
    print(f"裁剪结果保存在: {save_dir}")
    print(f"共处理了 {total_processed_crops} 个crops")


if __name__ == "__main__":
    main()
