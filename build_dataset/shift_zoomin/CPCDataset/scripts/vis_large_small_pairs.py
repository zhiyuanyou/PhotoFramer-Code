#!/usr/bin/env python3
import json
import os
from PIL import Image
import re


def get_resolution(resolution, ratio):
    # format: [h, w]
    if resolution == 512:
        resolution_dict = {
            "1x1": [512, 512],
            "7x6_h>w": [592, 512],
            "7x6_h<w": [512, 592],
            "4x3_h>w": [688, 512],
            "4x3_h<w": [512, 688],
            "3x2_h>w": [768, 512],
            "3x2_h<w": [512, 768],
            "16x9_h>w": [912, 512],
            "16x9_h<w": [512, 912],
            "2x1_h>w": [1024, 512],
            "2x1_h<w": [512, 1024],
        }
        return resolution_dict[ratio]
    else:
        raise ValueError(f"Resolution {resolution} not supported")


def parse_filename(filename):
    # {image_name}_x4_{ratio}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}.jpg
    pattern = r'(.+)_x4_(.+)_box-(\d+)-(\d+)-(\d+)-(\d+)_mos([0-9.]+)\.jpg'
    match = re.match(pattern, filename)
    assert match
    image_name, ratio, x1, y1, x2, y2, mos = match.groups()
    box = [int(x1), int(y1), int(x2), int(y2)]
    return image_name, ratio, box, float(mos)


def calculate_large_box(small_box, img_width, img_height):
    """计算与小box同宽高比的最大box，触及图像边缘且包含small box"""
    left, top, right, bottom = small_box
    box_w = right - left
    box_h = bottom - top
    box_ratio = box_h / box_w
    
    # 计算大box尺寸：选择能放入图像的最大尺寸
    if img_height / box_ratio <= img_width:
        # 高度铺满
        w_large = img_height / box_ratio
        h_large = img_height
    else:
        # 宽度铺满
        w_large = img_width
        h_large = img_width * box_ratio
    
    # 以图像中心为基准定位大box
    x1_large = (img_width - w_large) / 2
    y1_large = (img_height - h_large) / 2
    
    # 调整位置确保包含小box
    if left < x1_large:
        x1_large = left
    elif right > x1_large + w_large:
        x1_large = right - w_large
        
    if top < y1_large:
        y1_large = top
    elif bottom > y1_large + h_large:
        y1_large = bottom - h_large
    
    # 确保在图像范围内
    x1_large = max(0, min(x1_large, img_width - w_large))
    y1_large = max(0, min(y1_large, img_height - h_large))
    
    x2_large = x1_large + w_large
    y2_large = y1_large + h_large
    
    return [int(x1_large), int(y1_large), int(x2_large), int(y2_large)]


if __name__ == "__main__":
    resolution = 512
    orig_dir = "your_absolute_dataset_path/CPCDataset/results_x4"
    crop_dir = "your_absolute_dataset_path/CPCDataset/crops_x4"
    instruct_texts_dir = "your_absolute_dataset_path/CPCDataset/instruct_texts"

    output_dir = "your_absolute_dataset_path/CPCDataset/vis_large_small_pairs"
    os.makedirs(output_dir, exist_ok=True)

    num_samples = 10
    vis = []

    # 读取instruct_texts目录中的JSON文件
    json_files = [f for f in os.listdir(instruct_texts_dir) if f.endswith('.json')]
    json_files.sort()

    idx = 0
    for json_file in json_files:
        if idx >= num_samples:
            break

        json_path = os.path.join(instruct_texts_dir, json_file)
        with open(json_path, "r") as f:
            data = json.load(f)

        pair = data["pair"]
        img_orig, img_crop = pair
        if img_orig not in vis:
            vis.append(img_orig)
        else:
            continue

        json_idx = json_file.replace(".json", "").split("_")[-1]

        img_orig_path = os.path.join(orig_dir, img_orig)
        img_crop_path = os.path.join(crop_dir, img_crop)

        if not os.path.exists(img_orig_path) or not os.path.exists(img_crop_path):
            continue

        idx += 1

        img_orig = Image.open(img_orig_path).convert("RGB")
        img_crop = Image.open(img_crop_path).convert("RGB")

        image_name, ratio, box, mos = parse_filename(os.path.basename(img_crop_path))                
        box_x4 = [box[0] * 4, box[1] * 4, box[2] * 4, box[3] * 4]
        box_large = calculate_large_box(box_x4, img_orig.width, img_orig.height)
        img_orig = img_orig.crop(box_large)
        h, w = img_orig.height, img_orig.width
        if ratio != "1x1" and h > w:
            ratio = ratio + "_h>w"
        elif ratio != "1x1" and h < w:
            ratio = ratio + "_h<w"

        img_orig = img_orig.resize((w, h), Image.Resampling.LANCZOS)
        img_crop = img_crop.resize((w, h), Image.Resampling.LANCZOS)
        large_path = os.path.join(output_dir, f"{image_name}_{ratio}_{json_idx}_large.jpg")
        small_path = os.path.join(output_dir, f"{image_name}_{ratio}_{json_idx}_small.jpg")
        img_orig.save(large_path, quality=95, optimize=True)
        img_crop.save(small_path, quality=95, optimize=True)
