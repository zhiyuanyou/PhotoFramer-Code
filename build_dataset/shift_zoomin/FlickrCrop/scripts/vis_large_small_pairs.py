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
    elif resolution == 1024:
        resolution_dict = {
            "1x1": [1024, 1024],
            "7x6_h>w": [1200, 1024],
            "7x6_h<w": [1024, 1200],
            "4x3_h>w": [1360, 1024],
            "4x3_h<w": [1024, 1360],
            "3x2_h>w": [1536, 1024],
            "3x2_h<w": [1024, 1536],
            "16x9_h>w": [1824, 1024],
            "16x9_h<w": [1024, 1824],
            "2x1_h>w": [2048, 1024],
            "2x1_h<w": [1024, 2048],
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
    orig_dir = "your_absolute_dataset_path/FlickrCrop/results_x4"
    crop_dir = "your_absolute_dataset_path/FlickrCrop/crops_x4"

    output_dir = "your_absolute_dataset_path/FlickrCrop/vis_large_small_pairs"
    os.makedirs(output_dir, exist_ok=True)

    json_path = "your_absolute_dataset_path/FlickrCrop/metas/train_zoomin_pairs_110.json"
    with open(json_path, "r") as f:
        data = json.load(f)
    for img_name in data:
        for ratio in data[img_name]:
            pair_list = data[img_name][ratio]
            for pair in pair_list:
                img_orig, img_crop = pair
                img_orig_path = os.path.join(orig_dir, img_orig)
                img_crop_path = os.path.join(crop_dir, img_crop)
                assert os.path.exists(img_orig_path)
                assert os.path.exists(img_crop_path)

                img_orig = Image.open(img_orig_path).convert("RGB")
                img_crop = Image.open(img_crop_path).convert("RGB")

                image_name, ratio, box, mos = parse_filename(os.path.basename(img_crop_path))                
                box_x4 = [box[0] * 4, box[1] * 4, box[2] * 4, box[3] * 4]
                box_large = calculate_large_box(box_x4, img_orig.width, img_orig.height)
                img_orig = img_orig.crop(box_large)

                h, w = get_resolution(resolution, ratio)
                img_orig = img_orig.resize((w, h), Image.Resampling.LANCZOS)
                img_crop = img_crop.resize((w, h), Image.Resampling.LANCZOS)
                large_path = os.path.join(output_dir, image_name + "_large.jpg")
                small_path = os.path.join(output_dir, image_name + "_small.jpg")
                img_orig.save(large_path, quality=95, optimize=True)
                img_crop.save(small_path, quality=95, optimize=True)
