#!/usr/bin/env python3
import json
import os
from collections import defaultdict


def scan_crops_directory(crops_dir):
    """扫描crops_x4目录，收集所有crop文件信息"""
    pairs_data = defaultdict(lambda: defaultdict(list))
    
    for img_name in os.listdir(crops_dir):
        img_dir = os.path.join(crops_dir, img_name)
        for ratio_tag in os.listdir(img_dir):
            ratio_dir = os.path.join(img_dir, ratio_tag)
            for crop_filename in os.listdir(ratio_dir):
                original_image_name = f"{img_name}.jpg"
                crop_relative_path = f"{img_name}/{ratio_tag}/{crop_filename}"                
                pairs_data[img_name][ratio_tag].append([
                    original_image_name,
                    crop_relative_path
                ])
    return dict(pairs_data)


def convert_to_regular_dict(nested_defaultdict):
    """将嵌套的defaultdict转换为常规dict"""
    result = {}
    for img_id, ratios in nested_defaultdict.items():
        result[img_id] = dict(ratios)
    return result


if __name__ == "__main__":
    crops_dir = "your_absolute_dataset_path/CUHKCrop/crops_x4"
    output_dir = "your_absolute_dataset_path/CUHKCrop/metas"
    os.makedirs(output_dir, exist_ok=True)
    pairs_data = scan_crops_directory(crops_dir)
    pairs_data = convert_to_regular_dict(pairs_data)

    total_images = len(pairs_data)
    total_pairs = sum(
        len(pairs_list) 
        for img_ratios in pairs_data.values() 
        for pairs_list in img_ratios.values()
    )
    if total_pairs >= 1000:
        output_filename = f"train_zoomin_{round(total_pairs / 1000)}k.json"
    else:
        output_filename = f"train_zoomin_{total_pairs}.json"
    output_path = os.path.join(output_dir, output_filename)
    print(f"Save {total_images} images and {total_pairs} pairs to {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(pairs_data, f, indent=2, ensure_ascii=False)
