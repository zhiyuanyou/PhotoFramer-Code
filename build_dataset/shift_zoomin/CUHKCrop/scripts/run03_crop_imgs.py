#!/usr/bin/env python3
"""
CUHKCrop Small Box Cropping Script

读取boxes_zoomin_small0.6_99.json，对每个pair中的第二个box（small_box）进行裁剪
原图像来自results_x4（4倍超分），box坐标需要x4
保存到crops_x4文件夹，命名格式：{img_name}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos5.0.jpg
"""

import json
import os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed


all_ratios = [
    "1x1", "7x6_h>w", "7x6_h<w", "4x3_h>w", "4x3_h<w", "3x2_h>w",
    "3x2_h<w", "16x9_h>w", "16x9_h<w", "2x1_h>w", "2x1_h<w",
]

def get_aspect_ratio_tag(box):
    """定义比例判断函数"""
    h = box[3] - box[1]
    w = box[2] - box[0]
    ratio = max(w, h) / min(w, h)
    if 1. <= ratio < 1.1:    # common
        return '1_1', ratio    # = 1.
    elif 1.1 <= ratio < 1.23:    # rare
        return '7_6', ratio    # = 1.17
    elif 1.23 <= ratio < 1.43:    # common
        return '4_3', ratio    # = 1.33
    elif 1.43 <= ratio < 1.68:    # less
        return '3_2', ratio    # = 1.5
    elif 1.68 <= ratio < 1.88:    # common
        return '16_9', ratio    # = 1.78
    elif 1.88 <= ratio <= 2.29:    # common, half: 1.88-2.0, half: 2.0-2.202
        return '2_1', ratio    # = 2.
    else:
        print(f"跳过过大的ratio: {ratio}")
        return None, ratio

def calculate_ratio_tag(box):
    """计算完整的宽高比标签，包含方向信息"""
    h = box[3] - box[1]
    w = box[2] - box[0]
    
    base_ratio, ratio_val = get_aspect_ratio_tag(box)
    
    # 如果ratio过大，跳过
    if base_ratio is None:
        return None
    
    if base_ratio == '1_1':
        return "1x1"
    else:
        if h > w:
            return f"{base_ratio.replace('_', 'x')}_h>w"
        else:
            return f"{base_ratio.replace('_', 'x')}_h<w"


def process_one_image(img_name, pairs_data, hr_dir, save_dir):
    """处理单张图像的所有small boxes"""

    img_name_no_ext = os.path.splitext(img_name)[0]
    hr_path = os.path.join(hr_dir, img_name)
    
    img = Image.open(hr_path).convert('RGB')
    w, h = img.width, img.height
    
    pairs = pairs_data["pairs"]
    
    for pair_idx, pair in enumerate(pairs):
        large_box, small_box = pair
        
        # small_box格式: [x1, y1, x2, y2]
        x1, y1, x2, y2 = small_box
        
        # 坐标x4（因为图像是4倍超分）
        x1_, y1_, x2_, y2_ = 4 * x1, 4 * y1, 4 * x2, 4 * y2
        
        # 裁剪
        crop = img.crop((x1_, y1_, x2_, y2_))
        crop_h, crop_w = y2_ - y1_, x2_ - x1_
        
        # 如果裁剪尺寸过大，缩放到1024
        if min(crop_h, crop_w) > 1024:
            ratio = 1024. / min(crop_h, crop_w)
            new_size = (round(crop_w * ratio), round(crop_h * ratio))
            crop = crop.resize(new_size, resample=Image.LANCZOS)
        
        # 计算ratio_tag
        ratio_tag = calculate_ratio_tag(small_box)
        
        # 如果ratio过大，跳过这个box
        if ratio_tag is None:
            print(f"跳过box {small_box} (ratio过大)")
            continue
        
        # 生成文件名（使用原始box坐标，不是x4后的）
        crop_name = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos5.0.jpg"
        
        # 保存路径：crops_x4/img_name/ratio_tag/crop_name
        save_path = os.path.join(save_dir, img_name_no_ext, ratio_tag, crop_name)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 保存
        crop.save(save_path, quality=95, optimize=True)


def main():
    """主函数"""
    
    # 设置路径
    json_path = "your_absolute_dataset_path/CUHKCrop/metas/boxes_zoomin_small0.5_51.json"
    hr_dir = "your_absolute_dataset_path/CUHKCrop/results_x4"
    save_dir = "your_absolute_dataset_path/CUHKCrop/crops_x4"
    
    print(f"=== CUHKCrop Small Box Cropping ===")
    print(f"JSON路径: {json_path}")
    print(f"超分图像目录: {hr_dir}")
    print(f"保存目录: {save_dir}")
    
    # 加载JSON数据
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"总图像数量: {len(data)}")
    
    # 统计total boxes
    total_boxes = sum(len(img_data["pairs"]) for img_data in data.values())
    print(f"总小box数量: {total_boxes}")
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 多线程处理
    max_workers = 4
    print(f"使用 {max_workers} 个线程处理...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_one_image, img_name, pairs_data, hr_dir, save_dir)
            for img_name, pairs_data in data.items()
        ]
        
        completed = 0
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 10 == 0 or completed == len(futures):
                print(f"已完成: {completed}/{len(futures)} 张图像")
    
    print(f"=== 处理完成 ===")
    print(f"裁剪结果保存在: {save_dir}")


if __name__ == "__main__":
    main() 