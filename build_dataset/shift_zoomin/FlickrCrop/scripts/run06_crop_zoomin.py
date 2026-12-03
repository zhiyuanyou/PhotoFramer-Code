#!/usr/bin/env python3
import json
import os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed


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


def process_one_image(img_name, pairs_data, images_dir, save_dir):
    """处理单张图像的所有small boxes"""
    
    img_name_no_ext = os.path.splitext(img_name)[0]
    img_path = os.path.join(images_dir, img_name)
    
    img = Image.open(img_path).convert('RGB')
    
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
            continue
        
        # 生成文件名（使用原始box坐标，不是x4后的）
        crop_name = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos5.0.jpg"
        
        # 保存路径：crops_x4/img_name/ratio_tag/crop_name
        save_path = os.path.join(save_dir, img_name_no_ext, ratio_tag, crop_name)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)        
        crop.save(save_path, quality=95, subsampling=0, optimize=True)


def process_json_file(json_path, images_dir, save_dir, split_name):
    """处理单个JSON文件"""
    
    print(f"\n=== 处理 {split_name} 数据 ===")
    print(f"JSON文件: {json_path}")
    
    # 加载JSON数据
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"图像数量: {len(data)}")
    
    # 统计total boxes
    total_boxes = sum(len(img_data["pairs"]) for img_data in data.values())
    print(f"总small box数量: {total_boxes}")
    
    # 多线程处理
    max_workers = 32
    print(f"使用 {max_workers} 个线程处理...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(process_one_image, img_name, pairs_data, images_dir, save_dir)
            for img_name, pairs_data in data.items()
        ]
        
        completed = 0
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % 50 == 0 or completed == len(futures):
                print(f"已完成: {completed}/{len(futures)} 张图像")
    
    print(f"{split_name} 数据处理完成")


def main():
    train_json_path = "your_absolute_dataset_path/FlickrCrop/metas/train_boxes_zoomin_small0.5_87.json"
    test_json_path = "your_absolute_dataset_path/FlickrCrop/metas/test_boxes_zoomin_small0.5_24.json"
    images_dir = "your_absolute_dataset_path/FlickrCrop/results_x4"
    save_dir = "your_absolute_dataset_path/FlickrCrop/crops_x4_zoomin"
    
    print(f"=== FlickrCrop Small Box Cropping ===")
    print(f"超分图像目录: {images_dir}")
    print(f"保存目录: {save_dir}")
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 处理train数据
    process_json_file(train_json_path, images_dir, save_dir, "Train")
    
    # 处理test数据
    process_json_file(test_json_path, images_dir, save_dir, "Test")
    
    print(f"\n=== 全部处理完成 ===")
    print(f"裁剪结果保存在: {save_dir}")


if __name__ == "__main__":
    main() 