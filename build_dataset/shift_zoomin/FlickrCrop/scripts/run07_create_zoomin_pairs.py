#!/usr/bin/env python3
import json
import os
from collections import defaultdict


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


def convert_to_zoomin_pairs(input_data, crop_dir):
    """将FlickrCrop格式转换为CUHKCrop zoomin pairs格式"""
    
    # 使用嵌套的defaultdict来组织数据：image_id -> aspect_ratio -> pairs
    zoomin_pairs = defaultdict(lambda: defaultdict(list))
    
    total_pairs = 0
    processed_pairs = 0
    skipped_pairs = 0
    
    for img_name, img_data in input_data.items():
        img_name_no_ext = os.path.splitext(img_name)[0]
        pairs = img_data["pairs"]
        
        for pair in pairs:
            total_pairs += 1
            large_box, small_box = pair
            
            # 计算small_box的aspect ratio
            ratio_tag = calculate_ratio_tag(small_box)
            
            if ratio_tag is None:
                skipped_pairs += 1
                continue
            
            # 构造crop文件路径
            x1, y1, x2, y2 = small_box
            crop_filename = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos5.0.jpg"
            crop_path = f"{img_name_no_ext}/{ratio_tag}/{crop_filename}"
            assert os.path.exists(os.path.join(crop_dir, crop_path))
            
            # 添加到zoomin_pairs
            pair_data = [img_name, crop_path]
            zoomin_pairs[img_name_no_ext][ratio_tag].append(pair_data)
            
            processed_pairs += 1
    
    # 转换为常规dict
    result = {}
    for img_id, ratios in zoomin_pairs.items():
        result[img_id] = dict(ratios)
    
    stats = {
        'total_images': len(input_data),
        'result_images': len(result),
        'total_pairs': total_pairs,
        'processed_pairs': processed_pairs,
        'skipped_pairs': skipped_pairs
    }
    
    return result, stats


def main():
    crop_dir = "your_absolute_dataset_path/FlickrCrop/crops_x4_zoomin"
    input_json_path = [
        "your_absolute_dataset_path/FlickrCrop/metas/train_boxes_zoomin_small0.5_87.json",
        "your_absolute_dataset_path/FlickrCrop/metas/test_boxes_zoomin_small0.5_24.json"
    ]
    output_json_path = "your_absolute_dataset_path/FlickrCrop/metas/train_zoomin_{}.json"
    
    print(f"=== FlickrCrop Zoomin Pairs Creator ===")
    print(f"输入文件: {input_json_path}")
    
    # 加载输入JSON数据
    input_data = {}
    print(f"\n正在加载数据...")
    for input_json in input_json_path:
        with open(input_json, 'r', encoding='utf-8') as f:
            input_data.update(json.load(f))

    print(f"输入图像数量: {len(input_data)}")
    total_input_pairs = sum(len(img_data["pairs"]) for img_data in input_data.values())
    print(f"输入pair数量: {total_input_pairs}")

    # 转换为zoomin pairs格式
    print(f"\n正在转换格式...")
    zoomin_pairs, stats = convert_to_zoomin_pairs(input_data, crop_dir)
    
    # 打印统计信息
    print(f"\n=== 转换统计 ===")
    print(f"输入图像数量: {stats['total_images']}")
    print(f"输出图像数量: {stats['result_images']}")
    print(f"输入pair数量: {stats['total_pairs']}")
    print(f"处理pair数量: {stats['processed_pairs']}")
    print(f"跳过pair数量: {stats['skipped_pairs']}")
    
    # 计算aspect ratio分布
    ratio_counts = defaultdict(int)
    total_output_pairs = 0
    for img_id, ratios in zoomin_pairs.items():
        for ratio_tag, pairs in ratios.items():
            ratio_counts[ratio_tag] += len(pairs)
            total_output_pairs += len(pairs)
    
    print(f"总输出pair数量: {total_output_pairs}")
    print(f"\nAspect Ratio分布:")
    for ratio_tag in sorted(ratio_counts.keys()):
        count = ratio_counts[ratio_tag]
        percentage = count / total_output_pairs * 100
        print(f"  {ratio_tag}: {count} ({percentage:.1f}%)")
    
    # 根据实际输出图像数量生成正确的文件名
    actual_output_path = output_json_path.format(len(zoomin_pairs))
    print(f"\n输出文件: {actual_output_path}")
    
    # 保存结果
    print(f"\n正在保存结果...")
    os.makedirs(os.path.dirname(actual_output_path), exist_ok=True)
    with open(actual_output_path, 'w', encoding='utf-8') as f:
        json.dump(zoomin_pairs, f, indent=2, ensure_ascii=False)
    
    print(f"\n=== 转换完成 ===")
    print(f"结果保存在: {actual_output_path}")
    print(f"最终包含 {len(zoomin_pairs)} 张图像，{total_output_pairs} 个crop pairs")


if __name__ == "__main__":
    main() 
