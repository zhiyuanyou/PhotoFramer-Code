#!/usr/bin/env python3
import glob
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


def convert_to_format(input_data, crop_dir):
    """将FlickrCrop格式转换为GAIC格式"""
    
    # 使用嵌套的defaultdict来组织数据：image_id -> aspect_ratio -> pairs
    pairs = defaultdict(lambda: defaultdict(list))
    
    total_images = len(input_data)
    total_crop_pairs = 0
    processed_pairs = 0
    skipped_pairs = 0
    
    for image_data in input_data:
        # 从URL获取图像名和ID
        url = image_data["url"]
        img_filename = os.path.basename(url)
        img_name_no_ext = os.path.splitext(img_filename)[0]
        crops = image_data["crops"]
        
        for crop_data in crops:
            total_crop_pairs += 1
            
            crop_1 = crop_data["crop_1"]
            crop_0 = crop_data["crop_0"]
            vote_for_1 = crop_data["vote_for_1"]
            vote_for_0 = crop_data["vote_for_0"]
            
            # 计算aspect ratio（两个crop应该一致，取crop_1）
            ratio_tag = calculate_ratio_tag(crop_1)
            
            if ratio_tag is None:
                skipped_pairs += 1
                continue
            
            # 构造crop文件路径
            # crop_1: vote=5 -> mos5.0
            x1, y1, x2, y2 = crop_1
            if vote_for_1 == 5:
                crop_1_mos = 5.0
                better_crop, worse_crop = crop_1, crop_0
            else:
                assert vote_for_1 == 0
                crop_1_mos = 1.0
                better_crop, worse_crop = crop_0, crop_1
            crop_1_filename = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{crop_1_mos}*.jpg"
            crop_1_path = os.path.join(img_name_no_ext, ratio_tag, crop_1_filename)
            crop_1_paths = glob.glob(os.path.join(crop_dir, crop_1_path))
            assert len(crop_1_paths) == 1, f"Crop not found: {crop_1_path}"
            crop_1_path = crop_1_paths[0].replace(crop_dir, "")
            crop_1_path = crop_1_path[1:] if crop_1_path.startswith("/") else crop_1_path

            # crop_0: vote=0 -> mos1.0
            x1, y1, x2, y2 = crop_0
            if vote_for_0 == 5:
                crop_0_mos = 5.0
            else:
                assert vote_for_0 == 0
                crop_0_mos = 1.0
            crop_0_filename = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{crop_0_mos}*.jpg"
            crop_0_path = os.path.join(img_name_no_ext, ratio_tag, crop_0_filename)
            crop_0_paths = glob.glob(os.path.join(crop_dir, crop_0_path))
            assert len(crop_0_paths) == 1, f"Crop not found: {crop_0_path}"
            crop_0_path = crop_0_paths[0].replace(crop_dir, "")
            crop_0_path = crop_0_path[1:] if crop_0_path.startswith("/") else crop_0_path

            # 添加到pairs，格式：[lower_mos_crop, higher_mos_crop]
            if crop_1_mos > crop_0_mos:
                pair = [crop_0_path, crop_1_path]  # [mos1.0, mos5.0] - crop_1获胜
            else:
                pair = [crop_1_path, crop_0_path]  # [mos1.0, mos5.0] - crop_0获胜
            
            pairs[img_name_no_ext][ratio_tag].append(pair)
            processed_pairs += 1
    
    # 转换为常规dict
    result = {}
    for img_id, ratios in pairs.items():
        result[img_id] = dict(ratios)

    stats = {
        'total_images': total_images,
        'result_images': len(result),
        'total_crop_pairs': total_crop_pairs,
        'processed_pairs': processed_pairs,
        'skipped_pairs': skipped_pairs
    }
    
    return result, stats


def main():
    crop_dir = "your_absolute_dataset_path/FlickrCrop/crops_x4_rotate"
    input_json_path = "your_absolute_dataset_path/FlickrCrop/metas/filtered_5vs0_valid.json"
    output_json_path = "your_absolute_dataset_path/FlickrCrop/metas/train_shift_rotate_{}.json"
    
    print(f"=== FlickrCrop to GAIC Format Converter ===")
    print(f"输入文件: {input_json_path}")
    
    # 加载输入JSON数据
    print(f"\n正在加载数据...")
    with open(input_json_path, 'r', encoding='utf-8') as f:
        input_data = json.load(f)
    
    print(f"输入图像数量: {len(input_data)}")
    total_input_pairs = sum(len(img_data["crops"]) for img_data in input_data)
    print(f"输入crop pair数量: {total_input_pairs}")
    
    # 转换为GAIC格式
    print(f"\n正在转换格式...")
    pairs, stats = convert_to_format(input_data, crop_dir)
    
    # 打印统计信息
    print(f"\n=== 转换统计 ===")
    print(f"输入图像数量: {stats['total_images']}")
    print(f"输出图像数量: {stats['result_images']}")
    print(f"输入crop pair数量: {stats['total_crop_pairs']}")
    print(f"处理crop pair数量: {stats['processed_pairs']}")
    print(f"跳过crop pair数量: {stats['skipped_pairs']}")
    
    # 计算aspect ratio分布和总pairs数量
    ratio_counts = defaultdict(int)
    total_output_pairs = 0
    for img_id, ratios in pairs.items():
        for ratio_tag, pair_list in ratios.items():
            ratio_counts[ratio_tag] += len(pair_list)
            total_output_pairs += len(pair_list)
    
    print(f"总输出pair数量: {total_output_pairs}")
    print(f"\nAspect Ratio分布:")
    for ratio_tag in sorted(ratio_counts.keys()):
        count = ratio_counts[ratio_tag]
        percentage = count / total_output_pairs * 100
        print(f"  {ratio_tag}: {count} ({percentage:.1f}%)")
    
    # 根据实际输出pairs数量生成文件名
    if total_output_pairs >= 1000:
        pairs_label = f"{total_output_pairs//1000}k"
    else:
        pairs_label = str(total_output_pairs)
    
    actual_output_path = output_json_path.format(pairs_label)
    print(f"\n输出文件: {actual_output_path}")
    
    # 保存结果
    print(f"\n正在保存结果...")
    os.makedirs(os.path.dirname(actual_output_path), exist_ok=True)
    with open(actual_output_path, 'w', encoding='utf-8') as f:
        json.dump(pairs, f, indent=2, ensure_ascii=False)
    
    print(f"\n=== 转换完成 ===")
    print(f"结果保存在: {actual_output_path}")
    print(f"最终包含 {len(pairs)} 张图像，{total_output_pairs} 个crop pairs")
    print(f"格式：[低MOS_crop, 高MOS_crop] - 用于训练ranking模型")


if __name__ == "__main__":
    main() 