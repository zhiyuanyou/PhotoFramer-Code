#!/usr/bin/env python3
import json
import os
from collections import defaultdict


def scan_crops_directory(crops_dir):
    """扫描crops_x4目录，收集所有crop文件信息"""
    pairs_data = defaultdict(lambda: defaultdict(list))
    
    # 遍历所有图像文件夹
    for img_name in os.listdir(crops_dir):
        img_dir = os.path.join(crops_dir, img_name)
        if not os.path.isdir(img_dir):
            continue
        
        # 遍历所有aspect ratio文件夹
        for ratio_tag in os.listdir(img_dir):
            ratio_dir = os.path.join(img_dir, ratio_tag)
            if not os.path.isdir(ratio_dir):
                continue
            
            # 遍历该ratio下的所有crop文件
            for crop_filename in os.listdir(ratio_dir):
                if not crop_filename.endswith('.jpg'):
                    continue
                
                # 构建pair
                original_image_name = f"{img_name}.jpg"
                crop_relative_path = f"{img_name}/{ratio_tag}/{crop_filename}"
                
                # 添加到pairs_data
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


def analyze_dataset_statistics(pairs_data):
    """分析数据集统计信息"""
    total_images = len(pairs_data)
    total_pairs = sum(
        len(pairs_list) 
        for img_ratios in pairs_data.values() 
        for pairs_list in img_ratios.values()
    )
    
    # 统计各个ratio的数量
    ratio_counts = defaultdict(int)
    for img_ratios in pairs_data.values():
        for ratio_tag, pairs_list in img_ratios.items():
            ratio_counts[ratio_tag] += len(pairs_list)
    
    # 统计每张图像的pairs数量分布
    pairs_per_image = [
        sum(len(pairs_list) for pairs_list in img_ratios.values())
        for img_ratios in pairs_data.values()
    ]
    
    print(f"📊 数据集统计:")
    print(f"   总图像数: {total_images}")
    print(f"   总pairs数: {total_pairs}")
    print(f"   平均每图pairs: {total_pairs / total_images:.2f}")
    print(f"   每图pairs范围: {min(pairs_per_image)} - {max(pairs_per_image)}")
    
    print(f"\n📈 Ratio分布:")
    for ratio_tag, count in sorted(ratio_counts.items()):
        percentage = count / total_pairs * 100
        print(f"   {ratio_tag}: {count} ({percentage:.1f}%)")
    
    return total_images, total_pairs


if __name__ == "__main__":
    crops_dir = "your_absolute_dataset_path/FLMS/crops_x4"
    output_dir = "your_absolute_dataset_path/FLMS/metas"

    print("🎬 FLMS Pairs JSON Generator")
    print("=" * 60)
    print(f"📂 Crops目录: {crops_dir}")
    print(f"📂 输出目录: {output_dir}")
    
    # 扫描crops目录
    print(f"\n🔍 扫描crops目录...")
    pairs_data = scan_crops_directory(crops_dir)
    
    # 转换为常规dict
    pairs_data = convert_to_regular_dict(pairs_data)
    
    # 分析统计信息
    total_images, total_pairs = analyze_dataset_statistics(pairs_data)
    
    # 生成输出文件名
    if total_pairs >= 1000:
        output_filename = f"train_zoomin_{total_pairs//1000}k.json"
    else:
        output_filename = f"train_zoomin_{total_pairs}.json"
    
    output_path = os.path.join(output_dir, output_filename)
    
    # 保存JSON
    print(f"\n💾 保存到: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(pairs_data, f, indent=2, ensure_ascii=False)
    
    # 验证文件
    file_size = os.path.getsize(output_path)
    print(f"✅ 文件大小: {file_size / 1024:.1f} KB")
    
    # 最终总结
    print("\n" + "=" * 60)
    print("🎉 生成完成!")
    print(f"📄 输出文件: {output_filename}")
    print(f"📊 包含: {total_images} 张图像，{total_pairs} 个pairs")
    
    # 样本展示
    print(f"\n🔍 数据样本预览:")
    sample_count = 0
    for img_id, img_ratios in pairs_data.items():
        if sample_count >= 2:
            break
        print(f"   {img_id}:")
        for ratio_tag, pairs_list in img_ratios.items():
            print(f"     {ratio_tag}: {len(pairs_list)} pairs")
            if len(pairs_list) > 0:
                print(f"       例: {pairs_list[0]}")
        sample_count += 1
        print()
