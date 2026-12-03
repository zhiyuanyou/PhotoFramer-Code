#!/usr/bin/env python3
import json
import os
from collections import defaultdict


def load_train_test_splits():
    """从原始JSON文件中加载train/test分割信息（list格式）"""
    train_json_path = "your_absolute_dataset_path/SACD/metas/train_boxes_zoomin_small0.5_829.json"
    test_json_path = "your_absolute_dataset_path/SACD/metas/test_boxes_zoomin_small0.5_78.json"
    
    train_images = set()
    test_images = set()
    
    # 加载train图像列表（list格式）
    with open(train_json_path, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
        for img_name in train_data.keys():
            img_id = os.path.splitext(img_name)[0]  # 去掉.jpg后缀
            train_images.add(img_id)
    
    # 加载test图像列表（list格式）
    with open(test_json_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
        for img_name in test_data.keys():
            img_id = os.path.splitext(img_name)[0]  # 去掉.jpg后缀
            test_images.add(img_id)
    
    print(f"Train图像数量: {len(train_images)}")
    print(f"Test图像数量: {len(test_images)}")
    
    return train_images, test_images


def scan_crops_directory(crops_dir, train_images, test_images):
    """扫描crops_x4目录，收集所有crop文件信息，并按train/test分离"""
    train_pairs_data = defaultdict(lambda: defaultdict(list))
    test_pairs_data = defaultdict(lambda: defaultdict(list))
        
    # 遍历所有图像文件夹
    for img_name in os.listdir(crops_dir):
        img_dir = os.path.join(crops_dir, img_name)
        
        # 确定这个图像属于train还是test
        if img_name in train_images:
            target_pairs_data = train_pairs_data
        else:
            target_pairs_data = test_pairs_data
        
        # 遍历所有aspect ratio文件夹
        for ratio_tag in os.listdir(img_dir):
            ratio_dir = os.path.join(img_dir, ratio_tag)
            
            # 遍历该ratio下的所有crop文件
            for crop_filename in os.listdir(ratio_dir):
                
                # 构建pair
                original_image_name = f"{img_name}.jpg"
                crop_relative_path = f"{img_name}/{ratio_tag}/{crop_filename}"
                
                # 添加到对应的pairs_data
                target_pairs_data[img_name][ratio_tag].append([
                    original_image_name,
                    crop_relative_path
                ])
    
    return dict(train_pairs_data), dict(test_pairs_data)


def convert_to_regular_dict(nested_defaultdict):
    """将嵌套的defaultdict转换为常规dict"""
    result = {}
    for img_id, ratios in nested_defaultdict.items():
        result[img_id] = dict(ratios)
    return result


def save_pairs_json(pairs_data, output_dir, split_name):
    """保存pairs JSON文件"""
    
    # 转换为常规dict
    pairs_data = convert_to_regular_dict(pairs_data)
    
    # 统计信息
    total_images = len(pairs_data)
    total_pairs = sum(
        len(pairs_list) 
        for img_ratios in pairs_data.values() 
        for pairs_list in img_ratios.values()
    )
    
    print(f"\n=== {split_name.title()} 数据统计 ===")
    print(f"图像数量: {total_images}")
    print(f"总crop pairs: {total_pairs}")
    
    # 统计各个ratio的数量
    ratio_counts = defaultdict(int)
    for img_ratios in pairs_data.values():
        for ratio_tag, pairs_list in img_ratios.items():
            ratio_counts[ratio_tag] += len(pairs_list)
    
    print(f"各ratio分布:")
    for ratio_tag, count in sorted(ratio_counts.items()):
        print(f"  {ratio_tag}: {count}")
    
    # 生成输出文件名
    if total_pairs >= 1000:
        output_filename = f"{split_name}_zoomin_{total_pairs//1000}k.json"
    else:
        output_filename = f"{split_name}_zoomin_{total_pairs}.json"
    
    output_path = os.path.join(output_dir, output_filename)
    
    # 保存JSON
    print(f"保存到: {output_path}")
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(pairs_data, f, indent=2, ensure_ascii=False)
    
    print(f"{split_name.title()} 数据已保存: {output_filename}")


if __name__ == "__main__":
    crops_dir = "your_absolute_dataset_path/SACD/crops_x4"
    output_dir = "your_absolute_dataset_path/SACD/metas"
    
    print(f"=== SACD Pairs JSON Generator ===")
    print(f"Crops目录: {crops_dir}")
    print(f"输出目录: {output_dir}")
    
    # 加载train/test分割信息
    print(f"\n加载train/test分割信息...")
    train_images, test_images = load_train_test_splits()
    
    # 扫描crops目录
    print(f"\n扫描crops目录...")
    train_pairs_data, test_pairs_data = scan_crops_directory(crops_dir, train_images, test_images)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存train数据
    save_pairs_json(train_pairs_data, output_dir, "train")
    
    # 保存test数据
    save_pairs_json(test_pairs_data, output_dir, "test")
    
    print(f"\n=== 全部完成 ===")
