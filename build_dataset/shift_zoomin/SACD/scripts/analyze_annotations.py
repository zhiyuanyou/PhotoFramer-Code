#!/usr/bin/env python3
"""
分析SACD annotations目录下的JSON文件结构
"""

import json
import os
from collections import Counter, defaultdict

def analyze_sacd_annotations():
    """分析SACD annotations的JSON文件结构"""
    
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    
    print(f"=== SACD Annotations 结构分析器 ===")
    print(f"目录: {annotations_dir}")
    
    # 获取所有JSON文件
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    print(f"\n总共发现 {len(json_files)} 个JSON文件")
    
    # 存储所有keys
    all_keys = set()
    key_counts = Counter()
    key_types = defaultdict(set)
    
    # 存储示例数据
    sample_data = {}
    
    # 分析每个JSON文件
    print(f"\n开始分析JSON文件...")
    
    for i, filename in enumerate(sorted(json_files)):
        filepath = os.path.join(annotations_dir, filename)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 收集keys信息
        for key, value in data.items():
            all_keys.add(key)
            key_counts[key] += 1
            key_types[key].add(type(value).__name__)
            
            # 保存前几个文件的示例数据
            if i < 3:
                if key not in sample_data:
                    sample_data[key] = []
                sample_data[key].append(value)
        
        if (i + 1) % 20 == 0:
            print(f"  已处理 {i + 1}/{len(json_files)} 个文件")
    
    print(f"\n=== 分析结果 ===")
    print(f"发现的所有keys ({len(all_keys)}个):")
    
    for key in sorted(all_keys):
        print(f"\n📌 {key}:")
        print(f"   出现次数: {key_counts[key]}/{len(json_files)} ({key_counts[key]/len(json_files)*100:.1f}%)")
        print(f"   数据类型: {', '.join(sorted(key_types[key]))}")
        
        # 显示示例值
        if key in sample_data:
            print(f"   示例值:")
            for j, example in enumerate(sample_data[key][:3]):
                if isinstance(example, list) and len(example) > 5:
                    print(f"     [{j+1}] list长度={len(example)}, 前3个: {example[:3]}...")
                elif isinstance(example, str) and len(example) > 50:
                    print(f"     [{j+1}] {example[:50]}...")
                else:
                    print(f"     [{j+1}] {example}")
    
    # 分析坐标格式
    print(f"\n=== 坐标格式分析 ===")
    
    # 分析box的坐标格式
    box_keys = [k for k in all_keys if 'box' in k.lower()]
    
    for box_key in box_keys:
        print(f"\n🔍 {box_key} 坐标格式:")
        
        # 随机选择几个文件分析坐标
        sample_files = sorted(json_files)[:5]
        for filename in sample_files:
            filepath = os.path.join(annotations_dir, filename)
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            if box_key in data and data[box_key]:
                boxes = data[box_key]
                if isinstance(boxes, list) and boxes:
                    if isinstance(boxes[0], list) and len(boxes[0]) == 4:
                        print(f"   {filename}: {boxes[0]} (示例: [x1, y1, x2, y2] 或 [x, y, w, h])")
                        break
    
    # 分析class分布
    print(f"\n=== Class 分布 ===")
    class_counts = Counter()
    
    for filename in json_files:
        filepath = os.path.join(annotations_dir, filename)
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if 'class' in data:
            class_counts[data['class']] += 1
    
    for class_name, count in class_counts.most_common():
        print(f"   {class_name}: {count} 个文件 ({count/len(json_files)*100:.1f}%)")
    
    # 文件命名模式分析
    print(f"\n=== 文件命名模式分析 ===")
    
    # 提取文件名中的模式
    image_ids = set()
    indices = set()
    
    for filename in json_files:
        parts = filename.replace('.json', '').split('_')
        if len(parts) >= 2:
            image_id = parts[0]
            index = parts[1]
            image_ids.add(image_id)
            indices.add(index)
    
    print(f"   独特的image_id数量: {len(image_ids)}")
    print(f"   index范围: {sorted(indices)}")
    
    # 每个image_id的文件数量分布
    id_counts = defaultdict(int)
    for filename in json_files:
        image_id = filename.split('_')[0]
        id_counts[image_id] += 1
    
    count_distribution = Counter(id_counts.values())
    print(f"   每个image_id的annotation数量分布:")
    for count, num_images in sorted(count_distribution.items()):
        print(f"     {count}个annotation: {num_images}个图像")

if __name__ == "__main__":
    analyze_sacd_annotations() 