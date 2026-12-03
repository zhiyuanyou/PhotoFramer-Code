#!/usr/bin/env python3
"""
分析SACD数据集中select_from_phase2_box和crop_box的区别
"""

import json
import os
import numpy as np
from collections import defaultdict

def analyze_box_differences():
    """分析select_from_phase2_box和crop_box的差异"""
    
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    
    print(f"=== select_from_phase2_box vs crop_box 对比分析 ===")
    
    # 获取所有JSON文件
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    print(f"分析文件数量: {len(json_files)}")
    
    # 统计数据
    stats = {
        'select_counts': [],
        'crop_counts': [],
        'overlaps': [],
        'identical_pairs': 0,
        'examples': []
    }
    
    print(f"\n开始详细分析...")
    
    for i, filename in enumerate(sorted(json_files)[:20]):  # 先分析前20个文件
        filepath = os.path.join(annotations_dir, filename)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        select_boxes = data.get('select_from_phase2_box', [])
        crop_boxes = data.get('crop_box', [])
        
        stats['select_counts'].append(len(select_boxes))
        stats['crop_counts'].append(len(crop_boxes))
        
        # 检查重叠情况
        overlap_count = 0
        for crop_box in crop_boxes:
            if crop_box in select_boxes:
                overlap_count += 1
        
        stats['overlaps'].append(overlap_count)
        
        # 检查是否完全相同
        if set(map(tuple, select_boxes)) == set(map(tuple, crop_boxes)):
            stats['identical_pairs'] += 1
        
        # 保存前几个详细示例
        if i < 5:
            stats['examples'].append({
                'filename': filename,
                'select_from_phase2_box': select_boxes,
                'crop_box': crop_boxes,
                'select_count': len(select_boxes),
                'crop_count': len(crop_boxes),
                'overlap_count': overlap_count
            })
        
        if (i + 1) % 5 == 0:
            print(f"  已分析 {i + 1} 个文件")
    
    # 打印统计结果
    print(f"\n=== 统计结果 ===")
    print(f"select_from_phase2_box 框数量范围: {min(stats['select_counts'])} - {max(stats['select_counts'])}")
    print(f"select_from_phase2_box 平均框数量: {np.mean(stats['select_counts']):.1f}")
    
    print(f"crop_box 框数量范围: {min(stats['crop_counts'])} - {max(stats['crop_counts'])}")
    print(f"crop_box 平均框数量: {np.mean(stats['crop_counts']):.1f}")
    
    print(f"重叠框数量范围: {min(stats['overlaps'])} - {max(stats['overlaps'])}")
    print(f"平均重叠框数量: {np.mean(stats['overlaps']):.1f}")
    
    print(f"完全相同的pairs: {stats['identical_pairs']}/{len(stats['select_counts'])}")
    
    # 打印详细示例
    print(f"\n=== 详细示例分析 ===")
    
    for i, example in enumerate(stats['examples']):
        print(f"\n📋 示例 {i+1}: {example['filename']}")
        print(f"   select_from_phase2_box 数量: {example['select_count']}")
        print(f"   crop_box 数量: {example['crop_count']}")
        print(f"   重叠框数量: {example['overlap_count']}")
        
        print(f"   select_from_phase2_box:")
        for j, box in enumerate(example['select_from_phase2_box']):
            print(f"     [{j+1}] {box}")
        
        print(f"   crop_box:")
        for j, box in enumerate(example['crop_box']):
            in_select = box in example['select_from_phase2_box']
            marker = "✓" if in_select else "✗"
            print(f"     [{j+1}] {box} {marker}")
    
    # 分析坐标范围和精度
    print(f"\n=== 坐标精度分析 ===")
    
    select_coords = []
    crop_coords = []
    
    for example in stats['examples']:
        for box in example['select_from_phase2_box']:
            select_coords.extend(box)
        for box in example['crop_box']:
            crop_coords.extend(box)
    
    print(f"select_from_phase2_box 坐标范围: {min(select_coords)} - {max(select_coords)}")
    print(f"crop_box 坐标范围: {min(crop_coords)} - {max(crop_coords)}")
    
    # 检查坐标是否为整数
    select_integers = all(isinstance(coord, int) for coord in select_coords)
    crop_integers = all(isinstance(coord, int) for coord in crop_coords)
    
    print(f"select_from_phase2_box 是否都是整数: {select_integers}")
    print(f"crop_box 是否都是整数: {crop_integers}")

def analyze_coordinate_format():
    """分析坐标格式是[x1,y1,x2,y2]还是[x,y,w,h]"""
    
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    
    print(f"\n=== 坐标格式验证 ===")
    
    # 分析前几个文件的坐标特征
    for filename in sorted(json_files)[:3]:
        filepath = os.path.join(annotations_dir, filename)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        print(f"\n📁 {filename}:")
        
        # 分析select_from_phase2_box
        select_boxes = data.get('select_from_phase2_box', [])
        if select_boxes:
            box = select_boxes[0]  # 取第一个框
            x1, y1, x2, y2 = box
            
            print(f"   select_from_phase2_box[0]: {box}")
            print(f"   假设[x1,y1,x2,y2]: 宽度={x2-x1}, 高度={y2-y1}")
            print(f"   假设[x,y,w,h]: 宽度={x2}, 高度={y2}")
            
            # 检查哪种解释更合理
            if x2 > x1 and y2 > y1 and x2-x1 < 1000 and y2-y1 < 1000:
                print(f"   → 可能是 [x1,y1,x2,y2] 格式")
            elif x2 < 1000 and y2 < 1000:
                print(f"   → 可能是 [x,y,w,h] 格式")
        
        # 分析crop_box
        crop_boxes = data.get('crop_box', [])
        if crop_boxes:
            box = crop_boxes[0]  # 取第一个框
            x1, y1, x2, y2 = box
            
            print(f"   crop_box[0]: {box}")
            print(f"   假设[x1,y1,x2,y2]: 宽度={x2-x1}, 高度={y2-y1}")
            print(f"   假设[x,y,w,h]: 宽度={x2}, 高度={y2}")
            
            # 检查哪种解释更合理
            if x2 > x1 and y2 > y1 and x2-x1 < 1000 and y2-y1 < 1000:
                print(f"   → 可能是 [x1,y1,x2,y2] 格式")
            elif x2 < 1000 and y2 < 1000:
                print(f"   → 可能是 [x,y,w,h] 格式")

if __name__ == "__main__":
    analyze_box_differences()
    analyze_coordinate_format() 