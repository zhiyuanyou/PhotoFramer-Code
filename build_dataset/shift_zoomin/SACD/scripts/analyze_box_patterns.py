#!/usr/bin/env python3
"""
分析select_from_phase2_box和crop_box的坐标模式特征
"""

import json
import os
import numpy as np
from collections import Counter

def analyze_coordinate_patterns():
    """分析坐标模式特征"""
    
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    
    print(f"=== 坐标模式特征分析 ===")
    
    select_coords = []
    crop_coords = []
    
    # 分析前50个文件
    for filename in sorted(json_files)[:50]:
        filepath = os.path.join(annotations_dir, filename)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        select_boxes = data.get('select_from_phase2_box', [])
        crop_boxes = data.get('crop_box', [])
        
        select_coords.extend(select_boxes)
        crop_coords.extend(crop_boxes)
    
    print(f"分析了 select_from_phase2_box: {len(select_coords)} 个框")
    print(f"分析了 crop_box: {len(crop_coords)} 个框")
    
    # 分析坐标的"规整度"
    print(f"\n=== 坐标规整度分析 ===")
    
    def analyze_coordinate_regularity(boxes, name):
        """分析坐标的规整度"""
        x1_coords = [box[0] for box in boxes]
        y1_coords = [box[1] for box in boxes]
        x2_coords = [box[2] for box in boxes]
        y2_coords = [box[3] for box in boxes]
        
        print(f"\n📏 {name}:")
        
        # 分析常见坐标值
        x1_counter = Counter(x1_coords)
        y1_counter = Counter(y1_coords)
        x2_counter = Counter(x2_coords)
        y2_counter = Counter(y2_coords)
        
        print(f"   最常见的x1坐标: {x1_counter.most_common(5)}")
        print(f"   最常见的y1坐标: {y1_counter.most_common(5)}")
        print(f"   最常见的x2坐标: {x2_counter.most_common(5)}")
        print(f"   最常见的y2坐标: {y2_counter.most_common(5)}")
        
        # 分析坐标是否倾向于整数倍
        def check_multiples(coords, divisor):
            multiples = sum(1 for coord in coords if coord % divisor == 0)
            return multiples / len(coords) * 100
        
        print(f"   x1坐标中64的倍数占比: {check_multiples(x1_coords, 64):.1f}%")
        print(f"   y1坐标中64的倍数占比: {check_multiples(y1_coords, 64):.1f}%")
        print(f"   x1坐标中32的倍数占比: {check_multiples(x1_coords, 32):.1f}%")
        print(f"   y1坐标中32的倍数占比: {check_multiples(y1_coords, 32):.1f}%")
        
        # 分析宽高的规整度
        widths = [box[2] - box[0] for box in boxes]
        heights = [box[3] - box[1] for box in boxes]
        
        width_counter = Counter(widths)
        height_counter = Counter(heights)
        
        print(f"   最常见的宽度: {width_counter.most_common(5)}")
        print(f"   最常见的高度: {height_counter.most_common(5)}")
        
        # 分析宽高比
        aspects = [w/h for w, h in zip(widths, heights) if h > 0]
        aspect_rounded = [round(ar, 2) for ar in aspects]
        aspect_counter = Counter(aspect_rounded)
        
        print(f"   最常见的宽高比: {aspect_counter.most_common(5)}")
    
    analyze_coordinate_regularity(select_coords, "select_from_phase2_box")
    analyze_coordinate_regularity(crop_coords, "crop_box")
    
    # 分析坐标精度
    print(f"\n=== 坐标精度对比 ===")
    
    def get_precision_stats(boxes, name):
        """获取坐标精度统计"""
        all_coords = []
        for box in boxes:
            all_coords.extend(box)
        
        # 计算坐标的"不规整度" - 看有多少非整十数
        non_round_coords = [c for c in all_coords if c % 10 != 0]
        non_round_ratio = len(non_round_coords) / len(all_coords) * 100
        
        print(f"{name}:")
        print(f"   总坐标数: {len(all_coords)}")
        print(f"   非10倍数坐标: {len(non_round_coords)} ({non_round_ratio:.1f}%)")
        print(f"   坐标范围: {min(all_coords)} - {max(all_coords)}")
        
        # 查看一些具体的非10倍数坐标示例
        unique_non_round = list(set(non_round_coords))[:10]
        print(f"   非10倍数示例: {sorted(unique_non_round)}")
    
    get_precision_stats(select_coords, "select_from_phase2_box")
    get_precision_stats(crop_coords, "crop_box")

if __name__ == "__main__":
    analyze_coordinate_patterns() 