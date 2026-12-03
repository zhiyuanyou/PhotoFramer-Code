#!/usr/bin/env python3
"""
分析select_from_phase2_box和crop_box的面积分布和重合度
"""

import json
import os
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
from scipy import stats

def calculate_area(box):
    """计算框的面积"""
    x1, y1, x2, y2 = box
    return (x2 - x1) * (y2 - y1)

def analyze_area_overlap():
    """分析两种框的面积重合度"""
    
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    
    print(f"=== 面积分布重合度分析 ===")
    
    select_areas = []
    crop_areas = []
    
    # 按文件统计面积分布
    file_area_stats = []
    
    # 分析前100个文件
    for i, filename in enumerate(sorted(json_files)[:100]):
        filepath = os.path.join(annotations_dir, filename)
        
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        select_boxes = data.get('select_from_phase2_box', [])
        crop_boxes = data.get('crop_box', [])
        
        # 计算面积
        file_select_areas = [calculate_area(box) for box in select_boxes]
        file_crop_areas = [calculate_area(box) for box in crop_boxes]
        
        select_areas.extend(file_select_areas)
        crop_areas.extend(file_crop_areas)
        
        # 记录每个文件的面积统计
        file_stats = {
            'filename': filename,
            'select_areas': file_select_areas,
            'crop_areas': file_crop_areas,
            'select_min': min(file_select_areas) if file_select_areas else 0,
            'select_max': max(file_select_areas) if file_select_areas else 0,
            'select_mean': np.mean(file_select_areas) if file_select_areas else 0,
            'crop_min': min(file_crop_areas) if file_crop_areas else 0,
            'crop_max': max(file_crop_areas) if file_crop_areas else 0,
            'crop_mean': np.mean(file_crop_areas) if file_crop_areas else 0,
        }
        file_area_stats.append(file_stats)
        
        if (i + 1) % 20 == 0:
            print(f"  已分析 {i + 1} 个文件")
    
    print(f"\n总计分析:")
    print(f"  select_from_phase2_box: {len(select_areas)} 个框")
    print(f"  crop_box: {len(crop_areas)} 个框")
    
    # 基本统计
    print(f"\n=== 面积基本统计 ===")
    
    print(f"select_from_phase2_box:")
    print(f"  面积范围: {min(select_areas):,} - {max(select_areas):,}")
    print(f"  平均面积: {np.mean(select_areas):,.0f}")
    print(f"  中位数面积: {np.median(select_areas):,.0f}")
    print(f"  标准差: {np.std(select_areas):,.0f}")
    
    print(f"\ncrop_box:")
    print(f"  面积范围: {min(crop_areas):,} - {max(crop_areas):,}")
    print(f"  平均面积: {np.mean(crop_areas):,.0f}")
    print(f"  中位数面积: {np.median(crop_areas):,.0f}")
    print(f"  标准差: {np.std(crop_areas):,.0f}")
    
    # 分析面积分布的重叠度
    print(f"\n=== 面积分布重叠分析 ===")
    
    # 创建面积区间
    min_area = min(min(select_areas), min(crop_areas))
    max_area = max(max(select_areas), max(crop_areas))
    
    # 分为20个区间
    bins = np.linspace(min_area, max_area, 21)
    
    select_hist, _ = np.histogram(select_areas, bins=bins)
    crop_hist, _ = np.histogram(crop_areas, bins=bins)
    
    # 计算分布重叠度 (使用交集除以并集)
    overlap_intersection = np.minimum(select_hist, crop_hist).sum()
    overlap_union = np.maximum(select_hist, crop_hist).sum()
    overlap_ratio = overlap_intersection / overlap_union if overlap_union > 0 else 0
    
    print(f"面积分布重叠度 (Jaccard相似度): {overlap_ratio:.3f}")
    
    # 使用KS检验比较分布
    ks_statistic, ks_p_value = stats.ks_2samp(select_areas, crop_areas)
    print(f"KS检验: 统计量={ks_statistic:.3f}, p值={ks_p_value:.3e}")
    if ks_p_value < 0.05:
        print("  → 两个分布显著不同")
    else:
        print("  → 两个分布无显著差异")
    
    # 分析每个文件内部的面积重叠
    print(f"\n=== 单文件内面积重叠分析 ===")
    
    within_file_overlaps = []
    
    for file_stat in file_area_stats[:10]:  # 分析前10个文件
        select_set = set(file_stat['select_areas'])
        crop_set = set(file_stat['crop_areas'])
        
        # 计算面积值的直接重叠
        exact_overlap = len(select_set & crop_set)
        
        # 计算近似重叠 (允许5%误差)
        approx_overlap = 0
        for crop_area in file_stat['crop_areas']:
            for select_area in file_stat['select_areas']:
                if abs(crop_area - select_area) / max(crop_area, select_area) < 0.05:
                    approx_overlap += 1
                    break
        
        overlap_info = {
            'filename': file_stat['filename'],
            'exact_overlap': exact_overlap,
            'approx_overlap': approx_overlap,
            'crop_count': len(file_stat['crop_areas']),
            'select_count': len(file_stat['select_areas']),
            'approx_ratio': approx_overlap / len(file_stat['crop_areas']) if file_stat['crop_areas'] else 0
        }
        within_file_overlaps.append(overlap_info)
        
        print(f"{file_stat['filename']}:")
        print(f"  精确面积重叠: {exact_overlap}/{len(file_stat['crop_areas'])}")
        print(f"  近似面积重叠(±5%): {approx_overlap}/{len(file_stat['crop_areas'])} ({overlap_info['approx_ratio']:.1%})")
    
    # 总体统计
    avg_approx_ratio = np.mean([info['approx_ratio'] for info in within_file_overlaps])
    print(f"\n平均近似面积重叠率: {avg_approx_ratio:.1%}")
    
    # 分析面积分布的常见值
    print(f"\n=== 常见面积值分析 ===")
    
    # 四舍五入到千位，看看常见面积
    select_areas_rounded = [round(area, -3) for area in select_areas]
    crop_areas_rounded = [round(area, -3) for area in crop_areas]
    
    select_counter = Counter(select_areas_rounded)
    crop_counter = Counter(crop_areas_rounded)
    
    print(f"select_from_phase2_box 最常见面积(千位):")
    for area, count in select_counter.most_common(10):
        print(f"  {area:,}: {count} 次 ({count/len(select_areas)*100:.1f}%)")
    
    print(f"\ncrop_box 最常见面积(千位):")
    for area, count in crop_counter.most_common(10):
        print(f"  {area:,}: {count} 次 ({count/len(crop_areas)*100:.1f}%)")
    
    # 找出共同的常见面积
    common_areas = set(select_counter.keys()) & set(crop_counter.keys())
    print(f"\n共同的常见面积值: {len(common_areas)} 个")
    
    common_area_stats = []
    for area in common_areas:
        select_freq = select_counter[area] / len(select_areas) * 100
        crop_freq = crop_counter[area] / len(crop_areas) * 100
        common_area_stats.append((area, select_freq, crop_freq, abs(select_freq - crop_freq)))
    
    # 按频率差异排序
    common_area_stats.sort(key=lambda x: x[3])
    
    print(f"频率最相近的共同面积值 (前5个):")
    for area, select_freq, crop_freq, diff in common_area_stats[:5]:
        print(f"  {area:,}: select {select_freq:.1f}%, crop {crop_freq:.1f}%, 差异 {diff:.1f}%")

if __name__ == "__main__":
    analyze_area_overlap() 