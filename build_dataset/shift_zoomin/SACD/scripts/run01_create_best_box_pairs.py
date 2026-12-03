#!/usr/bin/env python3
"""
SACD数据集best_box对处理脚本
参考CUHKCrop的create_image_box_pairs.py实现

1. 计算与best_box同ratio的最大box，必须触及图像边缘且包含best_box
2. 计算best_box与最大box的比值，比值小于0.5则保留，大于0.5则剔除
3. 根据SACD原始分割重新组织：train+val合并为新的train，test保持不变
4. 只保留accepted数据，不保存rejected数据
5. 可视化保存与剔除的图像
"""

import json
import os
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np

def calculate_large_box(small_box, img_width, img_height):
    """计算与小box同宽高比的最大box，触及图像边缘且包含small box"""
    left, top, right, bottom = small_box
    box_w = right - left
    box_h = bottom - top
    box_ratio = box_h / box_w
    
    # 计算大box尺寸：选择能放入图像的最大尺寸
    if img_height / box_ratio <= img_width:
        # 高度铺满
        w_large = img_height / box_ratio
        h_large = img_height
    else:
        # 宽度铺满
        w_large = img_width
        h_large = img_width * box_ratio
    
    # 以图像中心为基准定位大box
    x1_large = (img_width - w_large) / 2
    y1_large = (img_height - h_large) / 2
    
    # 调整位置确保包含小box
    if left < x1_large:
        x1_large = left
    elif right > x1_large + w_large:
        x1_large = right - w_large
        
    if top < y1_large:
        y1_large = top
    elif bottom > y1_large + h_large:
        y1_large = bottom - h_large
    
    # 确保在图像范围内
    x1_large = max(0, min(x1_large, img_width - w_large))
    y1_large = max(0, min(y1_large, img_height - h_large))
    
    x2_large = x1_large + w_large
    y2_large = y1_large + h_large
    
    return [int(x1_large), int(y1_large), int(x2_large), int(y2_large)]

def calculate_area_ratio(small_box, large_box):
    """计算小box与大box的面积比值"""
    small_area = (small_box[2] - small_box[0]) * (small_box[3] - small_box[1])
    large_area = (large_box[2] - large_box[0]) * (large_box[3] - large_box[1])
    
    return small_area / large_area

def load_sacd_splits():
    """加载SACD数据集的原始分割信息"""
    
    train_json_path = 'your_absolute_dataset_path/SACD/train.json'
    val_json_path = 'your_absolute_dataset_path/SACD/val.json'
    test_json_path = 'your_absolute_dataset_path/SACD/test.json'
    
    print(f"=== 加载SACD原始分割信息 ===")
    
    # 读取原始分割文件
    with open(train_json_path, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
    
    with open(val_json_path, 'r', encoding='utf-8') as f:
        val_data = json.load(f)
    
    with open(test_json_path, 'r', encoding='utf-8') as f:
        test_data = json.load(f)
    
    # 合并train + val为新的train
    new_train_annotations = train_data['jsons'] + val_data['jsons']
    test_annotations = test_data['jsons']
    
    print(f"原始train: {len(train_data['jsons'])} 个annotation")
    print(f"原始val: {len(val_data['jsons'])} 个annotation")
    print(f"原始test: {len(test_data['jsons'])} 个annotation")
    print(f"新train (train+val): {len(new_train_annotations)} 个annotation")
    print(f"新test: {len(test_annotations)} 个annotation")
    
    # 创建annotation文件名到split的映射
    annotation_to_split = {}
    
    for ann_path in new_train_annotations:
        annotation_to_split[ann_path] = 'train'
    
    for ann_path in test_annotations:
        annotation_to_split[ann_path] = 'test'
    
    return annotation_to_split

def process_sacd_annotations(annotations_dir, images_dir, output_dir, threshold=0.5):
    """处理SACD annotations，计算best_box的large_box并过滤
    支持多个annotations，保存为list格式避免覆盖
    """
    
    print(f"\n=== SACD Best Box Pairs 处理器 (支持多Annotations) ===")
    print(f"处理阈值: 保留比值 < {threshold:.1%}")
    
    # 加载数据分割信息
    annotation_to_split = load_sacd_splits()
    
    # 获取所有annotation文件
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    print(f"\n找到 {len(json_files)} 个annotation文件")
    
    # 分别存储train和test的数据，使用defaultdict(list)支持多annotations
    from collections import defaultdict
    train_kept_data = defaultdict(list)
    test_kept_data = defaultdict(list)
    rejected_data = {}  # 仅用于可视化
    
    # 统计数据
    total_annotations = 0
    train_kept_count = 0
    test_kept_count = 0
    rejected_count = 0
    
    print(f"\n开始处理annotations...")
    
    for i, filename in enumerate(sorted(json_files)):
        # 读取annotation
        annotation_path = os.path.join(annotations_dir, filename)
        with open(annotation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取图像信息
        image_id = filename.split('_')[0]
        image_filename = f"{image_id}.jpg"
        image_path = os.path.join(images_dir, image_filename)
        
        # 读取图像尺寸
        with Image.open(image_path) as img:
            img_width, img_height = img.size
        
        # 获取best_box
        best_box = data['best_box'][0]
        
        # 获取best_box坐标
        x1, y1, x2, y2 = best_box
        
        total_annotations += 1
        
        # 计算large_box
        large_box = calculate_large_box(best_box, img_width, img_height)
        
        # 计算面积比值
        ratio = calculate_area_ratio(best_box, large_box)
        
        # 确定数据分割
        annotation_key = f"annotations/{filename}"
        split = annotation_to_split[annotation_key]
        
        # 根据比值决定保留或剔除
        if ratio < threshold:
            # 保留数据
            entry_data = {
                'pairs': [[large_box, best_box]],
                'class': split,
                'annotation_file': filename,
                'area_ratio': ratio
            }
            
            if split == 'train':
                train_kept_data[image_filename].append(entry_data)
                train_kept_count += 1
            else:  # split == 'test'
                test_kept_data[image_filename].append(entry_data)
                test_kept_count += 1
        else:
            # 剔除数据（仅用于可视化）
            rejected_key = f"{image_filename}_{filename}"
            rejected_data[rejected_key] = {
                'filename': filename,
                'image_filename': image_filename,
                'image_size': [img_width, img_height],
                'best_box': best_box,
                'large_box': large_box,
                'area_ratio': ratio,
                'class': split
            }
            rejected_count += 1
        
        if (i + 1) % 100 == 0:
            print(f"  已处理 {i + 1}/{len(json_files)} 个文件")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 计算总pairs数量
    train_total_pairs = sum(len(pairs_list) for pairs_list in train_kept_data.values())
    test_total_pairs = sum(len(pairs_list) for pairs_list in test_kept_data.values())
    
    # 保存train数据
    train_output_path = os.path.join(output_dir, f'train_boxes_zoomin_small{threshold}_{train_total_pairs}.json')
    with open(train_output_path, 'w', encoding='utf-8') as f:
        json.dump(dict(train_kept_data), f, indent=2)
    
    # 保存test数据
    test_output_path = os.path.join(output_dir, f'test_boxes_zoomin_small{threshold}_{test_total_pairs}.json')
    with open(test_output_path, 'w', encoding='utf-8') as f:
        json.dump(dict(test_kept_data), f, indent=2)
    
    # 统计结果
    # 统计多annotation情况
    train_multi_count = sum(1 for pairs_list in train_kept_data.values() if len(pairs_list) > 1)
    test_multi_count = sum(1 for pairs_list in test_kept_data.values() if len(pairs_list) > 1)
    
    print(f"\n=== 处理结果 ===")
    print(f"总处理annotations: {total_annotations}")
    print(f"Train保留图像数: {len(train_kept_data)} (其中{train_multi_count}张有多个annotations)")
    print(f"Train保留pairs数: {train_total_pairs}")
    print(f"Test保留图像数: {len(test_kept_data)} (其中{test_multi_count}张有多个annotations)")
    print(f"Test保留pairs数: {test_total_pairs}")
    print(f"总保留图像数: {len(train_kept_data) + len(test_kept_data)}")
    print(f"总保留pairs数: {train_total_pairs + test_total_pairs}")
    print(f"剔除annotations数: {rejected_count}")
    print(f"Pairs保留率: {(train_total_pairs + test_total_pairs)/total_annotations*100:.1f}%")
    
    if train_kept_data:
        train_ratios = [data['area_ratio'] for pairs_list in train_kept_data.values() for data in pairs_list]
        print(f"Train平均保留比值: {np.mean(train_ratios)*100:.1f}%")
    
    if test_kept_data:
        test_ratios = [data['area_ratio'] for pairs_list in test_kept_data.values() for data in pairs_list]
        print(f"Test平均保留比值: {np.mean(test_ratios)*100:.1f}%")
    
    print()
    print(f"✓ Train数据已保存到: {train_output_path}")
    print(f"✓ Test数据已保存到: {test_output_path}")
    
    return train_kept_data, test_kept_data, rejected_data

def visualize_filtering_results(train_kept_data, test_kept_data, rejected_data, images_dir, output_dir, num_samples=8):
    """可视化保留和剔除的图像"""
    
    print(f"\n=== 可视化过滤结果 ===")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 设置matplotlib
    plt.rcParams['font.size'] = 9
    plt.rcParams['figure.dpi'] = 100
    
    # 合并train和test的accepted数据，展开list格式
    accepted_data = {}
    for image_name, pairs_list in train_kept_data.items():
        for i, data in enumerate(pairs_list):
            key = f"{image_name}_{i+1}" if len(pairs_list) > 1 else image_name
            # 添加原始图像文件名到data中
            data_with_image = data.copy()
            data_with_image['image_filename'] = image_name
            accepted_data[key] = data_with_image
    
    for image_name, pairs_list in test_kept_data.items():
        for i, data in enumerate(pairs_list):
            key = f"{image_name}_{i+1}" if len(pairs_list) > 1 else image_name
            # 添加原始图像文件名到data中
            data_with_image = data.copy()
            data_with_image['image_filename'] = image_name
            accepted_data[key] = data_with_image
    
    # 可视化accepted的图像
    if accepted_data:
        print(f"可视化 {min(num_samples, len(accepted_data))} 个ACCEPTED图像...")
        
        accepted_items = list(accepted_data.items())
        sampled_accepted = random.sample(accepted_items, min(num_samples, len(accepted_items)))
        
        for i, (key, data) in enumerate(sampled_accepted):
            visualize_single_result(
                data['image_filename'], data, images_dir, output_dir,
                f"accepted_{i+1:02d}", "ACCEPTED", "green"
            )
    
    # 可视化rejected的图像
    if rejected_data:
        print(f"可视化 {min(num_samples, len(rejected_data))} 个REJECTED图像...")
        
        rejected_items = list(rejected_data.items())
        sampled_rejected = random.sample(rejected_items, min(num_samples, len(rejected_items)))
        
        for i, (rejected_key, data) in enumerate(sampled_rejected):
            # 转换rejected数据格式
            converted_data = {
                'pairs': [[data['large_box'], data['best_box']]],
                'class': data['class'],
                'area_ratio': data['area_ratio']
            }
            
            visualize_single_result(
                data['image_filename'], converted_data, images_dir, output_dir,
                f"rejected_{i+1:02d}", "REJECTED", "red"
            )
    
    print(f"✓ 可视化完成，输出目录: {output_dir}")

def visualize_single_result(image_filename, data, images_dir, output_dir, prefix, status, color):
    """可视化单个结果"""
    
    image_path = os.path.join(images_dir, image_filename)
    
    # 读取图像
    image = Image.open(image_path)
    img_width, img_height = image.size
    
    # 获取boxes
    large_box, best_box = data['pairs'][0]
    area_ratio = data.get('area_ratio', 0)
    
    # 创建可视化
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # 左图：原图 + 框标注
    ax1.imshow(image)
    ax1.set_xlim(0, img_width)
    ax1.set_ylim(img_height, 0)
    
    # 绘制large_box (蓝色)
    x1, y1, x2, y2 = large_box
    rect_large = patches.Rectangle(
        (x1, y1), x2-x1, y2-y1,
        linewidth=2, edgecolor='blue', facecolor='blue', alpha=0.2,
        label='Large Box'
    )
    ax1.add_patch(rect_large)
    
    # 绘制best_box (颜色根据状态)
    x1, y1, x2, y2 = best_box
    rect_best = patches.Rectangle(
        (x1, y1), x2-x1, y2-y1,
        linewidth=3, edgecolor=color, facecolor='none',
        label=f'Best Box ({status})'
    )
    ax1.add_patch(rect_best)
    
    ax1.set_title(f'{status}: {image_filename}\nRatio: {area_ratio:.3f}', 
                 fontsize=11, weight='bold', color=color)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.axis('off')
    
    # 右图：best_box裁剪结果
    x1, y1, x2, y2 = best_box
    cropped_image = image.crop((x1, y1, x2, y2))
    ax2.imshow(cropped_image)
    ax2.set_title(f'Best Box Crop\n{x2-x1}×{y2-y1} pixels', 
                 fontsize=10, weight='bold')
    ax2.axis('off')
    
    # 保存
    output_filename = f"{prefix}_{image_filename}"
    output_path = os.path.join(output_dir, output_filename)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
               facecolor='white', edgecolor='none')
    plt.close()

def analyze_results(train_kept_data, test_kept_data, rejected_data):
    """分析处理结果"""
    
    print(f"\n=== 结果分析 ===")
    
    # 总体统计
    total_kept = len(train_kept_data) + len(test_kept_data)
    total_rejected = len(rejected_data)
    total_all = total_kept + total_rejected
    
    print(f"总体统计:")
    print(f"  Train保留: {len(train_kept_data)} ({len(train_kept_data)/total_all*100:.1f}%)")
    print(f"  Test保留: {len(test_kept_data)} ({len(test_kept_data)/total_all*100:.1f}%)")
    print(f"  总保留: {total_kept} ({total_kept/total_all*100:.1f}%)")
    print(f"  总剔除: {total_rejected} ({total_rejected/total_all*100:.1f}%)")
    
    # 比值分析
    if train_kept_data:
        train_ratios = [data['area_ratio'] for pairs_list in train_kept_data.values() for data in pairs_list]
        print(f"\nTrain保留数据比值统计:")
        print(f"  平均: {np.mean(train_ratios):.3f}")
        print(f"  最小: {np.min(train_ratios):.3f}")
        print(f"  最大: {np.max(train_ratios):.3f}")
        print(f"  中位数: {np.median(train_ratios):.3f}")
    
    if test_kept_data:
        test_ratios = [data['area_ratio'] for pairs_list in test_kept_data.values() for data in pairs_list]
        print(f"\nTest保留数据比值统计:")
        print(f"  平均: {np.mean(test_ratios):.3f}")
        print(f"  最小: {np.min(test_ratios):.3f}")
        print(f"  最大: {np.max(test_ratios):.3f}")
        print(f"  中位数: {np.median(test_ratios):.3f}")

def main():
    """主函数"""
    
    # 设置路径
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    images_dir = 'your_absolute_dataset_path/SACD/images'
    output_dir = 'your_absolute_dataset_path/SACD/metas'
    visualization_dir = 'your_absolute_dataset_path/SACD/vis_filter_area0.5'
    
    # 设置随机种子
    random.seed(42)
    
    # 处理数据
    train_kept_data, test_kept_data, rejected_data = process_sacd_annotations(
        annotations_dir, images_dir, output_dir, threshold=0.5
    )
    
    # 分析结果
    analyze_results(train_kept_data, test_kept_data, rejected_data)
    
    # 可视化结果
    visualize_filtering_results(
        train_kept_data, test_kept_data, rejected_data, 
        images_dir, visualization_dir, num_samples=10
    )

if __name__ == "__main__":
    main() 