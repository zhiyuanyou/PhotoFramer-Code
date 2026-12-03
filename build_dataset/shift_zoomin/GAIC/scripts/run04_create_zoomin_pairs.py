#!/usr/bin/env python3
import glob
import json
import os
import re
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

def split_relative(img_path):
    """Return <split>/<filename> for a released GAIC image path."""
    filename = os.path.basename(img_path)
    split = os.path.basename(os.path.dirname(img_path))
    if split not in {"train", "val", "test"}:
        raise ValueError(f"GAIC image path has no split: {img_path}")
    return f"{split}/{filename}"


def calculate_area_ratio(small_box, large_box):
    """计算小box与大box的面积比值"""
    small_area = (small_box[2] - small_box[0]) * (small_box[3] - small_box[1])
    large_area = (large_box[2] - large_box[0]) * (large_box[3] - large_box[1])
    
    return small_area / large_area

def parse_crop_filename(crop_filename):
    """从crop文件名解析box坐标和mos分数
    
    例如: 210333/16x9/210333_x4_16x9_box-43-28-811-480_mos2.14.jpg
    返回: box坐标[left, top, right, bottom], mos分数
    """
    # 解析box坐标: box-left-top-right-bottom
    box_match = re.search(r'box-(\d+)-(\d+)-(\d+)-(\d+)', crop_filename)
    left, top, right, bottom = map(int, box_match.groups())
    
    # 解析mos分数
    mos_match = re.search(r'mos([\d.]+)\.(jpg|png)', crop_filename)
    if mos_match:
        mos_score = float(mos_match.group(1))
    else:
        mos_match = re.search(r'mos([\d.]+)_rot([\-0-9.]+)\.(jpg|png)', crop_filename)
        assert mos_match, f"Invalid crop filename: {crop_filename}"
        mos_score = float(mos_match.group(1))
    
    return [left, top, right, bottom], mos_score


def load_gaic_data(json_path, crop_dir):
    """加载GAIC原始数据并过滤mos>=4.0的crops（去重）"""
    
    print(f"=== 加载GAIC原始数据 ===")
    print(f"JSON路径: {json_path}")
    
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"总计metadata条目数量: {len(data)}")
    
    # 统计所有crops和符合条件的crops
    total_crops = len(data)
    high_quality_crops = []
    processed_crops = set()  # 用于去重
    
    for meta in data:
        # 提取metadata信息
        img_path = meta["image"]
        img_name = os.path.splitext(os.path.basename(img_path))[0]
        image_rel = split_relative(img_path)
        
        x1, y1, x2, y2 = meta["box"]
        ratio_tag = meta["ratio_tag"]
        mos = meta["mos_norm_global"]
        
        # 构造crop文件路径
        crop_name = f"{img_name}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}*.jpg"
        crop_path = os.path.join(img_name, ratio_tag, crop_name)
        crop_paths = glob.glob(os.path.join(crop_dir, crop_path))
        assert len(crop_paths) == 1, f"Crop not found: {crop_path}"
        crop_path = crop_paths[0].replace(crop_dir, "")
        crop_file = crop_path[1:] if crop_path.startswith("/") else crop_path
        
        # 检查是否已经处理过这个crop
        if crop_file in processed_crops:
            continue
        
        processed_crops.add(crop_file)
        
        if mos >= 4.0:
            high_quality_crops.append({
                'image_id': img_name,
                'image_rel': image_rel,
                'crop_file': crop_file,
                'box_coords': [x1, y1, x2, y2],  # [left, top, right, bottom]
                'mos_score': mos,
                'aspect_ratio': ratio_tag  # 已经包含后缀了
            })
    
    unique_crops = len(processed_crops)
    print(f"总crops数量: {total_crops} (包含重复)")
    print(f"去重后crops数量: {unique_crops}")
    print(f"重复率: {((total_crops - unique_crops) / total_crops * 100):.1f}%")
    print(f"mos>=4.0的crops数量: {len(high_quality_crops)} ({len(high_quality_crops)/unique_crops*100:.1f}% of unique crops)")
    
    if high_quality_crops:
        mos_scores = [crop['mos_score'] for crop in high_quality_crops]
        print(f"mos分数统计:")
        print(f"  平均: {np.mean(mos_scores):.3f}")
        print(f"  最小: {np.min(mos_scores):.3f}")
        print(f"  最大: {np.max(mos_scores):.3f}")
        print(f"  中位数: {np.median(mos_scores):.3f}")
    
    return high_quality_crops

def process_gaic_crops(high_quality_crops, images_dir, hr_dir, output_dir, output_filename_template, threshold=0.57):
    """处理GAIC crops，计算large boxes并过滤
    
    Args:
        output_filename_template (str): 输出文件名模板，使用{num}占位符，如"train_zoomin_pairs_{num}.json"
    """
    
    print(f"\n=== 处理GAIC Crops ===")
    print(f"处理{len(high_quality_crops)}个高质量crops")
    print(f"过滤阈值: area_ratio < {threshold}")
    
    kept_pairs_count = 0
    kept_data_by_image = {}  # image_name -> aspect_ratio -> pairs (for saving)
    kept_data_for_viz = {}   # image_name -> data (for visualization)
    rejected_data = {}
    
    failed_count = 0
    
    for i, crop_data in enumerate(high_quality_crops):
        image_id = crop_data['image_id']
        box_coords = crop_data['box_coords']  # [left, top, right, bottom]
        mos_score = crop_data['mos_score']
        crop_file = crop_data['crop_file']
        aspect_ratio = crop_data['aspect_ratio']
        
        # 低分辨率图和超分图使用同一个 <split>/<filename>。
        image_rel = crop_data['image_rel']
        image_path = os.path.join(images_dir, image_rel)
        sr_path = os.path.join(hr_dir, image_rel)
        if not os.path.isfile(sr_path):
            raise FileNotFoundError(f"Super-resolution image not found: {sr_path}")
        with Image.open(image_path) as img:
            img_width, img_height = img.size
        
        # 计算large box
        large_box = calculate_large_box(box_coords, img_width, img_height)
        
        # 计算面积比值
        area_ratio = calculate_area_ratio(box_coords, large_box)
        
        # 决定保留或剔除
        if area_ratio < threshold:
            # 按原格式组织：image_name -> aspect_ratio -> pairs
            if image_id not in kept_data_by_image:
                kept_data_by_image[image_id] = {}
            
            if aspect_ratio not in kept_data_by_image[image_id]:
                kept_data_by_image[image_id][aspect_ratio] = []
            
            # [results_x4 相对路径, crop 相对路径]，例如 train/name.jpg。
            pair = [image_rel, crop_file]
            kept_data_by_image[image_id][aspect_ratio].append(pair)
            
            # 保存可视化数据
            viz_key = f"{image_id}_{aspect_ratio}_{len(kept_data_by_image[image_id][aspect_ratio])}"
            kept_data_for_viz[viz_key] = {
                'pairs': [large_box, box_coords],
                'area_ratio': area_ratio,
                'mos_score': mos_score,
                'aspect_ratio': aspect_ratio,
                'crop_file': crop_file,
                'image_filename': image_rel
            }
            
            kept_pairs_count += 1
        else:
            # 保留rejected数据用于可视化
            if image_rel not in rejected_data:
                rejected_data[image_rel] = []
            rejected_data[image_rel].append({
                'pairs': [large_box, box_coords],
                'area_ratio': area_ratio,
                'mos_score': mos_score,
                'aspect_ratio': aspect_ratio,
                'crop_file': crop_file
            })
        
        if (i + 1) % 50 == 0:
            print(f"  已处理 {i + 1}/{len(high_quality_crops)} 个crops")
    
    print(f"\n处理完成:")
    successful_crops = len(high_quality_crops) - failed_count
    print(f"  成功处理: {successful_crops}/{len(high_quality_crops)} crops")
    if failed_count > 0:
        print(f"  失败/跳过: {failed_count} crops (图像文件问题)")
    print(f"  保留: {kept_pairs_count} ({kept_pairs_count/successful_crops*100:.1f}% of successful)")
    print(f"  剔除: {sum(len(v) for v in rejected_data.values())} ({(successful_crops-kept_pairs_count)/successful_crops*100:.1f}% of successful)")
    
    # 保存kept数据 - 原格式：image_name -> aspect_ratio -> pairs
    if kept_pairs_count >= 1000:
        num_str = f"{round(kept_pairs_count/1000)}k"
    else:
        num_str = str(kept_pairs_count)
    
    output_filename = output_filename_template.format(num=num_str)
    output_path = os.path.join(output_dir, output_filename)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(kept_data_by_image, f, indent=2, ensure_ascii=False)
    
    print(f"✓ 已保存kept数据到: {output_path}")
    print(f"✓ 保存了 {kept_pairs_count} 对图像pairs")
    print(f"✓ 涉及 {len(kept_data_by_image)} 张原图")
    
    return kept_data_by_image, kept_data_for_viz, rejected_data

def visualize_single_result(image_filename, data, images_dir, output_dir, 
                          prefix, status, color):
    """可视化单个结果"""
    
    # 读取图像
    image_path = os.path.join(images_dir, image_filename)
    with Image.open(image_path) as img:
        image = img.convert('RGB')
        img_width, img_height = img.size
    
    # 提取数据
    large_box, small_box = data['pairs']
    area_ratio = data['area_ratio']
    mos_score = data['mos_score']
    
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
    
    # 绘制small_box (颜色根据状态)
    x1, y1, x2, y2 = small_box
    rect_small = patches.Rectangle(
        (x1, y1), x2-x1, y2-y1,
        linewidth=3, edgecolor=color, facecolor='none',
        label=f'Crop Box ({status})'
    )
    ax1.add_patch(rect_small)
    
    ax1.set_title(f'{status}: {image_filename}\nRatio: {area_ratio:.3f} | MOS: {mos_score:.2f}', 
                 fontsize=11, weight='bold', color=color)
    ax1.legend(loc='upper right', fontsize=8)
    ax1.axis('off')
    
    # 右图：small_box裁剪结果
    x1, y1, x2, y2 = small_box
    cropped_image = image.crop((x1, y1, x2, y2))
    ax2.imshow(cropped_image)
    ax2.set_title(f'Crop Box Result\n{x2-x1}×{y2-y1} pixels', 
                 fontsize=10, weight='bold')
    ax2.axis('off')
    
    # 保存
    output_filename = f"{prefix}_{os.path.basename(image_filename)}"
    output_path = os.path.join(output_dir, output_filename)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight', 
               facecolor='white', edgecolor='none')
    plt.close()

def visualize_filtering_results(kept_data_by_image, kept_data_for_viz, rejected_data, images_dir, output_dir, num_samples=10):
    """可视化过滤结果"""
    
    print(f"\n=== 可视化过滤结果 ===")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 可视化accepted的图像
    if kept_data_for_viz:
        print(f"可视化 {min(num_samples, len(kept_data_for_viz))} 个ACCEPTED图像...")
        
        kept_items = list(kept_data_for_viz.items())
        sampled_kept = random.sample(kept_items, min(num_samples, len(kept_items)))
        
        for i, (viz_key, data) in enumerate(sampled_kept):
            image_filename = data['image_filename']
            visualize_single_result(
                image_filename, data, images_dir, output_dir,
                f"accepted_{i+1:02d}", "ACCEPTED", "green"
            )
    
    # 可视化rejected的图像
    if rejected_data:
        # 展开rejected_data（每个image可能有多个rejected crops）
        all_rejected = []
        for image_filename, rejected_list in rejected_data.items():
            for data in rejected_list:
                all_rejected.append((image_filename, data))
        
        if all_rejected:
            print(f"可视化 {min(num_samples, len(all_rejected))} 个REJECTED图像...")
            
            sampled_rejected = random.sample(all_rejected, min(num_samples, len(all_rejected)))
            
            for i, (image_filename, data) in enumerate(sampled_rejected):
                visualize_single_result(
                    image_filename, data, images_dir, output_dir,
                    f"rejected_{i+1:02d}", "REJECTED", "red"
                )
    
    print(f"✓ 可视化完成，保存到: {output_dir}")

def analyze_results(kept_data_by_image, rejected_data):
    """分析处理结果"""
    
    print(f"\n=== 结果分析 ===")
    
    # 统计总的pairs数量
    total_kept = 0
    for image_name, ratios in kept_data_by_image.items():
        for aspect_ratio, pairs in ratios.items():
            total_kept += len(pairs)
    
    total_rejected = sum(len(v) for v in rejected_data.values())
    total_all = total_kept + total_rejected
    
    print(f"总体统计:")
    print(f"  保留: {total_kept} ({total_kept/total_all*100:.1f}%)")
    print(f"  剔除: {total_rejected} ({total_rejected/total_all*100:.1f}%)")
    
    # 统计不同原图和宽高比的pairs数量
    original_images_stats = {}
    aspect_ratio_stats = {}
    
    for image_name, ratios in kept_data_by_image.items():
        total_pairs_for_image = 0
        for aspect_ratio, pairs in ratios.items():
            pair_count = len(pairs)
            total_pairs_for_image += pair_count
            
            # 统计宽高比
            if aspect_ratio not in aspect_ratio_stats:
                aspect_ratio_stats[aspect_ratio] = 0
            aspect_ratio_stats[aspect_ratio] += pair_count
        
        original_images_stats[image_name] = total_pairs_for_image
    
    print(f"\n保留数据统计:")
    print(f"  涉及原图数量: {len(original_images_stats)}")
    print(f"  平均每张原图的crops: {np.mean(list(original_images_stats.values())):.1f}")
    print(f"  最多crops的原图: {max(original_images_stats.values())}")
    print(f"  最少crops的原图: {min(original_images_stats.values())}")
    
    print(f"\n宽高比分布:")
    for aspect_ratio, count in sorted(aspect_ratio_stats.items(), key=lambda x: x[1], reverse=True):
        print(f"  {aspect_ratio}: {count} 对 ({count/total_kept*100:.1f}%)")
    
    # 分析rejected数据
    if rejected_data:
        all_rejected = []
        for rejected_list in rejected_data.values():
            all_rejected.extend(rejected_list)
        
        if all_rejected:
            rejected_ratios = [data['area_ratio'] for data in all_rejected]
            rejected_mos = [data['mos_score'] for data in all_rejected]
            print(f"\n剔除数据统计:")
            print(f"  Area Ratio - 平均: {np.mean(rejected_ratios):.3f}, 最小: {np.min(rejected_ratios):.3f}, 最大: {np.max(rejected_ratios):.3f}")
            print(f"  MOS Score - 平均: {np.mean(rejected_mos):.3f}, 最小: {np.min(rejected_mos):.3f}, 最大: {np.max(rejected_mos):.3f}")

def main():    
    crop_dir = 'your_absolute_dataset_path/GAIC/crops_x4_rotate'
    json_path = 'your_absolute_dataset_path/GAIC/metas/test_gaic_29k.json'
    images_dir = 'your_absolute_dataset_path/GAIC/images'
    hr_dir = 'your_absolute_dataset_path/GAIC/results_x4'
    output_dir = 'your_absolute_dataset_path/GAIC/metas'
    visualization_dir = 'your_absolute_dataset_path/GAIC/filtering_visualization'
    
    # 设置输出文件名模板
    output_filename_template = "test_zoomin_{num}.json"
    
    # 设置随机种子
    random.seed(42)
    
    # 加载数据
    high_quality_crops = load_gaic_data(json_path, crop_dir)
    
    # 处理数据
    kept_data_by_image, kept_data_for_viz, rejected_data = process_gaic_crops(
        high_quality_crops, images_dir, hr_dir, output_dir, output_filename_template, threshold=0.57
    )
    
    # 分析结果
    analyze_results(kept_data_by_image, rejected_data)
    
    # 可视化结果
    visualize_filtering_results(
        kept_data_by_image, kept_data_for_viz, rejected_data, images_dir, visualization_dir, num_samples=10
    )

if __name__ == "__main__":
    main() 