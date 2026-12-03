#!/usr/bin/env python3
"""
可视化FLMS数据集中的zoom pairs
"""

import json
import random
random.seed(131)
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import numpy as np
from PIL import Image

def load_flms_data(json_path):
    """加载FLMS zoom pairs数据"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def create_pair_visualization(image_path, pair_data, pair_index, save_path):
    """创建单个pair的可视化：左侧显示box，右侧显示crop"""
    # 加载图片
    image = Image.open(image_path)
    image_array = np.array(image)
    
    # 获取图像尺寸
    image_height, image_width = image_array.shape[:2]
    
    # 获取pair信息
    large_box = pair_data["large_box"]  # [x1, y1, x2, y2]
    small_box = pair_data["small_box"]  # [x1, y1, x2, y2]
    ratio = pair_data["ratio"]
    
    # 验证box坐标
    assert large_box[0] >= 0 and large_box[1] >= 0 and large_box[2] <= image_width and large_box[3] <= image_height
    assert small_box[0] >= 0 and small_box[1] >= 0 and small_box[2] <= image_width and small_box[3] <= image_height
    assert large_box[0] < large_box[2] and large_box[1] < large_box[3]
    assert small_box[0] < small_box[2] and small_box[1] < small_box[3]
    
    # 创建small crop
    small_crop = image_array[small_box[1]:small_box[3], small_box[0]:small_box[2]]
    
    # 创建figure，左右两个子图
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
    
    # 左侧：显示原图和box
    ax1.imshow(image_array)
    ax1.set_title(f'Original Image with Boxes\n{Path(image_path).name}', fontsize=12, weight='bold')
    
    # 绘制large box (红色实线)
    large_rect = Rectangle(
        (large_box[0], large_box[1]), 
        large_box[2] - large_box[0], 
        large_box[3] - large_box[1],
        linewidth=3, 
        edgecolor='red', 
        facecolor='none',
        linestyle='-',
        alpha=0.8
    )
    ax1.add_patch(large_rect)
    
    # 绘制small box (蓝色实线)
    small_rect = Rectangle(
        (small_box[0], small_box[1]), 
        small_box[2] - small_box[0], 
        small_box[3] - small_box[1],
        linewidth=3, 
        edgecolor='blue', 
        facecolor='none',
        linestyle='-',
        alpha=0.8
    )
    ax1.add_patch(small_rect)
    
    # 添加标签
    ax1.text(
        small_box[0], small_box[1] - 10, 
        f"Small Box\nRatio: {ratio:.3f}", 
        fontsize=10, 
        color='blue',
        weight='bold',
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
    )
    
    ax1.text(
        large_box[0], large_box[1] - 10, 
        "Large Box", 
        fontsize=10, 
        color='red',
        weight='bold',
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8)
    )
    
    ax1.axis('off')
    
    # 右侧：只显示small crop
    ax2.set_title(f'Small Crop\nSize: {small_crop.shape[1]}×{small_crop.shape[0]}', 
                  fontsize=12, weight='bold')
    
    ax2.imshow(small_crop)
    ax2.axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight', format='jpeg', facecolor='white')
    plt.close()

def analyze_dataset_statistics(data):
    """分析数据集统计信息"""
    total_images = len(data)
    total_pairs = sum(len(img_data["pairs"]) for img_data in data.values())
    
    ratios = []
    original_crops = []
    kept_pairs = []
    
    for img_data in data.values():
        original_crops.append(img_data["original_crops"])
        kept_pairs.append(img_data["kept_pairs"])
        for pair in img_data["pairs"]:
            ratios.append(pair["ratio"])
    
    stats = {
        "total_images": total_images,
        "total_pairs": total_pairs,
        "avg_pairs_per_image": total_pairs / total_images,
        "ratio_stats": {
            "min": min(ratios),
            "max": max(ratios),
            "mean": np.mean(ratios),
            "median": np.median(ratios),
            "std": np.std(ratios)
        },
        "original_crops_stats": {
            "min": min(original_crops),
            "max": max(original_crops),
            "mean": np.mean(original_crops),
            "median": np.median(original_crops)
        },
        "kept_pairs_stats": {
            "min": min(kept_pairs),
            "max": max(kept_pairs),
            "mean": np.mean(kept_pairs),
            "median": np.median(kept_pairs)
        }
    }
    
    return stats, ratios

def create_statistics_plots(stats, ratios, save_dir):
    """创建统计信息图表"""
    # 创建ratio分布图
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    
    # Ratio分布直方图
    axes[0, 0].hist(ratios, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title('Distribution of Area Ratios')
    axes[0, 0].set_xlabel('Ratio (small_box_area / large_box_area)')
    axes[0, 0].set_ylabel('Frequency')
    axes[0, 0].axvline(stats["ratio_stats"]["mean"], color='red', linestyle='--', 
                       label=f'Mean: {stats["ratio_stats"]["mean"]:.3f}')
    axes[0, 0].axvline(stats["ratio_stats"]["median"], color='green', linestyle='--', 
                       label=f'Median: {stats["ratio_stats"]["median"]:.3f}')
    axes[0, 0].legend()
    
    # Ratio箱线图
    axes[0, 1].boxplot(ratios)
    axes[0, 1].set_title('Box Plot of Area Ratios')
    axes[0, 1].set_ylabel('Ratio')
    
    # 累积分布图
    sorted_ratios = np.sort(ratios)
    axes[1, 0].plot(sorted_ratios, np.arange(1, len(sorted_ratios) + 1) / len(sorted_ratios))
    axes[1, 0].set_title('Cumulative Distribution of Ratios')
    axes[1, 0].set_xlabel('Ratio')
    axes[1, 0].set_ylabel('Cumulative Probability')
    axes[1, 0].grid(True, alpha=0.3)
    
    # 统计信息文本
    stats_text = f"""Dataset Statistics:
    
Total Images: {stats['total_images']:,}
Total Pairs: {stats['total_pairs']:,}
Avg Pairs per Image: {stats['avg_pairs_per_image']:.2f}

Ratio Statistics:
  Min: {stats['ratio_stats']['min']:.3f}
  Max: {stats['ratio_stats']['max']:.3f}
  Mean: {stats['ratio_stats']['mean']:.3f}
  Median: {stats['ratio_stats']['median']:.3f}
  Std: {stats['ratio_stats']['std']:.3f}

Original Crops Statistics:
  Min: {stats['original_crops_stats']['min']}
  Max: {stats['original_crops_stats']['max']}
  Mean: {stats['original_crops_stats']['mean']:.1f}
  Median: {stats['original_crops_stats']['median']:.1f}

Kept Pairs Statistics:
  Min: {stats['kept_pairs_stats']['min']}
  Max: {stats['kept_pairs_stats']['max']}
  Mean: {stats['kept_pairs_stats']['mean']:.1f}
  Median: {stats['kept_pairs_stats']['median']:.1f}"""
    
    axes[1, 1].text(0.1, 0.9, stats_text, transform=axes[1, 1].transAxes, 
                    fontsize=10, verticalalignment='top', fontfamily='monospace')
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_dir / "dataset_statistics.png", dpi=150, bbox_inches='tight')
    plt.close()

def visualize_random_samples(data, images_dir, output_dir, num_samples=10):
    """可视化随机采样的图片"""
    # 必须包含的图片
    required_images = []
    for image_name in data.keys():
        if "345801521" in image_name or "6856012638" in image_name:
            required_images.append(image_name)
    
    print(f"🎯 必须包含的图片: {required_images}")
    
    # 随机选择其他图片
    image_names = list(data.keys())
    remaining_images = [img for img in image_names if img not in required_images]
    
    # 计算还需要多少随机样本
    remaining_samples = max(0, num_samples - len(required_images))
    if remaining_samples > 0 and len(remaining_images) > 0:
        if len(remaining_images) < remaining_samples:
            remaining_samples = len(remaining_images)
        random_selected = random.sample(remaining_images, remaining_samples)
    else:
        random_selected = []
    
    # 合并必须包含的和随机选择的图片
    selected_images = required_images + random_selected
    actual_samples = len(selected_images)
    
    print(f"🎯 正在可视化 {actual_samples} 个样本...")
    print(f"   必须包含: {len(required_images)} 个")
    print(f"   随机选择: {len(random_selected)} 个")
    
    sample_count = 0
    for image_name in selected_images:
        is_required = image_name in required_images
        prefix = "⭐" if is_required else "  "
        
        image_path = images_dir / image_name
        pairs_data = data[image_name]
        
        if image_path.exists():
            # 为每个pair创建单独的可视化
            for pair_idx, pair in enumerate(pairs_data["pairs"]):
                sample_count += 1
                save_path = output_dir / f"sample_{sample_count:03d}_{image_name.replace('.jpg', '')}_pair{pair_idx+1}.jpg"
                
                print(f"{prefix} 处理 {sample_count}: {image_name} - Pair {pair_idx+1}/{len(pairs_data['pairs'])} (ratio: {pair['ratio']:.3f})")
                
                create_pair_visualization(str(image_path), pair, pair_idx, str(save_path))
        else:
            print(f"     ⚠️  图片文件不存在: {image_path}")
    
    print(f"   总共生成了 {sample_count} 个pair可视化")

def main():
    """主函数"""
    print("🎬 FLMS Zoom Pairs 可视化工具")
    print("=" * 50)
    
    # 设置路径
    base_dir = Path("your_absolute_dataset_path/FLMS")
    json_path = base_dir / "metas" / "flms_zoom_pairs.json"
    images_dir = base_dir / "images"
    output_dir = base_dir / "visualizations"
    
    # 创建输出目录
    output_dir.mkdir(exist_ok=True)
    
    print(f"📂 数据文件: {json_path}")
    print(f"📂 图片目录: {images_dir}")
    print(f"📂 输出目录: {output_dir}")
    print()
    
    # 加载数据
    print("📖 加载数据...")
    data = load_flms_data(json_path)
    print(f"   ✅ 加载完成! 共 {len(data)} 张图片")
    print()
    
    # 分析统计信息
    print("📊 分析数据集统计信息...")
    stats, ratios = analyze_dataset_statistics(data)
    
    print(f"   📈 总图片数: {stats['total_images']:,}")
    print(f"   📈 总配对数: {stats['total_pairs']:,}")
    print(f"   📈 平均每张图片配对数: {stats['avg_pairs_per_image']:.2f}")
    print(f"   📈 面积比例范围: {stats['ratio_stats']['min']:.3f} - {stats['ratio_stats']['max']:.3f}")
    print(f"   📈 面积比例均值: {stats['ratio_stats']['mean']:.3f}")
    print()
    
    # 创建统计图表
    print("📊 创建统计图表...")
    create_statistics_plots(stats, ratios, output_dir)
    print(f"   ✅ 统计图表已保存: {output_dir}/dataset_statistics.png")
    print()
    
    # 可视化随机样本
    num_samples = 100
    print(f"🎯 随机可视化 {num_samples} 个样本...")
    visualize_random_samples(data, images_dir, output_dir, num_samples)
    print(f"   ✅ 样本可视化完成!")
    print()
    
    # 创建高质量样本可视化 (高ratio的例子)
    print("🏆 创建高质量样本可视化...")
    high_ratio_samples = []
    for image_name, img_data in data.items():
        for pair_idx, pair in enumerate(img_data["pairs"]):
            if pair["ratio"] >= 0.45:  # 降低阈值，因为最大ratio是0.5
                high_ratio_samples.append((image_name, img_data, pair, pair_idx, pair["ratio"]))
    
    if high_ratio_samples:
        # 按ratio排序，取前5个
        high_ratio_samples.sort(key=lambda x: x[4], reverse=True)
        top_samples = high_ratio_samples[:5]
        
        for i, (image_name, img_data, pair, pair_idx, ratio) in enumerate(top_samples):
            print(f"   处理高质量样本 {i+1}/5: {image_name} - Pair {pair_idx+1} (ratio: {ratio:.3f})")
            image_path = images_dir / image_name
            if image_path.exists():
                save_path = output_dir / f"high_quality_{i+1:02d}_{image_name.replace('.jpg', '')}_pair{pair_idx+1}.jpg"
                create_pair_visualization(str(image_path), pair, pair_idx, str(save_path))
    else:
        print("   没有找到高质量样本 (ratio >= 0.45)")
    
    print("=" * 50)
    print("🎉 可视化完成!")
    print(f"📁 所有结果已保存到: {output_dir}")
    print()
    print("📋 生成的文件:")
    print("   📊 dataset_statistics.png - 数据集统计信息")
    print("   🎯 sample_XX_*.png - 随机样本可视化")
    print("   🏆 high_quality_XX_*.png - 高质量样本")

if __name__ == "__main__":
    main() 