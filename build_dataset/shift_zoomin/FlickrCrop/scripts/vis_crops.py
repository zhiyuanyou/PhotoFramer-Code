import json
import os
import matplotlib
matplotlib.use('Agg')  # 使用非交互式backend
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np

def load_crop_data(json_path):
    """加载crop数据"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def find_image_file(flickr_id, images_dir):
    """根据flickr_id查找对应的图像文件"""
    # 遍历images目录中的所有文件
    for filename in os.listdir(images_dir):
        if filename.startswith(str(flickr_id)) and filename.endswith('.jpg'):
            return os.path.join(images_dir, filename)
    
    # 如果找不到文件，直接抛出错误
    raise FileNotFoundError(f"Image file not found for flickr_id: {flickr_id}")

def visualize_crops(json_path, images_dir, num_samples=6, seed=None):
    """可视化图像和它们的crop框，保存到文件
    crop坐标格式: [left, top, width, height]"""
    # 加载数据
    crop_data = load_crop_data(json_path)
    
    # 随机选择一些样本进行可视化
    import random
    if seed is not None:
        random.seed(seed)
    samples = random.sample(crop_data, num_samples)
    
    # 为每张图像创建单独的可视化
    for idx, sample in enumerate(samples):
        flickr_id = sample['flickr_photo_id']
        crop_coords = sample['crop']  # [left, top, width, height]
        
        # 查找图像文件
        image_path = find_image_file(flickr_id, images_dir)
        
        # 加载图像
        image = Image.open(image_path)
        image_array = np.array(image)
        
        # 创建子图 - 左边原图+框，右边crop区域
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 左侧：原图 + crop框
        ax1.imshow(image_array)
        ax1.set_title(f'Original + Crop Box\nFlickr ID: {flickr_id}', fontsize=12)
        ax1.axis('off')
        
        # 绘制crop框
        left, top, width, height = crop_coords
        right = left + width
        bottom = top + height
        
        # 创建矩形框
        rect = patches.Rectangle((left, top), width, height, 
                               linewidth=3, edgecolor='red', 
                               facecolor='none', alpha=0.8)
        ax1.add_patch(rect)
        
        # 添加crop信息
        ax1.text(left, top-10, f'Crop: [{left},{top},{width},{height}]', 
                color='red', fontsize=10, weight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
        
        # 右侧：crop后的区域
        # 提取crop区域
        cropped_array = image_array[top:bottom, left:right]
        
        ax2.imshow(cropped_array)
        ax2.set_title(f'Cropped Region\nSize: {width} x {height}', fontsize=12)
        ax2.axis('off')
        
        # 设置整体标题
        fig.suptitle(f'FlickrCrop Visualization - Sample {idx+1}/{len(samples)}', fontsize=14, y=0.95)
        
        plt.tight_layout()
        
        # 保存单独的图像文件
        output_dir = os.path.join(os.path.dirname(images_dir), 'crop_visualizations')
        os.makedirs(output_dir, exist_ok=True)
        single_output_path = os.path.join(output_dir, f'crop_{flickr_id}.png')
        
        plt.savefig(single_output_path, dpi=300, bbox_inches='tight', facecolor='white')
        print(f"✓ [{idx+1}/{len(samples)}] 已保存: {os.path.basename(single_output_path)}")
        plt.close()  # 释放内存
    
    # 返回输出目录路径
    return os.path.join(os.path.dirname(images_dir), 'crop_visualizations')

def analyze_crop_statistics(json_path):
    """分析crop数据的统计信息"""
    crop_data = load_crop_data(json_path)
    
    print(f"\n=== FlickrCrop数据统计 ===")
    print(f"总样本数: {len(crop_data)}")
    
    # 分析crop尺寸
    crop_widths = []
    crop_heights = []
    crop_areas = []
    
    for sample in crop_data:
        left, top, width, height = sample['crop']
        area = width * height
        
        crop_widths.append(width)
        crop_heights.append(height)
        crop_areas.append(area)
    
    print(f"Crop宽度 - 平均: {np.mean(crop_widths):.1f}, 中位数: {np.median(crop_widths):.1f}, 范围: [{min(crop_widths)}, {max(crop_widths)}]")
    print(f"Crop高度 - 平均: {np.mean(crop_heights):.1f}, 中位数: {np.median(crop_heights):.1f}, 范围: [{min(crop_heights)}, {max(crop_heights)}]")
    print(f"Crop面积 - 平均: {np.mean(crop_areas):.0f}, 中位数: {np.median(crop_areas):.0f}")

if __name__ == "__main__":
    # 设置路径
    json_path = "your_absolute_dataset_path/FlickrCrop/cropping_training_set.json"
    images_dir = "your_absolute_dataset_path/FlickrCrop/images"
    
    # 分析数据统计
    analyze_crop_statistics(json_path)
    
    # 可视化图像和crop框
    print(f"\n正在创建可视化图像...")
    num_samples = 40  # 使用40个样本以包含指定的图片
    seed = 301        # 使用找到的seed确保包含flickr_id: 7909766306, 3067123663
    output_dir = visualize_crops(json_path, images_dir, num_samples=num_samples, seed=seed)
    print(f"\n✓ 共生成 {num_samples} 个可视化文件")
    print(f"✓ 使用seed: {seed} (包含flickr_id: 7909766306, 3067123663)")
    print(f"✓ 保存目录: {output_dir}")
    print(f"✓ 每个文件包含: 原图+crop框 (左) | crop区域 (右)") 
