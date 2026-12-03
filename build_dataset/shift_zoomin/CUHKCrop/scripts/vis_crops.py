import json
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np

def load_boxes_data(json_path):
    """加载boxes数据"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data

def visualize_cuhk_crops(json_path, images_dir, output_dir, num_samples=None):
    """可视化CUHK Crop数据，显示原图+所有crop框和3个crop结果"""
    
    # 加载数据
    crop_data = load_boxes_data(json_path)
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    # 选择要处理的图像
    image_names = list(crop_data.keys())
    if num_samples:
        image_names = image_names[:num_samples]
    
    print(f"开始处理 {len(image_names)} 张图像...")
    
    for idx, image_name in enumerate(image_names):
        image_info = crop_data[image_name]
        boxes = image_info['boxes']
        class_name = image_info['class']
        
        # 加载图像
        image_path = os.path.join(images_dir, image_name)
        image = Image.open(image_path)
        image_array = np.array(image)
        
        # 创建可视化图 - 显示所有3个box
        fig, axes = plt.subplots(1, 4, figsize=(20, 5))
        
        # 左侧：原图 + 所有crop框
        axes[0].imshow(image_array)
        axes[0].set_title(f'Original + All Boxes\n{image_name} ({class_name})', fontsize=10)
        axes[0].axis('off')
        
        # 绘制3个摄影师的crop框
        colors = ['red', 'green', 'blue']
        for i, box in enumerate(boxes):
            left, top, right, bottom = box
            width = right - left
            height = bottom - top
            
            rect = patches.Rectangle((left, top), width, height, 
                                   linewidth=2, edgecolor=colors[i], 
                                   facecolor='none', alpha=0.8)
            axes[0].add_patch(rect)
            
            # 添加摄影师标签
            axes[0].text(left, top-5, f'P{i+1}', color=colors[i], 
                        fontsize=8, weight='bold',
                        bbox=dict(boxstyle="round,pad=0.2", facecolor="white", alpha=0.8))
        
        # 右侧：3个crop结果
        for i, box in enumerate(boxes):
            left, top, right, bottom = box
            
            # 提取crop区域
            cropped_array = image_array[top:bottom, left:right]
            
            axes[i+1].imshow(cropped_array)
            axes[i+1].set_title(f'Photographer {i+1} Crop\nSize: {right-left} x {bottom-top}', 
                               fontsize=10, color=colors[i])
            axes[i+1].axis('off')
        
        # 设置整体标题
        fig.suptitle(f'CUHK Crop Visualization - {image_name} - Class: {class_name}', 
                     fontsize=12, y=0.95)
        
        plt.tight_layout()
        
        # 保存图像为JPG格式
        output_path = os.path.join(output_dir, f'cuhk_crop_{os.path.splitext(image_name)[0]}.jpg')
        
        # 先保存为内存缓冲区
        from io import BytesIO
        buffer = BytesIO()
        plt.savefig(buffer, dpi=200, bbox_inches='tight', facecolor='white', format='png')
        buffer.seek(0)
        
        # 使用PIL转换为JPG并设置质量
        pil_image = Image.open(buffer)
        if pil_image.mode == 'RGBA':
            pil_image = pil_image.convert('RGB')
        pil_image.save(output_path, 'JPEG', quality=95, optimize=True)
        
        buffer.close()
        plt.close()
        
        print(f"✓ [{idx+1}/{len(image_names)}] 已保存: {os.path.basename(output_path)}")
    
    return output_dir



if __name__ == "__main__":
    # 设置路径
    json_path = "your_absolute_dataset_path/CUHKCrop/metas/boxes_cuhkcrop.json"
    images_dir = "your_absolute_dataset_path/CUHKCrop/images"
    output_dir = "your_absolute_dataset_path/CUHKCrop/crop_visualizations"
    
    print("=== CUHK Crop 可视化 ===")
    print(f"JSON文件: {json_path}")
    print(f"图像目录: {images_dir}")
    print(f"输出目录: {output_dir}")
    print()
    
    # 可视化所有摄影师的crop（综合视图）
    print("生成综合可视化（显示所有3个摄影师的crop）...")
    visualize_cuhk_crops(json_path, images_dir, output_dir, num_samples=100)
    
    print(f"\n✓ 可视化完成！")
    print(f"✓ 输出目录: {output_dir}")
    print(f"✓ 格式: 每张图包含原图+所有crop框 + 3个crop结果") 