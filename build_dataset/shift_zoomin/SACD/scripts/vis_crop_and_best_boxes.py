#!/usr/bin/env python3
"""
可视化SACD数据集中的crop_box和best_box
布局：左边原图+框标注，右边上方crop图像，右边下方best图像
坐标格式: [x1, y1, x2, y2]
"""

import json
import os
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np

def visualize_sacd_boxes():
    """可视化SACD的crop_box和best_box (分屏布局)"""
    
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    images_dir = 'your_absolute_dataset_path/SACD/images'
    output_dir = 'your_absolute_dataset_path/SACD/vis_crop_best'
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"=== SACD Crop & Best Box 分屏可视化器 ===")
    print(f"Annotations: {annotations_dir}")
    print(f"Images: {images_dir}")
    print(f"Output: {output_dir}")
    
    # 获取所有annotation文件
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    
    # 随机选择要可视化的文件
    num_visualizations = 20
    selected_files = random.sample(json_files, min(num_visualizations, len(json_files)))
    
    print(f"\n随机选择 {len(selected_files)} 个文件进行可视化...")
    
    # 设置matplotlib
    plt.rcParams['font.size'] = 9
    plt.rcParams['figure.dpi'] = 100
    
    successful_visualizations = 0
    
    for i, filename in enumerate(selected_files):
        print(f"\n处理文件 {i+1}/{len(selected_files)}: {filename}")
        
        # 读取annotation
        annotation_path = os.path.join(annotations_dir, filename)
        with open(annotation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取图像
        image_id = filename.split('_')[0]
        image_filename = f"{image_id}.jpg"
        image_path = os.path.join(images_dir, image_filename)
        
        if not os.path.exists(image_path):
            print(f"  ⚠️  图像文件不存在: {image_filename}")
            continue
        
        # 读取图像
        image = Image.open(image_path)
        img_width, img_height = image.size
        
        # 获取boxes
        crop_boxes = data.get('crop_box', [])
        best_box = data.get('best_box', [[]])[0] if data.get('best_box') else []
        
        if not crop_boxes and not best_box:
            print(f"  ⚠️  没有找到box数据")
            continue
        
        print(f"  图像尺寸: {img_width} x {img_height}")
        print(f"  crop_box数量: {len(crop_boxes)}")
        print(f"  best_box: {'有' if best_box else '无'}")
        
        # 创建分屏布局: 1行3列 (左边大图，右边上下两小图)
        fig = plt.figure(figsize=(16, 8))
        
        # 左边：原图 + 标注框 (占2/3宽度)
        ax1 = plt.subplot2grid((2, 3), (0, 0), rowspan=2, colspan=2)
        
        # 显示原图
        ax1.imshow(image)
        ax1.set_xlim(0, img_width)
        ax1.set_ylim(img_height, 0)  # 翻转Y轴
        
        # 绘制crop_boxes (绿色，半透明)
        valid_crop_boxes = []
        for j, crop_box in enumerate(crop_boxes):
            x1, y1, x2, y2 = crop_box
            
            # 验证坐标有效性
            if x1 >= x2 or y1 >= y2 or x1 < 0 or y1 < 0 or x2 > img_width or y2 > img_height:
                print(f"    ⚠️  无效的crop_box[{j}]: {crop_box}")
                continue
            
            valid_crop_boxes.append((j, crop_box))
            width = x2 - x1
            height = y2 - y1
            
            # 绘制矩形框
            rect = patches.Rectangle(
                (x1, y1), width, height,
                linewidth=1.5, 
                edgecolor='green', 
                facecolor='green', 
                alpha=0.2,
                label=f'Crop Boxes' if j == 0 else ""
            )
            ax1.add_patch(rect)
            
            # 添加编号
            ax1.text(x1 + 5, y1 + 15, f'{j+1}', 
                    fontsize=8, color='green', weight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor='white', alpha=0.8))
        
        # 绘制best_box (红色，加粗边框)
        valid_best_box = None
        if best_box:
            x1, y1, x2, y2 = best_box
            
            # 验证坐标有效性
            if x1 < x2 and y1 < y2 and x1 >= 0 and y1 >= 0 and x2 <= img_width and y2 <= img_height:
                valid_best_box = best_box
                width = x2 - x1
                height = y2 - y1
                
                # 绘制矩形框
                rect = patches.Rectangle(
                    (x1, y1), width, height,
                    linewidth=3, 
                    edgecolor='red', 
                    facecolor='none',
                    label='Best Box'
                )
                ax1.add_patch(rect)
                
                # 添加标签
                ax1.text(x1 + 5, y1 - 5, 'BEST', 
                        fontsize=10, color='red', weight='bold',
                        bbox=dict(boxstyle="round,pad=0.3", facecolor='yellow', alpha=0.9))
            else:
                print(f"    ⚠️  无效的best_box: {best_box}")
        
        # 设置左图标题和标签
        ax1.set_title(f'SACD Original: {filename}\nCrop Boxes (Green) vs Best Box (Red)', 
                     fontsize=11, weight='bold')
        ax1.set_xlabel('Width (pixels)')
        ax1.set_ylabel('Height (pixels)')
        
        # 添加图例
        if valid_crop_boxes or valid_best_box:
            ax1.legend(loc='upper right', fontsize=8)
        
        # 右上：显示一个crop结果
        ax2 = plt.subplot2grid((2, 3), (0, 2))
        
        if valid_crop_boxes:
            # 选择第一个有效的crop_box进行展示
            crop_idx, crop_box = valid_crop_boxes[0]
            x1, y1, x2, y2 = crop_box
            
            # 裁剪图像
            cropped_image = image.crop((x1, y1, x2, y2))
            ax2.imshow(cropped_image)
            ax2.set_title(f'Crop Box #{crop_idx+1}\n{x2-x1}×{y2-y1} pixels', 
                         fontsize=10, weight='bold', color='green')
            ax2.axis('off')
        else:
            ax2.text(0.5, 0.5, 'No Valid\nCrop Box', 
                    ha='center', va='center', transform=ax2.transAxes,
                    fontsize=12, color='gray')
            ax2.axis('off')
        
        # 右下：显示best结果
        ax3 = plt.subplot2grid((2, 3), (1, 2))
        
        if valid_best_box:
            x1, y1, x2, y2 = valid_best_box
            
            # 裁剪图像
            best_cropped_image = image.crop((x1, y1, x2, y2))
            ax3.imshow(best_cropped_image)
            ax3.set_title(f'Best Box\n{x2-x1}×{y2-y1} pixels', 
                         fontsize=10, weight='bold', color='red')
            ax3.axis('off')
        else:
            ax3.text(0.5, 0.5, 'No Valid\nBest Box', 
                    ha='center', va='center', transform=ax3.transAxes,
                    fontsize=12, color='gray')
            ax3.axis('off')
        
        # 添加信息文本到左图
        info_text = f"Image: {image_filename}\n"
        info_text += f"Size: {img_width}×{img_height}\n"
        info_text += f"Crop boxes: {len(valid_crop_boxes)}/{len(crop_boxes)}\n"
        info_text += f"Best box: {'Valid' if valid_best_box else 'Invalid'}"
        
        ax1.text(0.02, 0.98, info_text,
                transform=ax1.transAxes, fontsize=8,
                verticalalignment='top',
                bbox=dict(boxstyle="round,pad=0.5", facecolor='white', alpha=0.8))
        
        # 保存图像
        output_filename = f"sacd_split_{filename.replace('.json', '.jpg')}"
        output_path = os.path.join(output_dir, output_filename)
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight', 
                   facecolor='white', edgecolor='none')
        plt.close()
        
        print(f"  ✅ 保存: {output_filename}")
        successful_visualizations += 1
    
    print(f"\n=== 分屏可视化完成 ===")
    print(f"成功可视化: {successful_visualizations}/{len(selected_files)} 个文件")
    print(f"输出目录: {output_dir}")
    print(f"布局: 左边原图+标注，右上crop展示，右下best展示")

def analyze_visualization_stats():
    """分析可视化统计信息"""
    
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    
    print(f"=== 可视化统计分析 ===")
    
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    
    crop_box_counts = []
    has_best_box_count = 0
    
    # 分析前100个文件的统计
    for filename in sorted(json_files)[:100]:
        annotation_path = os.path.join(annotations_dir, filename)
        
        with open(annotation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        crop_boxes = data.get('crop_box', [])
        best_box = data.get('best_box', [[]])[0] if data.get('best_box') else []
        
        crop_box_counts.append(len(crop_boxes))
        
        if best_box:
            has_best_box_count += 1
    
    print(f"分析文件数: {len(crop_box_counts)}")
    print(f"crop_box数量统计:")
    print(f"  平均: {np.mean(crop_box_counts):.1f} 个")
    print(f"  范围: {min(crop_box_counts)} - {max(crop_box_counts)} 个")
    print(f"  中位数: {np.median(crop_box_counts):.1f} 个")
    
    print(f"best_box统计:")
    print(f"  有best_box的文件: {has_best_box_count}/{len(crop_box_counts)} ({has_best_box_count/len(crop_box_counts)*100:.1f}%)")

if __name__ == "__main__":
    # 设置随机种子以便复现
    random.seed(42)
    
    # 分析统计信息
    analyze_visualization_stats()
    
    # 进行分屏可视化
    visualize_sacd_boxes() 