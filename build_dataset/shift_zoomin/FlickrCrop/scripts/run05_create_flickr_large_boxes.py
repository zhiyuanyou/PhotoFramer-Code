#!/usr/bin/env python3
"""
FlickrCrop 大Box生成器
读取FlickrCrop的JSON文件，为每个crop计算对应的大box
"""

import json
import os
from PIL import Image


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


def visualize_flickr_pairs(analysis_data, images_dir, vis_output_dir, num_samples=8):
    """可视化FlickrCrop过滤结果：每个pair单独保存一张图"""
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np
    from io import BytesIO
    
    os.makedirs(vis_output_dir, exist_ok=True)
    
    print(f"\n=== 创建FlickrCrop过滤结果可视化 ===")
    print(f"可视化目录: {vis_output_dir}")
    
    kept_count = 0
    rejected_count = 0
    
    for image_name, data in analysis_data.items():
        kept_pairs = data['kept']
        rejected_pairs = data['rejected']
        split = data['class']
        
        # 加载图像
        image_path = os.path.join(images_dir, image_name)
        image = Image.open(image_path)
        image_array = np.array(image)
        
        # 保存保留的pairs
        for i, pair_info in enumerate(kept_pairs):
            if kept_count >= num_samples:
                break
                
            large_box = pair_info['large_box']
            small_box = pair_info['small_box'] 
            ratio = pair_info['ratio']
            flickr_id = pair_info['flickr_id']
            
            # 创建可视化
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            ax.imshow(image_array)
            ax.set_title(f'KEPT FlickrCrop Pair\n{image_name} (ID: {flickr_id}, Split: {split})\nArea Ratio: {ratio:.1%} (<60%)', fontsize=14)
            ax.axis('off')
            
            # 绘制大box（虚线绿色）
            large_left, large_top, large_right, large_bottom = large_box
            large_rect = patches.Rectangle((large_left, large_top), 
                                         large_right - large_left, large_bottom - large_top,
                                         linewidth=3, edgecolor='green', linestyle='--',
                                         facecolor='none', alpha=0.8)
            ax.add_patch(large_rect)
            
            # 绘制小box（实线绿色）
            small_left, small_top, small_right, small_bottom = small_box
            small_rect = patches.Rectangle((small_left, small_top), 
                                         small_right - small_left, small_bottom - small_top,
                                         linewidth=4, edgecolor='green', 
                                         facecolor='none', alpha=1.0)
            ax.add_patch(small_rect)
            
            # 添加标签
            ax.text(small_left, small_top-5, f'✓ KEPT {ratio:.1%}', 
                   color='green', fontsize=12, weight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
            
            plt.tight_layout()
            
            # 保存为JPG
            output_filename = f'kept_{kept_count+1}_{split}_{flickr_id}.jpg'
            output_path = os.path.join(vis_output_dir, output_filename)
            
            buffer = BytesIO()
            plt.savefig(buffer, dpi=200, bbox_inches='tight', facecolor='white', format='png')
            buffer.seek(0)
            
            pil_image = Image.open(buffer)
            pil_image = pil_image.convert('RGB')
            pil_image.save(output_path, 'JPEG', quality=95, optimize=True)
            
            buffer.close()
            plt.close()
            
            kept_count += 1
            print(f"✓ KEPT [{kept_count}/{num_samples}] {output_filename}")
        
        # 保存被淘汰的pairs
        for i, pair_info in enumerate(rejected_pairs):
            if rejected_count >= num_samples:
                break
                
            large_box = pair_info['large_box']
            small_box = pair_info['small_box']
            ratio = pair_info['ratio']
            flickr_id = pair_info['flickr_id']
            
            # 创建可视化
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            ax.imshow(image_array)
            ax.set_title(f'REJECTED FlickrCrop Pair\n{image_name} (ID: {flickr_id}, Split: {split})\nArea Ratio: {ratio:.1%} (≥60%)', fontsize=14)
            ax.axis('off')
            
            # 绘制大box（虚线红色）
            large_left, large_top, large_right, large_bottom = large_box
            large_rect = patches.Rectangle((large_left, large_top), 
                                         large_right - large_left, large_bottom - large_top,
                                         linewidth=3, edgecolor='red', linestyle='--',
                                         facecolor='none', alpha=0.8)
            ax.add_patch(large_rect)
            
            # 绘制小box（实线红色）
            small_left, small_top, small_right, small_bottom = small_box
            small_rect = patches.Rectangle((small_left, small_top), 
                                         small_right - small_left, small_bottom - small_top,
                                         linewidth=4, edgecolor='red', 
                                         facecolor='none', alpha=1.0)
            ax.add_patch(small_rect)
            
            # 添加标签
            ax.text(small_left, small_top-5, f'✗ REJECTED {ratio:.1%}', 
                   color='red', fontsize=12, weight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
            
            plt.tight_layout()
            
            # 保存为JPG
            output_filename = f'rejected_{rejected_count+1}_{split}_{flickr_id}.jpg'
            output_path = os.path.join(vis_output_dir, output_filename)
            
            buffer = BytesIO()
            plt.savefig(buffer, dpi=200, bbox_inches='tight', facecolor='white', format='png')
            buffer.seek(0)
            
            pil_image = Image.open(buffer)
            pil_image = pil_image.convert('RGB')
            pil_image.save(output_path, 'JPEG', quality=95, optimize=True)
            
            buffer.close()
            plt.close()
            
            rejected_count += 1
            print(f"✗ REJECTED [{rejected_count}/{num_samples}] {output_filename}")
        
        if kept_count >= num_samples and rejected_count >= num_samples:
            break
    
    print(f"\n✓ 过滤结果可视化完成:")
    print(f"  KEPT: {kept_count} 张图像")
    print(f"  REJECTED: {rejected_count} 张图像")
    print(f"  总计: {kept_count + rejected_count} 张图像")


def load_flickr_data(training_json_path, testing_json_path):
    """加载FlickrCrop的训练和测试数据"""
    print(f"读取训练集: {training_json_path}")
    with open(training_json_path, 'r', encoding='utf-8') as f:
        training_data = json.load(f)
    
    print(f"读取测试集: {testing_json_path}")
    with open(testing_json_path, 'r', encoding='utf-8') as f:
        testing_data = json.load(f)
    
    print(f"训练集数量: {len(training_data)}")
    print(f"测试集数量: {len(testing_data)}")
    
    # 合并数据并标记来源
    all_data = []
    for item in training_data:
        item['split'] = 'train'
        all_data.append(item)
    
    for item in testing_data:
        item['split'] = 'test'
        all_data.append(item)
    
    return all_data


def resolve_released_image(images_dir, filename):
    """Find a released image by name, accepting a different extension."""
    direct = os.path.join(images_dir, filename)
    if os.path.isfile(direct):
        return direct
    stem = os.path.splitext(filename)[0]
    matches = []
    for extension in (".jpg", ".jpeg", ".png", ".webp"):
        candidate = os.path.join(images_dir, stem + extension)
        if os.path.isfile(candidate):
            matches.append(candidate)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise ValueError(f"Multiple images match {stem} under {images_dir}: {matches}")
    return None


def process_flickr_crops(flickr_data, images_dir, threshold=0.5):
    """处理FlickrCrop数据，生成大box并过滤"""
    print(f"\n开始处理FlickrCrop数据...")
    print(f"图像目录: {images_dir}")
    print(f"过滤条件: 保留面积比值 < {threshold*100:.0f}% 的crop boxes")
    
    output_data_train = {}
    output_data_test = {}
    analysis_data = {}  # 用于存储kept和rejected的详细信息
    processed_count = 0
    missing_images = 0
    kept_count = 0
    rejected_count = 0
    
    for item in flickr_data:
        flickr_id = item['flickr_photo_id']
        crop = item['crop']  # [left, top, width, height]
        split = item['split']
        url = item['url']
        
        # 从URL中提取图像文件名
        image_name = os.path.basename(url)
        image_path = resolve_released_image(images_dir, image_name)
        
        # 检查图像是否存在
        if image_path is None:
            missing_images += 1
            print(f"✗ 图像不存在: {image_name}")
            continue
        image_name = os.path.basename(image_path)
        
        # 获取图像尺寸
        image = Image.open(image_path)
        img_width, img_height = image.size
        image.close()
        
        # 转换crop格式：[left, top, width, height] -> [left, top, right, bottom]
        left, top, width, height = crop
        right = left + width
        bottom = top + height
        small_box = [left, top, right, bottom]
        
        # 计算大box
        large_box = calculate_large_box(small_box, img_width, img_height)
        
        # 计算面积比值
        small_area = (small_box[2] - small_box[0]) * (small_box[3] - small_box[1])
        large_area = (large_box[2] - large_box[0]) * (large_box[3] - large_box[1])
        area_ratio = small_area / large_area
        
        processed_count += 1
        
        # 准备分析数据
        pair_info = {
            'large_box': large_box,
            'small_box': small_box,
            'ratio': area_ratio,
            'flickr_id': flickr_id,
            'original_crop': crop
        }
        
        # 初始化图像的分析数据
        if image_name not in analysis_data:
            analysis_data[image_name] = {
                'kept': [],
                'rejected': [],
                'class': split
            }
        
        # 过滤：只保留面积比值小于阈值的crop
        if area_ratio < threshold:
            # 保存到对应的输出数据（分train和test）
            clean_data = {
                "pairs": [[large_box, small_box]],
                "class": split
            }
            
            if split == 'train':
                output_data_train[image_name] = clean_data
            else:  # test
                output_data_test[image_name] = clean_data
                
            # 保存到分析数据
            analysis_data[image_name]['kept'].append(pair_info)
            kept_count += 1
        else:
            # 保存到分析数据
            analysis_data[image_name]['rejected'].append(pair_info)
            rejected_count += 1
        
        if processed_count % 100 == 0:
            print(f"已处理: {processed_count}, 保留: {kept_count}, 拒绝: {rejected_count}")
    
    print(f"\n处理完成:")
    print(f"  总数据量: {len(flickr_data)}")
    print(f"  成功处理: {processed_count}")
    print(f"  缺失图像: {missing_images}")
    print(f"  处理成功率: {processed_count/len(flickr_data)*100:.1f}%")
    print(f"\n过滤结果:")
    print(f"  保留的crop: {kept_count}")
    print(f"  拒绝的crop: {rejected_count}")
    print(f"  过滤后保留率: {kept_count/(kept_count+rejected_count)*100:.1f}%")
    
    return output_data_train, output_data_test, analysis_data


def main():
    """主函数"""
    print("=== FlickrCrop 大Box生成器 ===")
    print("过滤条件: 保留面积比值 < 60% 的crop boxes")
    
    # 文件路径
    training_json = 'your_absolute_dataset_path/FlickrCrop/cropping_training_set.json'
    testing_json = 'your_absolute_dataset_path/FlickrCrop/cropping_testing_set.json'
    images_dir = 'your_absolute_dataset_path/FlickrCrop/images'
    vis_output_dir = 'your_absolute_dataset_path/FlickrCrop/filtering_visualization'
    
    # 创建输出目录
   
    
    # 加载数据
    flickr_data = load_flickr_data(training_json, testing_json)
    
    # 处理数据
    output_data_train, output_data_test, analysis_data = process_flickr_crops(flickr_data, images_dir, threshold=0.5)
    
    # 统计信息
    train_count = len(output_data_train)
    test_count = len(output_data_test)
    total_count = train_count + test_count
    
    # 生成包含数量的文件名
    save_dir = "your_absolute_dataset_path/FlickrCrop/metas"
    train_json = f"{save_dir}/train_boxes_zoomin_small0.5_{train_count}.json"
    test_json = f"{save_dir}/test_boxes_zoomin_small0.5_{test_count}.json"
    os.makedirs(save_dir, exist_ok=True)
    
    # 保存训练集结果
    print(f"\n保存训练集结果到: {train_json}")
    with open(train_json, 'w', encoding='utf-8') as f:
        json.dump(output_data_train, f, indent=2, ensure_ascii=False)
    
    # 保存测试集结果
    print(f"保存测试集结果到: {test_json}")
    with open(test_json, 'w', encoding='utf-8') as f:
        json.dump(output_data_test, f, indent=2, ensure_ascii=False)
    
    print(f"\n✓ 处理完成！")
    print(f"\n最终结果统计:")
    print(f"  保留训练集: {train_count} 张图像")
    print(f"  保留测试集: {test_count} 张图像")
    print(f"  总保留: {total_count} 张图像")
    
    # 创建可视化
    visualize_flickr_pairs(analysis_data, images_dir, vis_output_dir, num_samples=5)


if __name__ == "__main__":
    main() 