import json
import os
import shutil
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


def calculate_area_ratio(small_box, large_box):
    """计算小box与大box的面积比值"""
    small_area = (small_box[2] - small_box[0]) * (small_box[3] - small_box[1])
    large_area = (large_box[2] - large_box[0]) * (large_box[3] - large_box[1])
    
    return small_area / large_area


def process_box_pairs(input_json_path, images_dir, output_json_path, threshold=0.5):
    """处理box pairs，计算大box并过滤"""
    
    # 加载输入数据
    with open(input_json_path, 'r') as f:
        input_data = json.load(f)
    
    output_data = {}
    total_boxes = 0
    kept_pairs = 0
    filtered_images = 0
    
    print(f"开始处理box pairs (保留比值 < {threshold:.1%})...")
    print(f"输入数据: {len(input_data)} 张图像")
    
    for image_name, image_info in input_data.items():
        boxes = image_info['boxes']
        class_name = image_info['class']
        
        # 获取图像尺寸
        image_path = os.path.join(images_dir, image_name)
        image = Image.open(image_path)
        img_width, img_height = image.size
        
        # 处理每个box
        pairs = []
        
        for box in boxes:
            total_boxes += 1
            
            # 计算大box
            large_box = calculate_large_box(box, img_width, img_height)
            
            # 计算面积比值
            ratio = calculate_area_ratio(box, large_box)
            
            # 如果比值小于阈值，保存pair
            if ratio < threshold:
                pairs.append([large_box, box])
                kept_pairs += 1
        
        # 如果有保留的pairs，保存这个图像
        if len(pairs) > 0:
            output_data[image_name] = {
                "pairs": pairs,
                "class": class_name
            }
            filtered_images += 1
    
    # 保存输出数据
    with open(output_json_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # 统计结果
    print(f"\n=== 处理结果 ===")
    print(f"原始图像数: {len(input_data)}")
    print(f"保留图像数: {filtered_images}")
    print(f"删除图像数: {len(input_data) - filtered_images}")
    print(f"图像保留率: {filtered_images/len(input_data)*100:.1f}%")
    print()
    print(f"原始box数: {total_boxes}")
    print(f"保留pair数: {kept_pairs}")
    print(f"删除box数: {total_boxes - kept_pairs}")
    print(f"Box保留率: {kept_pairs/total_boxes*100:.1f}%")
    print()
    print(f"✓ 处理后数据已保存到: {output_json_path}")
    
    return output_data

def analyze_output_data(output_data, images_dir):
    """分析输出数据的统计信息"""
    print(f"\n=== 输出数据分析 ===")
    
    # 统计类别分布
    class_counts = {}
    total_pairs = 0
    area_ratios = []
    large_box_areas = []
    small_box_areas = []
    
    for image_name, image_info in output_data.items():
        pairs = image_info['pairs']
        class_name = image_info['class']
        
        class_counts[class_name] = class_counts.get(class_name, 0) + 1
        total_pairs += len(pairs)
        
        # 分析每个pair
        for large_box, small_box in pairs:
            ratio = calculate_area_ratio(small_box, large_box)
            area_ratios.append(ratio)
            
            large_area = (large_box[2] - large_box[0]) * (large_box[3] - large_box[1])
            small_area = (small_box[2] - small_box[0]) * (small_box[3] - small_box[1])
            large_box_areas.append(large_area)
            small_box_areas.append(small_area)
    
    print(f"类别分布:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count} 张图像")
    
    print(f"\nBox pairs统计:")
    print(f"  总pair数: {total_pairs}")
    print(f"  平均面积比值: {sum(area_ratios)/len(area_ratios)*100:.1f}%")
    print(f"  最大面积比值: {max(area_ratios)*100:.1f}%")
    print(f"  最小面积比值: {min(area_ratios)*100:.1f}%")
    
    print(f"\n面积统计:")
    print(f"  大box平均面积: {sum(large_box_areas)/len(large_box_areas):.0f} 像素")
    print(f"  小box平均面积: {sum(small_box_areas)/len(small_box_areas):.0f} 像素")

def analyze_kept_small_box_dimensions(output_data, images_dir):
    """详细分析kept的小box宽高分布"""
    print(f"\n=== Kept小Box宽高详细分析 ===")
    
    small_box_widths = []
    small_box_heights = []
    width_by_class = {}
    height_by_class = {}
    aspect_ratios = []
    
    for image_name, image_info in output_data.items():
        pairs = image_info['pairs']
        class_name = image_info['class']
        
        # 获取图像尺寸
        image_path = os.path.join(images_dir, image_name)
        image = Image.open(image_path)
        img_width, img_height = image.size
        
        # 初始化类别宽高列表
        if class_name not in width_by_class:
            width_by_class[class_name] = []
            height_by_class[class_name] = []
        
        # 分析每个kept的小box
        for large_box, small_box in pairs:
            box_width = small_box[2] - small_box[0]
            box_height = small_box[3] - small_box[1]
            aspect_ratio = box_height / box_width
            
            small_box_widths.append(box_width)
            small_box_heights.append(box_height)
            width_by_class[class_name].append(box_width)
            height_by_class[class_name].append(box_height)
            aspect_ratios.append(aspect_ratio)
    
    if not small_box_widths:
        print("  没有kept的小box！")
        return
    
    # 总体统计
    print(f"总kept小box数量: {len(small_box_widths)}")
    
    # 宽度统计
    print(f"\n小box宽度统计:")
    print(f"  平均宽度: {sum(small_box_widths)/len(small_box_widths):.0f} 像素")
    print(f"  最大宽度: {max(small_box_widths):.0f} 像素")
    print(f"  最小宽度: {min(small_box_widths):.0f} 像素")
    print(f"  中位数宽度: {sorted(small_box_widths)[len(small_box_widths)//2]:.0f} 像素")
    
    # 高度统计
    print(f"\n小box高度统计:")
    print(f"  平均高度: {sum(small_box_heights)/len(small_box_heights):.0f} 像素")
    print(f"  最大高度: {max(small_box_heights):.0f} 像素")
    print(f"  最小高度: {min(small_box_heights):.0f} 像素")
    print(f"  中位数高度: {sorted(small_box_heights)[len(small_box_heights)//2]:.0f} 像素")
    
    # 宽高比统计
    print(f"\n小box宽高比统计:")
    print(f"  平均宽高比: {sum(aspect_ratios)/len(aspect_ratios):.2f}")
    print(f"  最大宽高比: {max(aspect_ratios):.2f}")
    print(f"  最小宽高比: {min(aspect_ratios):.2f}")
    print(f"  中位数宽高比: {sorted(aspect_ratios)[len(aspect_ratios)//2]:.2f}")
    
    # 宽度区间分布
    print(f"\n小box宽度区间分布:")
    width_ranges = [
        (0, 100, "< 100"),
        (100, 200, "100-200"),
        (200, 400, "200-400"),
        (400, 600, "400-600"),
        (600, 800, "600-800"),
        (800, float('inf'), "> 800")
    ]
    
    for min_w, max_w, label in width_ranges:
        count = sum(1 for w in small_box_widths if min_w <= w < max_w)
        percentage = count / len(small_box_widths) * 100
        print(f"  {label:>8} 像素: {count:>4} 个 ({percentage:>5.1f}%)")
    
    # 高度区间分布
    print(f"\n小box高度区间分布:")
    height_ranges = [
        (0, 100, "< 100"),
        (100, 200, "100-200"),
        (200, 400, "200-400"),
        (400, 600, "400-600"),
        (600, 800, "600-800"),
        (800, float('inf'), "> 800")
    ]
    
    for min_h, max_h, label in height_ranges:
        count = sum(1 for h in small_box_heights if min_h <= h < max_h)
        percentage = count / len(small_box_heights) * 100
        print(f"  {label:>8} 像素: {count:>4} 个 ({percentage:>5.1f}%)")
    
    # 宽高比区间分布
    print(f"\n小box宽高比区间分布:")
    ratio_ranges = [
        (0, 0.5, "< 0.5 (宽矩形)"),
        (0.5, 0.8, "0.5-0.8"),
        (0.8, 1.2, "0.8-1.2 (近正方形)"),
        (1.2, 1.5, "1.2-1.5"),
        (1.5, 2.0, "1.5-2.0"),
        (2.0, float('inf'), "> 2.0 (高矩形)")
    ]
    
    for min_r, max_r, label in ratio_ranges:
        count = sum(1 for r in aspect_ratios if min_r <= r < max_r)
        percentage = count / len(aspect_ratios) * 100
        print(f"  {label:>15}: {count:>4} 个 ({percentage:>5.1f}%)")
    
    # 按类别统计
    print(f"\n按类别统计小box尺寸:")
    for class_name in sorted(width_by_class.keys()):
        widths = width_by_class[class_name]
        heights = height_by_class[class_name]
        if widths:
            avg_width = sum(widths) / len(widths)
            avg_height = sum(heights) / len(heights)
            print(f"  {class_name:>8}: {len(widths):>3} 个, 平均 {avg_width:>5.0f}x{avg_height:>5.0f} 像素")
    
    # 宽度百分位数
    sorted_widths = sorted(small_box_widths)
    percentiles = [10, 25, 50, 75, 90, 95, 99]
    print(f"\n小box宽度百分位数:")
    for p in percentiles:
        idx = int(len(sorted_widths) * p / 100)
        idx = min(idx, len(sorted_widths) - 1)
        print(f"  第{p:>2}百分位: {sorted_widths[idx]:>6.0f} 像素")
    
    # 高度百分位数
    sorted_heights = sorted(small_box_heights)
    print(f"\n小box高度百分位数:")
    for p in percentiles:
        idx = int(len(sorted_heights) * p / 100)
        idx = min(idx, len(sorted_heights) - 1)
        print(f"  第{p:>2}百分位: {sorted_heights[idx]:>6.0f} 像素")
    
    return {
        'total_count': len(small_box_widths),
        'widths': small_box_widths,
        'heights': small_box_heights,
        'aspect_ratios': aspect_ratios,
        'width_by_class': width_by_class,
        'height_by_class': height_by_class
    }


def visualize_filtering_results(analysis_data, images_dir, vis_output_dir, num_samples=8):
    """可视化过滤结果：每个pair单独保存一张图"""
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np
    from io import BytesIO
    
    os.makedirs(vis_output_dir, exist_ok=True)
    
    print(f"\n=== 创建过滤结果可视化 ===")
    
    kept_count = 0
    rejected_count = 0
    
    for image_name, data in analysis_data.items():
        kept_pairs = data['kept']
        rejected_pairs = data['rejected']
        class_name = data['class']
        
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
            
            # 创建可视化
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            ax.imshow(image_array)
            ax.set_title(f'KEPT Pair\n{image_name} ({class_name}) - Ratio: {ratio:.1%}', fontsize=14)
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
            output_filename = f'kept_{kept_count+1}_{os.path.splitext(image_name)[0]}_pair{i+1}.jpg'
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
            
            # 创建可视化
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            ax.imshow(image_array)
            ax.set_title(f'REJECTED Pair\n{image_name} ({class_name}) - Ratio: {ratio:.1%}', fontsize=14)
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
            output_filename = f'rejected_{rejected_count+1}_{os.path.splitext(image_name)[0]}_pair{i+1}.jpg'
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



if __name__ == "__main__":
    # 设置路径
    input_json_path = "your_absolute_dataset_path/CUHKCrop/metas/boxes_cuhkcrop.json"
    images_dir = "your_absolute_dataset_path/CUHKCrop/images"
    output_json_template = "your_absolute_dataset_path/CUHKCrop/metas/boxes_zoomin_small0.5_{num}.json"
    vis_output_dir = "your_absolute_dataset_path/CUHKCrop/visualization"
    
    print("=== CUHK Crop 大Box配对器 ===")
    print(f"输入文件: {input_json_path}")
    print(f"图像目录: {images_dir}")
    print(f"输出模板: {output_json_template}")
    print(f"过滤条件: 保留面积比值 < 50% 的box pairs")
    print()
    
    # 处理box pairs (先用临时路径)
    temp_output_path = output_json_template.replace("_{num}", "_temp")
    output_data = process_box_pairs(input_json_path, images_dir, temp_output_path, threshold=0.5)
    
    # 计算实际的pair数量并生成最终文件名
    total_pairs = sum(len(image_info['pairs']) for image_info in output_data.values())
    if total_pairs >= 1000:
        num_str = f"{total_pairs//1000}k"
    else:
        num_str = str(total_pairs)
    
    final_output_path = output_json_template.format(num=num_str)
    
    # 重命名文件
    shutil.move(temp_output_path, final_output_path)
    
    print(f"✓ 文件已重命名为: {final_output_path}")
    
    # 分析输出数据
    analyze_output_data(output_data, images_dir)
    
    # 详细分析kept的小box宽高
    dimension_stats = analyze_kept_small_box_dimensions(output_data, images_dir)
    
    # 准备可视化数据格式
    analysis_data = {}
    for image_name, image_info in output_data.items():
        pairs = image_info['pairs']
        class_name = image_info['class']
        
        kept_pairs = []
        for large_box, small_box in pairs:
            ratio = calculate_area_ratio(small_box, large_box)
            kept_pairs.append({
                'large_box': large_box,
                'small_box': small_box,
                'ratio': ratio
            })
        
        analysis_data[image_name] = {
            'kept': kept_pairs,
            'rejected': [],  # 这个脚本只保存kept的pairs
            'class': class_name
        }
    
    # 调用可视化函数
    print(f"\n=== 生成可视化 ===")
    visualize_filtering_results(analysis_data, images_dir, vis_output_dir, num_samples=10)
    
    print(f"\n✓ 处理完成！")
    print(f"✓ 输出JSON: {final_output_path}")
    print(f"✓ 可视化目录: {vis_output_dir}")
    print(f"✓ 输出格式: pairs数组包含[large_box, small_box]") 