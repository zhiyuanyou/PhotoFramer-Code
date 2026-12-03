#!/usr/bin/env python3
"""
验证SACD数据集的坐标格式
判断是[x1, y1, x2, y2]还是[x1, y1, w, h]
"""

import json
import os
from PIL import Image
import numpy as np

def verify_coordinate_format():
    """验证坐标格式"""
    
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    images_dir = 'your_absolute_dataset_path/SACD/images'
    
    print(f"=== SACD 坐标格式验证 ===")
    
    # 获取JSON文件
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    
    print(f"找到 {len(json_files)} 个annotation文件")
    
    # 分析前10个文件
    for i, filename in enumerate(sorted(json_files)[:10]):
        print(f"\n📋 分析文件 {i+1}: {filename}")
        
        # 提取图像ID
        image_id = filename.split('_')[0]
        image_filename = f"{image_id}.jpg"
        image_path = os.path.join(images_dir, image_filename)
        
        # 读取annotation
        annotation_path = os.path.join(annotations_dir, filename)
        with open(annotation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取图像尺寸
        image_width, image_height = None, None
        if os.path.exists(image_path):
            with Image.open(image_path) as img:
                image_width, image_height = img.size
            print(f"   图像尺寸: {image_width} x {image_height}")
        else:
            print(f"   ⚠️  图像文件不存在: {image_filename}")
        
        # 分析best_box
        best_box = data.get('best_box', [[]])[0] if data.get('best_box') else []
        if best_box:
            x1, y1, x2, y2 = best_box
            print(f"   best_box: {best_box}")
            print(f"   假设[x1,y1,x2,y2]: 宽度={x2-x1}, 高度={y2-y1}")
            print(f"   假设[x,y,w,h]: 宽度={x2}, 高度={y2}")
            
            # 验证坐标合理性
            if image_width and image_height:
                # 检查[x1,y1,x2,y2]格式的合理性
                if (0 <= x1 < x2 <= image_width and 
                    0 <= y1 < y2 <= image_height and 
                    x2-x1 > 0 and y2-y1 > 0):
                    print(f"   ✅ [x1,y1,x2,y2]格式合理")
                else:
                    print(f"   ❌ [x1,y1,x2,y2]格式不合理")
                
                # 检查[x,y,w,h]格式的合理性
                if (0 <= x1 <= image_width and 
                    0 <= y1 <= image_height and 
                    x1 + x2 <= image_width and 
                    y1 + y2 <= image_height and 
                    x2 > 0 and y2 > 0):
                    print(f"   ✅ [x,y,w,h]格式合理")
                else:
                    print(f"   ❌ [x,y,w,h]格式不合理")
        
        # 分析几个crop_box
        crop_boxes = data.get('crop_box', [])
        if crop_boxes:
            print(f"   crop_box数量: {len(crop_boxes)}")
            
            # 分析前3个crop_box
            for j, crop_box in enumerate(crop_boxes[:3]):
                x1, y1, x2, y2 = crop_box
                print(f"   crop_box[{j}]: {crop_box}")
                
                if image_width and image_height:
                    # 检查[x1,y1,x2,y2]格式
                    format1_valid = (0 <= x1 < x2 <= image_width and 
                                   0 <= y1 < y2 <= image_height)
                    
                    # 检查[x,y,w,h]格式  
                    format2_valid = (0 <= x1 <= image_width and 
                                   0 <= y1 <= image_height and 
                                   x1 + x2 <= image_width and 
                                   y1 + y2 <= image_height and 
                                   x2 > 0 and y2 > 0)
                    
                    print(f"     [x1,y1,x2,y2]: {'✅' if format1_valid else '❌'}")
                    print(f"     [x,y,w,h]: {'✅' if format2_valid else '❌'}")

def analyze_coordinate_statistics():
    """通过统计分析判断坐标格式"""
    
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    images_dir = 'your_absolute_dataset_path/SACD/images'
    
    print(f"\n=== 坐标统计分析 ===")
    
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    
    # 收集所有坐标数据
    all_best_boxes = []
    all_crop_boxes = []
    image_dimensions = []
    
    # 分析前50个文件
    for filename in sorted(json_files)[:50]:
        annotation_path = os.path.join(annotations_dir, filename)
        
        with open(annotation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 获取图像尺寸
        image_id = filename.split('_')[0]
        image_filename = f"{image_id}.jpg"
        image_path = os.path.join(images_dir, image_filename)
        
        if os.path.exists(image_path):
            with Image.open(image_path) as img:
                w, h = img.size
                image_dimensions.append((w, h))
        
        # 收集box数据
        best_box = data.get('best_box', [[]])[0] if data.get('best_box') else []
        if best_box:
            all_best_boxes.append(best_box)
        
        crop_boxes = data.get('crop_box', [])
        all_crop_boxes.extend(crop_boxes)
    
    print(f"收集了 {len(all_best_boxes)} 个best_box")
    print(f"收集了 {len(all_crop_boxes)} 个crop_box")
    print(f"收集了 {len(image_dimensions)} 个图像尺寸")
    
    if image_dimensions:
        widths = [w for w, h in image_dimensions]
        heights = [h for w, h in image_dimensions]
        print(f"图像宽度范围: {min(widths)} - {max(widths)}")
        print(f"图像高度范围: {min(heights)} - {max(heights)}")
        print(f"常见图像尺寸: {set(image_dimensions)}")
    
    # 分析坐标范围
    all_boxes = all_best_boxes + all_crop_boxes
    if all_boxes:
        x1_values = [box[0] for box in all_boxes]
        y1_values = [box[1] for box in all_boxes]
        x2_values = [box[2] for box in all_boxes]
        y2_values = [box[3] for box in all_boxes]
        
        print(f"\n坐标统计:")
        print(f"  第1个值(x1或x)范围: {min(x1_values)} - {max(x1_values)}")
        print(f"  第2个值(y1或y)范围: {min(y1_values)} - {max(y1_values)}")
        print(f"  第3个值(x2或w)范围: {min(x2_values)} - {max(x2_values)}")
        print(f"  第4个值(y2或h)范围: {min(y2_values)} - {max(y2_values)}")
        
        # 计算假设为[x1,y1,x2,y2]时的宽高
        widths_format1 = [x2 - x1 for x1, y1, x2, y2 in all_boxes if x2 > x1]
        heights_format1 = [y2 - y1 for x1, y1, x2, y2 in all_boxes if y2 > y1]
        
        if widths_format1 and heights_format1:
            print(f"\n假设[x1,y1,x2,y2]格式:")
            print(f"  计算宽度范围: {min(widths_format1)} - {max(widths_format1)}")
            print(f"  计算高度范围: {min(heights_format1)} - {max(heights_format1)}")
            print(f"  有效框数量: {len(widths_format1)}/{len(all_boxes)}")
        
        # 如果是[x,y,w,h]格式，第3、4个值就是宽高
        print(f"\n假设[x,y,w,h]格式:")
        print(f"  宽度范围: {min(x2_values)} - {max(x2_values)}")
        print(f"  高度范围: {min(y2_values)} - {max(y2_values)}")

def make_final_judgment():
    """做出最终判断"""
    
    print(f"\n=== 最终判断 ===")
    
    # 基于之前的分析给出判断
    annotations_dir = 'your_absolute_dataset_path/SACD/annotations'
    images_dir = 'your_absolute_dataset_path/SACD/images'
    
    # 测试一个具体的例子
    json_files = [f for f in os.listdir(annotations_dir) if f.endswith('.json')]
    
    for filename in sorted(json_files)[:3]:
        annotation_path = os.path.join(annotations_dir, filename)
        
        with open(annotation_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        image_id = filename.split('_')[0]
        image_path = os.path.join(images_dir, f"{image_id}.jpg")
        
        if os.path.exists(image_path):
            with Image.open(image_path) as img:
                img_w, img_h = img.size
            
            best_box = data.get('best_box', [[]])[0] if data.get('best_box') else []
            if best_box:
                x1, y1, x2, y2 = best_box
                
                print(f"\n🔍 测试案例: {filename}")
                print(f"  图像尺寸: {img_w} x {img_h}")
                print(f"  best_box: {best_box}")
                
                # 测试两种格式
                format1_ok = 0 <= x1 < x2 <= img_w and 0 <= y1 < y2 <= img_h
                format2_ok = (0 <= x1 <= img_w and 0 <= y1 <= img_h and 
                            x1 + x2 <= img_w and y1 + y2 <= img_h and x2 > 0 and y2 > 0)
                
                print(f"  [x1,y1,x2,y2]检验: {'✅ 通过' if format1_ok else '❌ 失败'}")
                print(f"  [x,y,w,h]检验: {'✅ 通过' if format2_ok else '❌ 失败'}")
                
                if format1_ok and not format2_ok:
                    print(f"  → 明确判断: [x1,y1,x2,y2]格式")
                elif format2_ok and not format1_ok:
                    print(f"  → 明确判断: [x,y,w,h]格式")
                elif format1_ok and format2_ok:
                    print(f"  → 两种格式都可能，需要更多证据")
                else:
                    print(f"  → 两种格式都不合理，数据可能有问题")
            break

if __name__ == "__main__":
    verify_coordinate_format()
    analyze_coordinate_statistics()
    make_final_judgment() 