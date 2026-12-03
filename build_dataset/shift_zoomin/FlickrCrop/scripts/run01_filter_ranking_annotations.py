#!/usr/bin/env python3
"""
FlickrCrop 5:0投票比例可视化器
只显示5:0投票比例的crop对比
"""

import json
import os
import matplotlib.pyplot as plt
from PIL import Image
import numpy as np
from io import BytesIO
import random

def calculate_aspect_ratio(crop):
    """计算crop的宽高比（crop格式为[left, top, width, height]）"""
    left, top, width, height = crop
    return height / width if width > 0 else 0

def get_vote_category(vote_for_1, vote_for_0):
    """获取投票类别，只保留5:0"""
    if (vote_for_1 == 5 and vote_for_0 == 0) or (vote_for_0 == 5 and vote_for_1 == 0):
        return "5vs0"
    else:
        return "other"

def get_winner_and_loser_crops(vote_for_1, vote_for_0, crop_1, crop_0):
    """获取获胜和失败的crop（返回winner_crop, loser_crop）"""
    if vote_for_1 > vote_for_0:
        return crop_1, crop_0  # crop_1获胜
    else:
        return crop_0, crop_1  # crop_0获胜

def visualize_vote_categories():
    """可视化5:0投票比例的crop对比"""
    
    input_file = 'your_absolute_dataset_path/FlickrCrop/ranking_annotation.json'
    images_dir = 'your_absolute_dataset_path/FlickrCrop/images'
    output_dir = 'your_absolute_dataset_path/FlickrCrop/vote_visualization'
    output_json = 'your_absolute_dataset_path/FlickrCrop/metas/filtered_5vs0_ranking_annotation.json'
    
    print("=== FlickrCrop 5:0投票比例可视化器 ===")
    print(f"输入文件: {input_file}")
    print(f"图像目录: {images_dir}")
    print(f"输出目录: {output_dir}")
    print(f"输出JSON: {output_json}")
    
    # 创建输出目录
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(output_json), exist_ok=True)  # 确保metas目录存在
    
    # 读取数据
    print("\n正在读取数据...")
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"读取完成，共 {len(data)} 张图像")
    
    # 收集5:0投票的pairs
    vote_5vs0_pairs = []
    filtered_data = []  # 用于保存JSON
    
    print("\n正在筛选5:0投票数据...")
    for image_data in data:
        url = image_data['url']
        flickr_photo_id = image_data['flickr_photo_id']
        image_filename = os.path.basename(url)
        
        filtered_crops = []  # 当前图像的5:0投票crops
        
        for crop_pair in image_data['crops']:
            vote_for_1 = crop_pair['vote_for_1']
            vote_for_0 = crop_pair['vote_for_0']
            crop_1 = crop_pair['crop_1']
            crop_0 = crop_pair['crop_0']
            
            category = get_vote_category(vote_for_1, vote_for_0)
            if category == "5vs0":
                # 保存到可视化列表
                winner_crop, loser_crop = get_winner_and_loser_crops(vote_for_1, vote_for_0, crop_1, crop_0)
                
                vote_5vs0_pairs.append({
                    'image_filename': image_filename,
                    'flickr_photo_id': flickr_photo_id,
                    'winner_crop': winner_crop,
                    'loser_crop': loser_crop,
                    'vote_for_1': vote_for_1,
                    'vote_for_0': vote_for_0
                })
                
                # 保存到JSON格式
                filtered_crops.append(crop_pair)
        
        # 如果这张图像有5:0投票的crops，加入到filtered_data
        if filtered_crops:
            filtered_image_data = {
                'url': url,
                'flickr_photo_id': flickr_photo_id,
                'crops': filtered_crops
            }
            filtered_data.append(filtered_image_data)
    
    print(f"找到 {len(vote_5vs0_pairs)} 个5:0投票pairs")
    print(f"涉及 {len(filtered_data)} 张图像")
    
    # 保存筛选后的JSON数据
    print(f"\n保存筛选后的数据到: {output_json}")
    with open(output_json, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, indent=2, ensure_ascii=False)
    
    if not vote_5vs0_pairs:
        print("没有找到5:0投票的数据")
        return
    
    # 设置matplotlib
    plt.rcParams['font.family'] = ['DejaVu Sans']
    
    # 可视化20张图像
    samples_count = 20
    
    print(f"\n正在可视化5:0投票比例 ({len(vote_5vs0_pairs)} pairs available)")
    
    # 随机选择样本
    selected_pairs = random.sample(vote_5vs0_pairs, min(samples_count, len(vote_5vs0_pairs)))
    
    for i, pair_data in enumerate(selected_pairs):
        image_filename = pair_data['image_filename']
        flickr_photo_id = pair_data['flickr_photo_id']
        winner_crop = pair_data['winner_crop']
        loser_crop = pair_data['loser_crop']
        vote_for_1 = pair_data['vote_for_1']
        vote_for_0 = pair_data['vote_for_0']
        
        image_path = os.path.join(images_dir, image_filename)
        
        # 检查图像文件是否存在
        if not os.path.exists(image_path):
            print(f"  跳过 {image_filename}：文件不存在")
            continue
        
        # 加载图像
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        img_width, img_height = image.size
        
        # 裁剪失败的crop (0票)
        loser_left, loser_top, loser_width, loser_height = loser_crop
        loser_right = loser_left + loser_width
        loser_bottom = loser_top + loser_height
        
        # 确保裁剪区域在图像范围内
        loser_left = max(0, min(loser_left, img_width))
        loser_top = max(0, min(loser_top, img_height))
        loser_right = max(loser_left, min(loser_right, img_width))
        loser_bottom = max(loser_top, min(loser_bottom, img_height))
        
        loser_cropped = image.crop((loser_left, loser_top, loser_right, loser_bottom))
        
        # 裁剪获胜的crop (5票)
        winner_left, winner_top, winner_width, winner_height = winner_crop
        winner_right = winner_left + winner_width
        winner_bottom = winner_top + winner_height
        
        # 确保裁剪区域在图像范围内
        winner_left = max(0, min(winner_left, img_width))
        winner_top = max(0, min(winner_top, img_height))
        winner_right = max(winner_left, min(winner_right, img_width))
        winner_bottom = max(winner_top, min(winner_bottom, img_height))
        
        winner_cropped = image.crop((winner_left, winner_top, winner_right, winner_bottom))
        
        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 左边：失败的crop (0票)
        ax1.imshow(np.array(loser_cropped))
        ax1.set_title(f'0 Votes Crop', fontsize=14, fontweight='bold')
        ax1.set_xticks([])
        ax1.set_yticks([])
        
        # 右边：获胜的crop (5票)
        ax2.imshow(np.array(winner_cropped))
        ax2.set_title(f'5 Votes Crop', fontsize=14, fontweight='bold')
        ax2.set_xticks([])
        ax2.set_yticks([])
        
        # 设置整体标题
        fig.suptitle(f'5 VS 0 Vote Comparison\nImage: {flickr_photo_id}', 
                   fontsize=16, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存图像
        output_filename = f"5vs0_{i+1:02d}_{flickr_photo_id}.jpg"
        output_path = os.path.join(output_dir, output_filename)
        
        # 保存为JPG格式
        buf = BytesIO()
        plt.savefig(buf, format='png', dpi=150, bbox_inches='tight')
        buf.seek(0)
        
        # 转换为JPG
        temp_img = Image.open(buf)
        if temp_img.mode != 'RGB':
            temp_img = temp_img.convert('RGB')
        temp_img.save(output_path, 'JPEG', quality=95, optimize=True)
        
        plt.close()
        buf.close()
        
        print(f"  保存: {output_filename}")
    
    print(f"\n✓ 完成！")
    print(f"JSON文件: {output_json}")
    print(f"可视化目录: {output_dir}")
    print(f"筛选结果: {len(filtered_data)} 张图像，{len(vote_5vs0_pairs)} 个5:0投票pairs")

if __name__ == "__main__":
    # 设置随机种子以确保可重现的结果
    random.seed(42)
    
    visualize_vote_categories() 