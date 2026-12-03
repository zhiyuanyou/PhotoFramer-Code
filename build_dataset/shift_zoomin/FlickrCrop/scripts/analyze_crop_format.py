#!/usr/bin/env python3
"""
验证FlickrCrop中crop的坐标格式
"""

import json
import os
from PIL import Image

def verify_crop_format():
    """验证crop格式是[left, top, width, height]还是[left, top, right, bottom]"""
    
    input_file = 'your_absolute_dataset_path/FlickrCrop/ranking_annotation.json'
    images_dir = 'your_absolute_dataset_path/FlickrCrop/images'
    
    print("=== FlickrCrop Crop格式验证器 ===")
    
    # 读取数据
    with open(input_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"总共 {len(data)} 张图像")
    
    # 检查前10张图像的crop数据
    for i, image_data in enumerate(data[:10]):
        url = image_data['url']
        flickr_photo_id = image_data['flickr_photo_id']
        image_filename = os.path.basename(url)
        image_path = os.path.join(images_dir, image_filename)
        
        print(f"\n--- 图像 {i+1}: {flickr_photo_id} ---")
        print(f"文件名: {image_filename}")
        
        # 检查图像尺寸
        if os.path.exists(image_path):
            image = Image.open(image_path)
            img_width, img_height = image.size
            print(f"图像尺寸: {img_width} x {img_height}")
            
            # 检查前3个crop pairs
            for j, crop_pair in enumerate(image_data['crops'][:3]):
                crop_1 = crop_pair['crop_1']
                crop_0 = crop_pair['crop_0']
                
                print(f"  Crop pair {j+1}:")
                print(f"    crop_1: {crop_1}")
                print(f"    crop_0: {crop_0}")
                
                # 分析crop_1
                left1, top1, val3_1, val4_1 = crop_1
                print(f"    crop_1分析:")
                print(f"      如果是[left,top,right,bottom]: left={left1}, top={top1}, right={val3_1}, bottom={val4_1}")
                print(f"        宽度={val3_1-left1}, 高度={val4_1-top1}")
                print(f"        right是否>图像宽度: {val3_1 > img_width}")
                print(f"        bottom是否>图像高度: {val4_1 > img_height}")
                print(f"      如果是[left,top,width,height]: left={left1}, top={top1}, width={val3_1}, height={val4_1}")
                print(f"        右边界={left1+val3_1}, 下边界={top1+val4_1}")
                print(f"        右边界是否>图像宽度: {left1+val3_1 > img_width}")
                print(f"        下边界是否>图像高度: {top1+val4_1 > img_height}")
                
                # 分析crop_0
                left0, top0, val3_0, val4_0 = crop_0
                print(f"    crop_0分析:")
                print(f"      如果是[left,top,right,bottom]: left={left0}, top={top0}, right={val3_0}, bottom={val4_0}")
                print(f"        宽度={val3_0-left0}, 高度={val4_0-top0}")
                print(f"        right是否>图像宽度: {val3_0 > img_width}")
                print(f"        bottom是否>图像高度: {val4_0 > img_height}")
                print(f"      如果是[left,top,width,height]: left={left0}, top={top0}, width={val3_0}, height={val4_0}")
                print(f"        右边界={left0+val3_0}, 下边界={top0+val4_0}")
                print(f"        右边界是否>图像宽度: {left0+val3_0 > img_width}")
                print(f"        下边界是否>图像高度: {top0+val4_0 > img_height}")
                print()
                
                # 检查是否有明显错误的值
                if val3_1 <= left1 or val4_1 <= top1:
                    print(f"    ⚠️  crop_1: 如果是right,bottom格式，存在问题（right<=left 或 bottom<=top）")
                if val3_0 <= left0 or val4_0 <= top0:
                    print(f"    ⚠️  crop_0: 如果是right,bottom格式，存在问题（right<=left 或 bottom<=top）")
                    
                if left1+val3_1 > img_width or top1+val4_1 > img_height:
                    print(f"    ⚠️  crop_1: 如果是width,height格式，边界超出图像")
                if left0+val3_0 > img_width or top0+val4_0 > img_height:
                    print(f"    ⚠️  crop_0: 如果是width,height格式，边界超出图像")
        else:
            print(f"图像文件不存在: {image_path}")
    
    print("\n=== 总结分析 ===")
    print("根据以上分析，检查:")
    print("1. 如果第三、四个值经常大于图像尺寸，可能是right,bottom格式")
    print("2. 如果第三、四个值加上前两个值后大于图像尺寸，可能是width,height格式")
    print("3. 注意检查是否有right<=left或bottom<=top的情况")

if __name__ == "__main__":
    verify_crop_format() 