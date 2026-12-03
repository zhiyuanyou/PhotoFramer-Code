#!/usr/bin/env python3
"""
FLMS Small Box Cropping Script

读取flms_zoom_pairs.json，对每个pair中的small_box进行裁剪
原图像来自results_x4目录（4倍超分），box坐标需要x4
保存到crops_x4文件夹，命名格式：{img_name}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos5.0.jpg
"""

import json
import os
from PIL import Image
from concurrent.futures import ThreadPoolExecutor, as_completed


def get_aspect_ratio_tag(box):
    """定义比例判断函数"""
    x1, y1, x2, y2 = box
    h = y2 - y1
    w = x2 - x1
    ratio = max(w, h) / min(w, h)
    
    if 1. <= ratio < 1.1:    # 正方形
        return '1_1', ratio    # ≈ 1.0
    elif 1.1 <= ratio < 1.23:    # 7:6比例
        return '7_6', ratio    # ≈ 1.17
    elif 1.23 <= ratio < 1.43:    # 4:3比例
        return '4_3', ratio    # ≈ 1.33
    elif 1.43 <= ratio < 1.68:    # 3:2比例
        return '3_2', ratio    # ≈ 1.5
    elif 1.68 <= ratio < 1.88:    # 16:9比例
        return '16_9', ratio    # ≈ 1.78
    elif 1.88 <= ratio <= 2.29:    # 2:1比例
        return '2_1', ratio    # ≈ 2.0
    else:
        print(f"跳过过大的ratio: {ratio:.3f}")
        return None, ratio


def calculate_ratio_tag(box):
    """计算完整的宽高比标签，包含方向信息"""
    x1, y1, x2, y2 = box
    h = y2 - y1
    w = x2 - x1
    
    base_ratio, ratio_val = get_aspect_ratio_tag(box)
    
    # 如果ratio过大，跳过
    if base_ratio is None:
        return None
    
    if base_ratio == '1_1':
        return "1x1"
    else:
        if h > w:
            return f"{base_ratio.replace('_', 'x')}_h>w"
        else:
            return f"{base_ratio.replace('_', 'x')}_h<w"


def process_one_image(img_name, pairs_data, images_dir, save_dir):
    """处理单张图像的所有small boxes"""
    
    img_name_no_ext = os.path.splitext(img_name)[0]
    img_path = os.path.join(images_dir, img_name)
    
    img = Image.open(img_path).convert('RGB')
    img_w, img_h = img.width, img.height
    
    pairs = pairs_data["pairs"]
    cropped_count = 0
    
    for pair_idx, pair in enumerate(pairs):
        large_box = pair["large_box"]
        small_box = pair["small_box"]
        ratio = pair["ratio"]
        assert ratio < 0.5, f"ratio: {ratio}"
        
        # small_box格式: [x1, y1, x2, y2]
        x1, y1, x2, y2 = small_box
        
        # 坐标x4（因为图像是4倍超分）
        x1_, y1_, x2_, y2_ = 4 * x1, 4 * y1, 4 * x2, 4 * y2
        
        # 验证坐标在图像范围内
        if x1_ < 0 or y1_ < 0 or x2_ > img_w or y2_ > img_h:
            print(f"⚠️  {img_name} - Pair {pair_idx+1}: 坐标超出图像范围 {[x1_, y1_, x2_, y2_]} vs 图像尺寸 {img_w}x{img_h}")
            continue
        
        if x1_ >= x2_ or y1_ >= y2_:
            print(f"⚠️  {img_name} - Pair {pair_idx+1}: 无效坐标 {[x1_, y1_, x2_, y2_]}")
            continue
        
        # 裁剪
        crop = img.crop((x1_, y1_, x2_, y2_))
        crop_w, crop_h = crop.width, crop.height
        
        # 如果裁剪尺寸过大，缩放到最大1024
        max_size = 1024
        if max(crop_w, crop_h) > max_size:
            resize_ratio = max_size / max(crop_w, crop_h)
            new_size = (round(crop_w * resize_ratio), round(crop_h * resize_ratio))
            crop = crop.resize(new_size, resample=Image.LANCZOS)
            print(f"📏 {img_name} - Pair {pair_idx+1}: 缩放 {crop_w}x{crop_h} -> {new_size[0]}x{new_size[1]}")
        
        # 计算ratio_tag
        ratio_tag = calculate_ratio_tag(small_box)
        
        # 如果ratio过大，跳过这个box
        if ratio_tag is None:
            print(f"⚠️  {img_name} - Pair {pair_idx+1}: 跳过box {small_box} (ratio过大)")
            continue
        
        # 生成文件名（使用原始box坐标，不是x4后的）
        crop_name = f"{img_name_no_ext}_x4_{ratio_tag}_box-{x1}-{y1}-{x2}-{y2}_mos5.0.jpg"
        
        # 保存路径：crops_x4/img_name/ratio_tag/crop_name
        save_path = os.path.join(save_dir, img_name_no_ext, ratio_tag, crop_name)
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 保存
        crop.save(save_path, quality=95, optimize=True)
        cropped_count += 1
    
    return cropped_count


def analyze_dataset_before_cropping(data):
    """分析数据集统计信息"""
    print("\n📊 数据集分析:")
    
    total_images = len(data)
    total_pairs = sum(len(img_data["pairs"]) for img_data in data.values())
    
    # 统计ratio分布
    ratios = []
    for img_data in data.values():
        for pair in img_data["pairs"]:
            ratios.append(pair["ratio"])
    
    ratios.sort()
    
    print(f"   总图像数: {total_images}")
    print(f"   总配对数: {total_pairs}")
    print(f"   平均每图配对数: {total_pairs / total_images:.2f}")
    print(f"   Ratio范围: {min(ratios):.3f} - {max(ratios):.3f}")
    print(f"   Ratio均值: {sum(ratios) / len(ratios):.3f}")
    
    # 统计会被跳过的ratio
    skipped_count = 0
    for img_data in data.values():
        for pair in img_data["pairs"]:
            small_box = pair["small_box"]
            if calculate_ratio_tag(small_box) is None:
                skipped_count += 1
    
    print(f"   预计跳过的pairs: {skipped_count} / {total_pairs} ({skipped_count/total_pairs*100:.1f}%)")


def main():
    """主函数"""
    
    # 设置路径
    json_path = "your_absolute_dataset_path/FLMS/metas/flms_zoom_pairs.json"
    images_dir = "your_absolute_dataset_path/FLMS/results_x4"
    save_dir = "your_absolute_dataset_path/FLMS/crops_x4"
    
    print("🎬 FLMS Small Box Cropping Script")
    print("=" * 60)
    print(f"📂 JSON路径: {json_path}")
    print(f"📂 图像目录: {images_dir}")
    print(f"📂 保存目录: {save_dir}")
    
    # 加载JSON数据
    print(f"\n📖 加载数据...")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"✅ 成功加载 {len(data)} 张图像的zoom pairs数据")
    
    # 分析数据集
    analyze_dataset_before_cropping(data)
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 多线程处理
    max_workers = 6
    print(f"\n🔄 使用 {max_workers} 个线程处理...")
    
    total_cropped = 0
    completed_images = 0
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(process_one_image, img_name, pairs_data, images_dir, save_dir): img_name
            for img_name, pairs_data in data.items()
        }
        
        for future in as_completed(futures):
            img_name = futures[future]
            cropped_count = future.result()
            total_cropped += cropped_count
            completed_images += 1
            
            if completed_images % 20 == 0 or completed_images == len(futures):
                print(f"   进度: {completed_images}/{len(futures)} 图像 | 已裁剪: {total_cropped} crops")
    
    # 最终统计
    print("\n" + "=" * 60)
    print("🎉 裁剪完成!")
    print(f"📊 最终统计:")
    print(f"   处理图像: {completed_images}/{len(data)}")
    print(f"   成功裁剪: {total_cropped} crops")
    print(f"   保存目录: {save_dir}")
    
    # 验证保存的文件
    if os.path.exists(save_dir):
        saved_files = 0
        for root, dirs, files in os.walk(save_dir):
            saved_files += len([f for f in files if f.lower().endswith('.jpg')])
        print(f"   验证文件数: {saved_files} 个.jpg文件")
        
        if saved_files == total_cropped:
            print("✅ 文件数量验证通过!")
        else:
            print(f"⚠️  文件数量不匹配: 预期 {total_cropped}, 实际 {saved_files}")


if __name__ == "__main__":
    main() 