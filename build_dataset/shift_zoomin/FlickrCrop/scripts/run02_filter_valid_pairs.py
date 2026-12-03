#!/usr/bin/env python3
import json
import os


def calculate_ratio_tag(box):
    """定义比例判断函数"""
    h = box[3] - box[1]
    w = box[2] - box[0]
    suffix = "h>w" if h > w else "h<w"
    ratio = max(w, h) / min(w, h)
    if 1. <= ratio < 1.1:    # common
        return '1x1'    # = 1.
    elif 1.1 <= ratio < 1.23:    # rare
        return f'7x6_{suffix}'    # = 1.17
    elif 1.23 <= ratio < 1.43:    # common
        return f'4x3_{suffix}'    # = 1.33
    elif 1.43 <= ratio < 1.68:    # less
        return f'3x2_{suffix}'    # = 1.5
    elif 1.68 <= ratio < 1.88:    # common
        return f'16x9_{suffix}'    # = 1.78
    elif 1.88 <= ratio <= 2.3:    # common, half: 1.88-2.0, half: 2.0-2.3
        return f'2x1_{suffix}'    # = 2.
    else:
        return None


def calculate_intersection_ratio(box1, box2):
    """计算两个box的交叉面积占各自面积的比例"""
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # 计算交叉区域
    ix1 = max(x1_1, x1_2)
    iy1 = max(y1_1, y1_2)
    ix2 = min(x2_1, x2_2)
    iy2 = min(y2_1, y2_2)
    
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0, 0.0  # 没有交叉
    
    intersection_area = (ix2 - ix1) * (iy2 - iy1)
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    
    ratio1 = intersection_area / area1 if area1 > 0 else 0
    ratio2 = intersection_area / area2 if area2 > 0 else 0
    
    return ratio1, ratio2


def is_box_inside_and_smaller(box1, box2):
    x1_1, y1_1, x2_1, y2_1 = box1
    x1_2, y1_2, x2_2, y2_2 = box2
    
    # 判断box2是否完全在box1内部
    inside = (x1_2 >= x1_1 and y1_2 >= y1_1 and x2_2 <= x2_1 and y2_2 <= y2_1)
    
    # 计算面积比
    area1 = (x2_1 - x1_1) * (y2_1 - y1_1)
    area2 = (x2_2 - x1_2) * (y2_2 - y1_2)
    # box2 hq, box1 lq, box2不能小于box1的60%, 否则接近zoom in任务
    area_ratio = area2 / area1 if area1 > 0 else 0

    return inside, area_ratio


def get_min_side_length(box):
    """计算box的最小边长"""
    sr_times = 4
    x1, y1, x2, y2 = box
    width = x2 - x1
    height = y2 - y1
    return sr_times * min(width, height)


def is_valid_pair(box1, box2):
    """检查两个item是否可以组成有效的pair"""
    # 检查ratio是否一致
    ratio_tag_1 = calculate_ratio_tag(box1)
    ratio_tag_2 = calculate_ratio_tag(box2) 
    if ratio_tag_1 is None or ratio_tag_2 is None or ratio_tag_1 != ratio_tag_2:
        return False

    # 检查最小边长
    if get_min_side_length(box1) <= 512 or get_min_side_length(box2) <= 512:
        return False

    # 检查交叉面积比例
    ratio1, ratio2 = calculate_intersection_ratio(box1, box2)
    if ratio1 <= 0.2 or ratio2 <= 0.2:
        return False

    # 检查box是否在原图内
    inside, area_ratio = is_box_inside_and_smaller(box1, box2)
    if inside and area_ratio <= 0.6:
        return False

    return True


def filter_valid_pairs(data):
    """过滤aspect ratio一致的pairs"""
    
    filtered_data = []
    total_original_pairs = 0
    total_kept_pairs = 0
    total_removed_pairs = 0
    
    stats = {
        'total_images': len(data),
        'total_original_pairs': 0,
        'total_kept_pairs': 0,
        'total_removed_pairs': 0,
        'images_with_pairs': 0,
        'images_without_pairs': 0
    }
    
    for image_data in data:
        url = image_data["url"]
        crops = image_data["crops"]
        
        filtered_crops = []
        
        for crop_data in crops:
            crop_1 = crop_data["crop_1"]
            crop_0 = crop_data["crop_0"]
            total_original_pairs += 1
            
            if crop_data["vote_for_1"] == 5:
                assert crop_data["vote_for_0"] == 0
                better_crop, worse_crop = crop_1, crop_0
            else:
                assert crop_data["vote_for_1"] == 0
                better_crop, worse_crop = crop_0, crop_1
            
            if is_valid_pair(worse_crop, better_crop):
                filtered_crops.append(crop_data)
                total_kept_pairs += 1
            else:
                total_removed_pairs += 1

        # 如果这张图像还有剩余的crops，则保留
        if filtered_crops:
            filtered_image_data = {
                "url": url,
                "flickr_photo_id": image_data["flickr_photo_id"],
                "crops": filtered_crops
            }
            filtered_data.append(filtered_image_data)
            stats['images_with_pairs'] += 1
        else:
            stats['images_without_pairs'] += 1
    
    stats['total_original_pairs'] = total_original_pairs
    stats['total_kept_pairs'] = total_kept_pairs
    stats['total_removed_pairs'] = total_removed_pairs
    
    return filtered_data, stats


def main():
    input_json_path = "your_absolute_dataset_path/FlickrCrop/metas/filtered_5vs0_ranking_annotation.json"
    output_json_path = "your_absolute_dataset_path/FlickrCrop/metas/filtered_5vs0_valid.json"
    
    print(f"=== FlickrCrop Ratio Consistent Pairs Filter ===")
    print(f"输入文件: {input_json_path}")
    print(f"输出文件: {output_json_path}")
    
    # 加载JSON数据
    print(f"\n正在加载数据...")
    with open(input_json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    print(f"原始图像数量: {len(data)}")
    original_pairs = sum(len(img_data["crops"]) for img_data in data)
    print(f"原始crop pair数量: {original_pairs}")
    
    # 过滤ratio一致的pairs
    print(f"\n正在过滤ratio一致的pairs...")
    filtered_data, stats = filter_valid_pairs(data)
    
    # 打印统计信息
    print(f"\n=== 过滤统计 ===")
    print(f"原始图像数量: {stats['total_images']}")
    print(f"保留图像数量: {stats['images_with_pairs']}")
    print(f"移除图像数量: {stats['images_without_pairs']}")
    print(f"")
    print(f"原始crop pair数量: {stats['total_original_pairs']}")
    print(f"保留crop pair数量: {stats['total_kept_pairs']}")
    print(f"移除crop pair数量: {stats['total_removed_pairs']}")
    print(f"保留比例: {stats['total_kept_pairs']/stats['total_original_pairs']*100:.1f}%")
    
    # 保存过滤后的数据
    print(f"\n正在保存过滤后的数据...")
    os.makedirs(os.path.dirname(output_json_path), exist_ok=True)
    with open(output_json_path, 'w', encoding='utf-8') as f:
        json.dump(filtered_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n=== 过滤完成 ===")
    print(f"过滤后的数据保存在: {output_json_path}")
    print(f"最终包含 {len(filtered_data)} 张图像，{stats['total_kept_pairs']} 个crop pairs")


if __name__ == "__main__":
    main() 