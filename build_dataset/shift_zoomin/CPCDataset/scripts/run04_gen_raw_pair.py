#!/usr/bin/env python3
import os
import json
import random
random.seed(131)
import re
from collections import defaultdict


def parse_filename(filename):
    """解析文件名，提取图片名、ratio、box坐标、mos值"""
    # 文件名格式: {image_name}_x4_{ratio}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}.jpg
    pattern = r'(.+)_x4_(.+)_box-(\d+)-(\d+)-(\d+)-(\d+)_mos([0-9.]+)\.jpg'
    match = re.match(pattern, filename)
    if match:
        image_name, ratio, x1, y1, x2, y2, mos = match.groups()
    else:
        pattern = r'(.+)_x4_(.+)_box-(\d+)-(\d+)-(\d+)-(\d+)_mos([0-9.]+)_rot([\-0-9.]+)\.jpg'
        match = re.match(pattern, filename)
        assert match, f"Invalid filename: {filename}"
        image_name, ratio, x1, y1, x2, y2, mos, _ = match.groups()
    return {
        'image_name': image_name,
        'ratio': ratio,
        'box': [int(x1), int(y1), int(x2), int(y2)],
        'mos': float(mos),
        'filename': filename
    }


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


def load_image_data(crops_dir):
    """加载所有图片数据"""
    print("Loading image data...")
    data = defaultdict(lambda: defaultdict(list))
    
    for image_dir in os.listdir(crops_dir):
        image_path = os.path.join(crops_dir, image_dir)
        if not os.path.isdir(image_path):
            raise ValueError(f"Image path is not a directory: {image_path}")
            
        for ratio_dir in os.listdir(image_path):
            ratio_path = os.path.join(image_path, ratio_dir)
            if not os.path.isdir(ratio_path):
                raise ValueError(f"Ratio path is not a directory: {ratio_path}")
                
            for filename in os.listdir(ratio_path):
                if not filename.endswith('.jpg'):
                    raise ValueError(f"Filename is not a jpg: {filename}")
                    
                parsed = parse_filename(filename)
                if parsed and parsed['image_name'] == image_dir and parsed['ratio'] == ratio_dir:
                    # 添加完整路径
                    parsed['path'] = f"{image_dir}/{ratio_dir}/{filename}"
                    data[image_dir][ratio_dir].append(parsed)
                else:
                    raise ValueError(f"Parsed filename: {parsed}")
    
    print(f"Loaded data for {len(data)} images")
    return data


def classify_by_mos(image_data):
    """根据MOS值分类图片"""
    classified = defaultdict(lambda: defaultdict(lambda: {'HQ': [], 'LQ': [], 'MQ23': [], 'MQ34': []}))
    
    for image_name, ratios in image_data.items():
        for ratio, items in ratios.items():
            for item in items:
                mos = item['mos']
                assert mos >= 1.0 and mos <= 5.0, f"MOS value is out of range: {mos}"
                if mos >= 4.0:
                    classified[image_name][ratio]['HQ'].append(item)
                elif mos < 2.0:
                    classified[image_name][ratio]['LQ'].append(item)
                elif 2.0 <= mos < 3.0:
                    classified[image_name][ratio]['MQ23'].append(item)
                elif 3.0 <= mos < 4.0:
                    classified[image_name][ratio]['MQ34'].append(item)
                else:
                    raise ValueError(f"Unknown MOS: {mos}")
    return classified


def is_valid_pair(item1, item2):
    """检查两个item是否可以组成有效的pair"""
    # 检查MOS差值
    mos_diff = abs(item1['mos'] - item2['mos'])
    if mos_diff <= 0.6:
        return False

    # 检查最小边长
    if get_min_side_length(item1['box']) <= 512 or get_min_side_length(item2['box']) <= 512:
        return False

    # 检查交叉面积比例
    ratio1, ratio2 = calculate_intersection_ratio(item1['box'], item2['box'])
    if ratio1 <= 0.2 or ratio2 <= 0.2:
        return False

    # 检查box是否在原图内
    inside, area_ratio = is_box_inside_and_smaller(item1['box'], item2['box'])
    if inside and area_ratio <= 0.6:
        return False

    return True


def generate_pairs(classified_data):
    """生成所有类型的配对"""
    print("Generating pairs...")
    
    all_pairs = defaultdict(lambda: defaultdict(list))
    lq_hq_count = 0
    
    # 第一步：生成所有LQ-HQ pairs
    print("Generating LQ-HQ pairs...")
    for image_name, ratios in classified_data.items():
        for ratio, categories in ratios.items():
            lq_items = categories['LQ']
            hq_items = categories['HQ']
            
            for lq_item in lq_items:
                for hq_item in hq_items:
                    if is_valid_pair(lq_item, hq_item):
                        pair = [lq_item['path'], hq_item['path']]
                        all_pairs[image_name][ratio].append(pair)
                        lq_hq_count += 1
    
    print(f"Generated {lq_hq_count} LQ-HQ pairs")
    
    # 计算目标数量
    mq23_hq_target = round(lq_hq_count / 2)
    mq34_hq_target = round(lq_hq_count / 4)

    print(f"Target MQ23-HQ pairs: {mq23_hq_target}")
    print(f"Target MQ34-HQ pairs: {mq34_hq_target}")

    # 收集所有可能的MQ23-HQ和MQ34-HQ pairs
    mq23_hq_candidates = []
    mq34_hq_candidates = []

    for image_name, ratios in classified_data.items():
        for ratio, categories in ratios.items():
            mq23_items = categories['MQ23']
            mq34_items = categories['MQ34']
            hq_items = categories['HQ']

            for mq23_item in mq23_items:
                for hq_item in hq_items:
                    if is_valid_pair(mq23_item, hq_item):
                        mq23_hq_candidates.append((image_name, ratio, mq23_item['path'], hq_item['path']))
            
            for mq34_item in mq34_items:
                for hq_item in hq_items:
                    if is_valid_pair(mq34_item, hq_item):
                        mq34_hq_candidates.append((image_name, ratio, mq34_item['path'], hq_item['path']))
    
    print(f"Found {len(mq23_hq_candidates)} MQ23-HQ candidates")
    print(f"Found {len(mq34_hq_candidates)} MQ34-HQ candidates")
    
    # 随机选择MQ23-HQ pairs
    random.shuffle(mq23_hq_candidates)
    mq23_hq_selected = mq23_hq_candidates[:mq23_hq_target]
    for image_name, ratio, path1, path2 in mq23_hq_selected:
        all_pairs[image_name][ratio].append([path1, path2])

    # 随机选择MQ34-HQ pairs
    random.shuffle(mq34_hq_candidates)
    mq34_hq_selected = mq34_hq_candidates[:mq34_hq_target]
    for image_name, ratio, path1, path2 in mq34_hq_selected:
        all_pairs[image_name][ratio].append([path1, path2])

    print(f"Selected {len(mq23_hq_selected)} MQ23-HQ pairs")
    print(f"Selected {len(mq34_hq_selected)} MQ34-HQ pairs")

    return all_pairs


def split_train_test(all_pairs, train_ratio=0.9):
    """将数据分为训练集和测试集"""
    print("Splitting train/test sets...")
    
    image_names = list(all_pairs.keys())
    random.shuffle(image_names)
    
    split_index = int(len(image_names) * train_ratio)
    train_images = image_names[:split_index]
    test_images = image_names[split_index:]
    
    train_pairs = {img: all_pairs[img] for img in train_images}
    test_pairs = {img: all_pairs[img] for img in test_images}

    print(f"Train images: {len(train_pairs)}")
    print(f"Test images: {len(test_pairs)}")

    return train_pairs, test_pairs


def count_pairs(pairs_dict):
    """统计pair总数"""
    count = 0
    for image_name, ratios in pairs_dict.items():
        for ratio, pairs in ratios.items():
            count += len(pairs)
    return count


def main():
    crops_dir = "your_absolute_dataset_path/CPCDataset/crops_x4_rotate"
    output_dir = "your_absolute_dataset_path/CPCDataset/metas"
    os.makedirs(output_dir, exist_ok=True)

    # 加载数据
    image_data = load_image_data(crops_dir)
    
    # 根据MOS分类
    classified_data = classify_by_mos(image_data)
    
    # 生成配对
    all_pairs = generate_pairs(classified_data)
    
    # 分割训练集和测试集
    train_pairs, test_pairs = split_train_test(all_pairs)
    
    # 统计信息
    train_count = count_pairs(train_pairs)
    test_count = count_pairs(test_pairs)
    total_count = train_count + test_count
    
    print(f"\n=== Final Statistics ===")
    print(f"Total pairs: {total_count}")
    print(f"Train pairs: {train_count}")
    print(f"Test pairs: {test_count}")

    # 保存JSON文件
    train_path = os.path.join(output_dir, "train_shift_rotate_98k.json")
    test_path = os.path.join(output_dir, "test_shift_rotate_11k.json")

    with open(train_path, 'w') as f:
        json.dump(train_pairs, f, indent=2)

    with open(test_path, 'w') as f:
        json.dump(test_pairs, f, indent=2)

    print(f"\nSaved train pairs to: {train_path}")
    print(f"Saved test pairs to: {test_path}")


if __name__ == "__main__":
    main()
