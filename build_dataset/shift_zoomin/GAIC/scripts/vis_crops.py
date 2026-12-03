import os
import json
from collections import defaultdict
from PIL import Image
from tqdm import tqdm

# 设置路径
root_dir = 'your_absolute_dataset_path'
meta_dir = os.path.join(root_dir, 'GAIC/metas')
save_dir = os.path.join(root_dir, 'GAIC/vis_crops')
os.makedirs(save_dir, exist_ok=True)

# 加载数据
with open(os.path.join(meta_dir, 'train_gaic_245k.json')) as f:
    train_data = json.load(f)
with open(os.path.join(meta_dir, 'test_gaic_43k.json')) as f:
    test_data = json.load(f)

data_all = train_data + test_data

# 按照 image 分组
image_to_boxes = defaultdict(list)
for item in data_all:
    image_to_boxes[item['image']].append(item)

# 定义比例判断函数
def get_aspect_ratio_tag(box):
    h = box[3] - box[1]
    w = box[2] - box[0]
    ratio = max(w, h) / min(w, h)
    if 1. <= ratio < 1.1:  # common
        return '1_1'
    elif 1.1 <= ratio < 1.23:  # rare
        return '7_6'
    elif 1.23 <= ratio < 1.43:  # common
        return '4_3'
    elif 1.43 <= ratio < 1.68:  # less
        return '3_2'
    elif 1.68 <= ratio < 1.88:  # common
        return '16_9'
    elif 1.88 <= ratio <= 2.21:  # common, half: 1.88-2.0, half: 2.0-2.202
        return '2_1'
    else:
        raise ValueError

# 开始遍历每张图
for image_path, entries in tqdm(image_to_boxes.items()):
    # 分组：每张图中的box按比例分类
    ratio_to_entries = defaultdict(list)
    for item in entries:
        tag = get_aspect_ratio_tag(item['box'])
        if tag:
            ratio_to_entries[tag].append(item)

    # 对每个比例挑选最高和最低评分
    for ratio_tag, items in ratio_to_entries.items():
        if len(items) == 1:
            continue
        if not items:
            continue

        best = max(items, key=lambda x: x['mos_norm_global'])
        worst = min(items, key=lambda x: x['mos_norm_global'])

        for case in [best, worst]:
            img_full_path = os.path.join(root_dir, case['image'])
            try:
                img = Image.open(img_full_path).convert('RGB')
                w, h = img.width, img.height
                x1, y1, x2, y2 = case['box']
                crop = img.crop((x1, y1, x2, y2))
                assert x2 < w and y2 < h

                # 比例名映射（从 ratio_tag 转换为你要求的命名格式）
                ratio_name = ratio_tag

                # 识别是 best 还是 worst
                score_type = 'best' if case is best else 'worst'

                # 拼接保存文件名
                base_name = os.path.splitext(os.path.basename(case['image']))[0]
                save_name = (
                    f"{base_name}_{ratio_name}_{score_type}_g{case['mos_norm_global']:.2f}_l{case['mos_norm_single']:.2f}.jpg"
                )
                crop.save(os.path.join(save_dir, save_name))
            except Exception as e:
                print(f"Error processing {img_full_path}: {e}")
