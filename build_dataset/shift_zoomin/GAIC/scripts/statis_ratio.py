import os
import json
from collections import defaultdict
from PIL import Image
from tqdm import tqdm

# 设置路径
root_dir = 'your_absolute_dataset_path'
meta_dir = os.path.join(root_dir, 'GAIC/metas')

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
    if 1. <= ratio < 1.1:    # common
        return '1_1', ratio    # = 1.
    elif 1.1 <= ratio < 1.23:    # rare
        return '7_6', ratio    # = 1.17
    elif 1.23 <= ratio < 1.43:    # common
        return '4_3', ratio    # = 1.33
    elif 1.43 <= ratio < 1.68:    # less
        return '3_2', ratio    # = 1.5
    elif 1.68 <= ratio < 1.88:    # common
        return '16_9', ratio    # = 1.78
    elif 1.88 <= ratio <= 2.21:    # common, half: 1.88-2.0, half: 2.0-2.202
        return '2_1', ratio    # = 2.
    else:
        raise ValueError

# 开始遍历每张图
num_dict = {}
num_img_total = 0
for image_path, entries in tqdm(image_to_boxes.items()):
    num_img_total += 1
    # 分组：每张图中的box按比例分类
    ratio_to_entries = defaultdict(list)
    for item in entries:
        tag, ratio = get_aspect_ratio_tag(item['box'])

        if tag not in num_dict:
            num_dict[tag] = 1
        else:
            num_dict[tag] += 1

print(num_dict)
print(num_img_total)
