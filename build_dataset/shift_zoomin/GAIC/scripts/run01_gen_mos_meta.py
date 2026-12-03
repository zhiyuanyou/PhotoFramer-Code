import os
import json
import random
from collections import defaultdict

random.seed(131)

# 定义比例判断函数
def get_aspect_ratio_tag(box):
    h = box[3] - box[1]
    w = box[2] - box[0]
    ratio = max(w, h) / min(w, h)
    if 1. <= ratio < 1.1:    # common
        return '1x1', ratio    # = 1.
    elif 1.1 <= ratio < 1.23:    # rare
        return '7x6', ratio    # = 1.17
    elif 1.23 <= ratio < 1.43:    # common
        return '4x3', ratio    # = 1.33
    elif 1.43 <= ratio < 1.68:    # less
        return '3x2', ratio    # = 1.5
    elif 1.68 <= ratio < 1.88:    # common
        return '16x9', ratio    # = 1.78
    elif 1.88 <= ratio <= 2.21:    # common, half: 1.88-2.0, half: 2.0-2.202
        return '2x1', ratio    # = 2.
    else:
        raise ValueError

questions = [
    "Can you judge the composition of this image?",
    "Can you rate the composition of this picture?",
    "Could you evaluate the composition of this image?",
    "How would you judge the composition of this image?",
    "How would you rate the composition of this image?",
    "How do you assess the composition of this image?",
    "Rate the composition of this image.",
    "What do you think about the composition of this image?",
    "What is your composition rating for this image?",
    "What's your opinion on the composition of this picture?",
]

# 数据根目录与图片相对目录
root_dir = 'your_absolute_dataset_path'
img_dir = "GAIC/images"

# 存储数据
train_list = []
test_list = []
all_mos = []
image_to_mos = defaultdict(list)

# split 映射到目标列表
split_to_target = {
    'train': train_list,
    'val': train_list,
    'test': test_list
}

# 读取并收集
for split, target_list in split_to_target.items():
    ann_dir = os.path.join(root_dir, 'GAIC/annotations', split)
    for txt_file in sorted(os.listdir(ann_dir)):
        if not txt_file.endswith('.txt'):
            continue
        image_name = os.path.join(img_dir, split, txt_file.replace('.txt', '.jpg'))
        image_path = os.path.join(root_dir, image_name)
        assert os.path.exists(image_path), f"Image not found: {image_path}"

        txt_path = os.path.join(ann_dir, txt_file)
        with open(txt_path, 'r') as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) != 5:
                    raise ValueError(f"Invalid line in {txt_path}: {line}")
                y1, x1, y2, x2 = map(int, parts[:4])
                mos = float(parts[4])
                if mos == -2.0:
                    continue  # 跳过该框
                if mos < 1.0 or mos > 5.0:
                    print(image_name)
                    continue  # 跳过该框

                ratio_tag, ratio = get_aspect_ratio_tag([x1, y1, x2, y2])
                if not ratio_tag == "1x1":
                    h, w = y2 - y1, x2 - x1
                    if h > w:
                        ratio_tag = ratio_tag + "_h>w"
                    else:
                        ratio_tag = ratio_tag + "_h<w"

                entry = {
                    'image': image_name,
                    'box': [x1, y1, x2, y2],
                    'mos': mos,
                    'ratio_tag': ratio_tag,
                    'ratio': ratio,
                }
                target_list.append(entry)
                all_mos.append(mos)
                image_to_mos[image_name].append(mos)

# 全局归一化函数
def normalize(value, vmin, vmax):
    return 1 + 4 * (value - vmin) / (vmax - vmin)


# 从test set采样，使得train:test=9:1
def sample_test_set_by_images(train_list, test_list, target_ratio=0.1):
    """
    基于unique images控制train:test比例
    target_ratio: train:test = target_ratio:1
    """
    # 获取unique images
    train_images = set(entry['image'] for entry in train_list)
    test_images = set(entry['image'] for entry in test_list)

    train_image_count = len(train_images)
    test_image_count = len(test_images)
    total_count = train_image_count + test_image_count
    target_test_count = int(total_count * target_ratio)

    print(f"Original - Train images: {train_image_count}, Test images: {test_image_count}")
    print(f"Target - Train images {total_count - target_test_count}, Test images: {target_test_count}")

    # 如果test images已经符合或小于目标数量，不采样
    if test_image_count <= target_test_count:
        print(f"Test set already appropriate, keeping all {test_image_count} images")
        return train_list, test_list

    # 随机采样test images
    sampled_test_images = random.sample(list(test_images), target_test_count)
    sampled_test_images_set = set(sampled_test_images)

    # 只保留采样的images的entries
    sampled_test_list = [entry for entry in test_list if entry['image'] in sampled_test_images_set]
    removed_test_list = [entry for entry in test_list if entry['image'] not in sampled_test_images_set]
    train_list += removed_test_list

    print(f"Sampled - Train entries: {len(train_list)}, Test entries: {len(sampled_test_list)}")

    return train_list, sampled_test_list


global_min = min(all_mos)
global_max = max(all_mos)

# 添加 norm 字段
for entry in train_list + test_list:
    mos = entry['mos']
    image = entry['image']

    entry['mos_norm_global'] = round(normalize(mos, global_min, global_max), 4)

    mos_list = image_to_mos[image]
    entry['mos_norm_single'] = round(normalize(mos, min(mos_list), max(mos_list)), 4)

    entry["problem"] = random.choice(questions)
    entry["solution"] = entry["mos_norm_global"]

# 保存为 JSON 文件
os.makedirs(os.path.join('your_absolute_dataset_path/GAIC/metas'), exist_ok=True)

# 执行采样
train_list, test_list = sample_test_set_by_images(train_list, test_list, target_ratio=0.1)

print(f"{len(train_list)} into train")
num_train = round(len(train_list) / 1000)
with open(os.path.join(f'your_absolute_dataset_path/GAIC/metas/train_gaic_{num_train}k.json'), 'w') as f:
    train_list = sorted(train_list, key=lambda m: m["image"])
    json.dump(train_list, f, indent=2)

print(f"{len(test_list)} into test")
num_test = round(len(test_list) / 1000)
with open(os.path.join(f'your_absolute_dataset_path/GAIC/metas/test_gaic_{num_test}k.json'), 'w') as f:
    test_list = sorted(test_list, key=lambda m: m["image"])
    json.dump(test_list, f, indent=2)
