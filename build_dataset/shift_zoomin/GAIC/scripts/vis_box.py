import os
import json
import random
random.seed(131)
from collections import defaultdict
from PIL import Image, ImageDraw, ImageFont
from tqdm import tqdm

# 设置路径
root_dir = 'your_absolute_dataset_path'
meta_dir = os.path.join(root_dir, 'GAIC/metas')
save_dir = './vis_boxes_random'
os.makedirs(save_dir, exist_ok=True)

# 加载数据
with open(os.path.join(meta_dir, 'train_gaic_245k.json')) as f:
    train_data = json.load(f)
with open(os.path.join(meta_dir, 'test_gaic_43k.json')) as f:
    test_data = json.load(f)

data_all = train_data + test_data

# 构建 image -> item 列表映射（item包含box和mos）
image_to_items = defaultdict(list)
for item in data_all:
    image_to_items[item['image']].append(item)

# 参数设置
num_images_to_sample = 50      # 从所有图中随机挑选多少张
max_boxes_per_image = 20       # 每张图最多画几个框
color_palette = [
    'red', 'green', 'blue', 'orange', 'purple',
    'cyan', 'magenta', 'yellow', 'lime', 'pink',
    'brown', 'gray', 'navy', 'gold', 'teal',
    'maroon', 'olive', 'coral', 'indigo', 'salmon'
]

# 随机选择若干图像路径
all_image_paths = list(image_to_items.keys())
sampled_image_paths = random.sample(all_image_paths, min(num_images_to_sample, len(all_image_paths)))

# 尝试加载字体
try:
    font = ImageFont.truetype("arial.ttf", 20)
except:
    font = ImageFont.load_default()

# 遍历这些图像并绘制
for image_path in tqdm(sampled_image_paths):
    img_full_path = os.path.join(root_dir, image_path)
    img = Image.open(img_full_path).convert('RGB')
    draw = ImageDraw.Draw(img)

    items = image_to_items[image_path]
    random.shuffle(items)
    sampled_items = random.sample(items, min(len(items), max_boxes_per_image))

    for i, item in enumerate(sampled_items):
        box = item['box']
        score = item['mos_norm_global']
        color = color_palette[i % len(color_palette)]
        x1, y1, x2, y2 = box

        draw.rectangle([x1, y1, x2, y2], outline=color, width=4)
        draw.text((x1 + 2, y1 + 2), f"{score:.2f}", fill=color, font=font)

    base_name = os.path.basename(image_path)
    save_path = os.path.join(save_dir, base_name)
    img.save(save_path)
