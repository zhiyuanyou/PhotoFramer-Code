import os
import json
import random
import re
from PIL import Image

random.seed(131)

def cal_iou(boxA, boxB):
    xa1, ya1, xa2, ya2 = boxA
    xb1, yb1, xb2, yb2 = boxB

    # 交集面积
    inter_x1 = max(xa1, xb1)
    inter_y1 = max(ya1, yb1)
    inter_x2 = min(xa2, xb2)
    inter_y2 = min(ya2, yb2)

    inter_w = max(0, inter_x2 - inter_x1)
    inter_h = max(0, inter_y2 - inter_y1)
    inter_area = inter_w * inter_h

    # 并集面积
    area_a = (xa2 - xa1) * (ya2 - ya1)
    area_b = (xb2 - xb1) * (yb2 - yb1)
    union_area = area_a + area_b - inter_area

    return inter_area / union_area if union_area > 0 else 0

# ==== 配置 ====
json_path = "your_absolute_dataset_path/GAIC/metas/pairs_mos.json"
root_dir = "your_absolute_dataset_path/GAIC/crops_x4"
thre_iou = 0.321
save_dir = f"./pairs_iou_less_{thre_iou}"  # 保存拼接图像的文件夹
max_samples = 100

os.makedirs(save_dir, exist_ok=True)

# ==== 工具函数 ====
def extract_box(crop_name):
    match = re.search(r'box-(\d+)-(\d+)-(\d+)-(\d+)', crop_name)
    if match:
        return tuple(map(int, match.groups()))
    else:
        raise ValueError(f"Invalid box format in: {crop_name}")

# ==== 加载并筛选 ====
with open(json_path) as fr:
    pair_dict = json.load(fr)

min_iou = 1.
non_overlap_pairs = []
for img_name in pair_dict:
    for ratio in pair_dict[img_name]:
        for crop1, crop2 in pair_dict[img_name][ratio]:
            box1 = extract_box(crop1)
            box2 = extract_box(crop2)
            iou = cal_iou(box1, box2)
            if iou < thre_iou:
                non_overlap_pairs.append([crop1, crop2])
            if iou < min_iou:
                min_iou = iou

random.shuffle(non_overlap_pairs)
sampled_pairs = non_overlap_pairs[:max_samples]

# ==== 拼接并保存 ====
for idx, (crop1, crop2) in enumerate(sampled_pairs):
    path1 = os.path.join(root_dir, crop1)
    path2 = os.path.join(root_dir, crop2)
    if not os.path.exists(path1) or not os.path.exists(path2):
        continue
    try:
        img1 = Image.open(path1).convert("RGB")
        img2 = Image.open(path2).convert("RGB")
        target_w = min(img1.width, img2.width)
        target_h = min(img1.height, img2.height)
        img1 = img1.resize((target_w, target_h), Image.LANCZOS)
        img2 = img2.resize((target_w, target_h), Image.LANCZOS)
        concat_img = Image.new("RGB", (target_w * 2, target_h))
        concat_img.paste(img1, (0, 0))
        concat_img.paste(img2, (target_w, 0))

        # 保存图像
        base_name1 = os.path.basename(crop1).replace(".jpg", "")
        base_name2 = os.path.basename(crop2).replace(".jpg", "")
        out_path = os.path.join(save_dir, f"pair_{idx:03d}_{base_name1}_VS_{base_name2}.jpg")
        concat_img.save(out_path)
    except Exception as e:
        print(f"Failed to process pair {crop1}, {crop2}: {e}")
        continue

print(f"Saved {len(sampled_pairs)} pair images to: {save_dir}")
print(f"Min IOU: {min_iou}")
