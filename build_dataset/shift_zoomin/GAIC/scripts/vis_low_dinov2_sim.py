import os
import json
import re
from PIL import Image
import torch
import clip
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms
import random

# ==== 配置 ====
json_path = "your_absolute_dataset_path/GAIC/metas/pairs_mos.json"
root_dir = "your_absolute_dataset_path/GAIC/crops_x4"
similarity_threshold = 0.6
save_dir = f"./pairs_dinov2_sim_less_{similarity_threshold}"
max_samples = 100

os.makedirs(save_dir, exist_ok=True)

# 加载 DINOv2 模型
model = torch.hub.load('facebookresearch/dinov2', 'dinov2_vitl14').eval().cuda()

# 预处理方式（ImageNet-style）
transform = transforms.Compose([
    transforms.Resize(518),
    transforms.CenterCrop(518),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

@torch.no_grad()
def get_dino_feature(img_path):
    image = Image.open(img_path).convert("RGB")
    img_tensor = transform(image).unsqueeze(0).cuda()
    feat = model(img_tensor)  # shape: [1, 1024]
    return feat / feat.norm(dim=-1, keepdim=True)

# ==== 加载 pairs 并打乱顺序 ====
with open(json_path) as fr:
    pair_dict = json.load(fr)

all_pairs = []
for img_name in pair_dict:
    for ratio in pair_dict[img_name]:
        all_pairs.extend(pair_dict[img_name][ratio])

random.seed(131)
random.shuffle(all_pairs)
total_pairs = len(all_pairs)

# ==== 处理与保存 ====
min_sim = 1.0
saved_count = 0
processed_count = 0

for crop1, crop2 in all_pairs:
    processed_count += 1
    path1 = os.path.join(root_dir, crop1)
    path2 = os.path.join(root_dir, crop2)
    if not os.path.exists(path1) or not os.path.exists(path2):
        continue
    try:
        feat1 = get_dino_feature(path1).cpu().numpy()
        feat2 = get_dino_feature(path2).cpu().numpy()
        sim = cosine_similarity(feat1, feat2)[0][0]
        min_sim = min(min_sim, sim)

        if sim < similarity_threshold:
            # 拼接图片
            img1 = Image.open(path1).convert("RGB")
            img2 = Image.open(path2).convert("RGB")
            target_w = min(img1.width, img2.width)
            target_h = min(img1.height, img2.height)
            img1 = img1.resize((target_w, target_h), Image.LANCZOS)
            img2 = img2.resize((target_w, target_h), Image.LANCZOS)
            concat_img = Image.new("RGB", (target_w * 2, target_h))
            concat_img.paste(img1, (0, 0))
            concat_img.paste(img2, (target_w, 0))

            out_path = os.path.join(save_dir, f"pair_{saved_count:03d}_{round(sim, 2)}.jpg")
            concat_img.save(out_path)
            saved_count += 1

            print(f"[{saved_count}/{processed_count}/{total_pairs}] Saved: {os.path.basename(out_path)} (sim={sim:.4f})")

            if saved_count >= max_samples:
                break
        else:
            print(f"[{saved_count}/{processed_count}/{total_pairs}] Skipped (sim={sim:.4f})")
    except Exception as e:
        print(f"[{saved_count}/{processed_count}/{total_pairs}] Error {crop1}, {crop2}: {e}")

print(f"\nDone. Total saved: {saved_count}, Min similarity: {min_sim:.4f}")
