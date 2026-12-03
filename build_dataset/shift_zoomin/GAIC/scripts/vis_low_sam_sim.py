import cv2
import os
import json
import re
from PIL import Image
import torch
import clip
from sklearn.metrics.pairwise import cosine_similarity
from torchvision import transforms
from segment_anything import sam_model_registry
from torchvision.transforms.functional import normalize
import random

# ==== 配置 ====
json_path = "your_absolute_dataset_path/GAIC/metas/pairs_mos.json"
root_dir = "your_absolute_dataset_path/GAIC/crops_x4"
similarity_threshold = 0.6
save_dir = f"./pairs_sam_sim_less_{similarity_threshold}"
max_samples = 100

os.makedirs(save_dir, exist_ok=True)

# 加载 SAM 模型
def load_sam_model(model_type="vit_b"):
    checkpoint_path = "your_absolute_dataset_path/GAIC/weights/sam_vit_b_01ec64.pth"
    model = sam_model_registry[model_type](checkpoint=checkpoint_path)
    model.eval().cuda()
    return model

# 替换为你的 checkpoint 路径
sam = load_sam_model(model_type="vit_b")

@torch.no_grad()
def get_sam_patch_feature(path):
    image = cv2.imread(path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    image = cv2.resize(image, (1024, 1024), interpolation=cv2.INTER_LINEAR)

    image = torch.from_numpy(image).permute(2, 0, 1).float() / 255.0
    image = normalize(image, mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    image = image.unsqueeze(0).cuda()

    patch_feat = sam.image_encoder(image)  # [1, 256, 64, 64]
    patch_feat = patch_feat.squeeze(0).permute(1, 2, 0).reshape(-1, 256)  # [4096, 256]
    patch_feat = patch_feat / patch_feat.norm(dim=-1, keepdim=True)
    return patch_feat  # [4096, 256]

@torch.no_grad()
def sam_max_min_cosine_distance(path_a, path_b):
    feat_a = get_sam_patch_feature(path_a)  # [4096, 256]
    feat_b = get_sam_patch_feature(path_b)  # [4096, 256]

    # [4096, 4096] = a [4096, 256] × b.T [256, 4096]
    cosine_sim = feat_a @ feat_b.T  # cosine similarity
    # 对A中每个patch，取在B中最小距离
    max_sims, _ = cosine_sim.max(dim=1)  # shape: [4096]
    sim = max_sims.min().item()
    return sim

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
        sim = sam_max_min_cosine_distance(path1, path2)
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
