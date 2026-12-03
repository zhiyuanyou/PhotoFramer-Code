import os
import json
from collections import defaultdict

input_dir = "../CollectedAnnotationsRaw"
output_path = "../metas/mos_mean.json"

meta = []
image_to_mos = defaultdict(list)  # 用于后续 single 归一化

# 第一步：构建 meta
for fname in sorted(os.listdir(input_dir)):
    if not fname.endswith('.txt') or fname.startswith('._'):
        continue

    fpath = os.path.join(input_dir, fname)

    try:
        with open(fpath, 'r', encoding='utf-8') as f:
            raw = f.read()
        data = json.loads(json.loads(raw))
        scores = data['scores']  # 6 x 24
        bboxes = data['bboxes']  # 24 boxes

        for i, box in enumerate(bboxes):
            box_scores = [person[i] for person in scores]
            mos = round(sum(box_scores) / len(box_scores), 3)

            entry = {
                "image": fname.replace(".txt", ""),
                "box": box,
                "mos": mos
            }
            meta.append(entry)
            image_to_mos[entry["image"]].append(mos)

    except Exception as e:
        print(f"[Error] {fname}: {e}")

# 第二步：全局归一化到 [1, 5]
all_mos = [m["mos"] for m in meta]
global_min, global_max = min(all_mos), max(all_mos)
print("max global: ", global_max, "min global: ", global_min)

def normalize(value, min_val, max_val):
    return round(1 + 4 * (value - min_val) / (max_val - min_val), 4)

for m in meta:
    m["mos_norm_global"] = normalize(m["mos"], global_min, global_max)

# 第三步：图像内归一化到 [1, 5]
for m in meta:
    image = m["image"]
    per_image_mos = image_to_mos[image]
    local_min = min(per_image_mos)
    local_max = max(per_image_mos)
    m["mos_norm_single"] = normalize(m["mos"], local_min, local_max)

# 保存为 JSON 文件
with open(output_path, 'w') as f:
    json.dump(meta, f, indent=2)

print(f"✅ Saved {len(meta)} entries to {output_path}")
