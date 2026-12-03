import os
import json
import numpy as np
import argparse
from collections import defaultdict


def load_original_data(input_dir):
    """Load original annotation data to get bboxes"""
    original_data = {}
    
    for fname in os.listdir(input_dir):
        if not fname.endswith('.txt') or fname.startswith('._'):
            continue
            
        fpath = os.path.join(input_dir, fname)
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                raw = f.read()
            data = json.loads(json.loads(raw))
            
            # Store bboxes for this file
            image_name = fname.replace('.txt', '')
            original_data[image_name] = data['bboxes']
            
        except Exception as e:
            print(f"[Error loading original data] {fname}: {e}")
    
    return original_data

def main():
    parser = argparse.ArgumentParser(description='Generate MOS from optimized predictions')
    parser.add_argument('--mos_dir', default='your_absolute_dataset_path/CPCDataset/mos_pred_polynomial',
                       help='MOS prediction directory')
    parser.add_argument('--input_dir', default='your_absolute_dataset_path/CPCDataset/CollectedAnnotationsRaw',
                       help='Original annotation directory')

    args = parser.parse_args()

    # Auto-generate output path
    if 'linear' in args.mos_dir:
        args.output_path = 'your_absolute_dataset_path/CPCDataset/metas/mos_optim_linear.json'
    else:
        args.output_path = 'your_absolute_dataset_path/CPCDataset/metas/mos_optim_polynomial.json'

    print(f"Reading optimized MOS from: {args.mos_dir}")
    print(f"Reading original data from: {args.input_dir}")
    print(f"Output will be saved to: {args.output_path}")

    # Load original data to get bboxes
    print("Loading original annotation data...")
    original_data = load_original_data(args.input_dir)
    print(f"Loaded bboxes for {len(original_data)} images")

    meta = []
    image_to_mos = defaultdict(list)  # 用于后续 single 归一化

    # 第一步：构建 meta from optimized predictions
    print("Processing optimized MOS predictions...")

    for fname in sorted(os.listdir(args.mos_dir)):
        if not fname.endswith('.json'):
            continue

        # Extract original image name
        original_fname = fname.replace('.txt.json', '')

        if original_fname not in original_data:
            print(f"[Warning] No original data found for {original_fname}")
            continue

        fpath = os.path.join(args.mos_dir, fname)

        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                data = json.load(f)

            # Choose the better optimization result (same logic as compare_mos.py)
            if data["loss_adam"] is None:
                loss = data['loss_lbfgs']
                mos_scores = data['score_lbfgs']
            else:
                if data["loss_adam"] < data["loss_lbfgs"]:
                    loss = data['loss_adam']
                    mos_scores = data['score_adam']
                else:
                    loss = data['loss_lbfgs']
                    mos_scores = data['score_lbfgs']

            if loss > 1.0:
                print(f"[Warning] Loss is too high: {loss} for {original_fname}")
                continue

            # Get corresponding bboxes
            bboxes = original_data[original_fname]

            if len(mos_scores) != len(bboxes):
                print(f"[Warning] MOS scores ({len(mos_scores)}) and bboxes ({len(bboxes)}) count mismatch for {original_fname}")
                continue
            
            # Create entries for each box
            for i, (box, mos_raw) in enumerate(zip(bboxes, mos_scores)):
                # Clip MOS to [-3, 3] range
                mos = np.clip(mos_raw, -3.0, 3.0)
                # norm to [1, 5]
                mos = 1 + 4 * (mos - -3.0) / (3.0 - -3.0)
                mos = round(float(mos), 2)

                entry = {
                    "image": original_fname,
                    "box": box,
                    "mos": mos
                }
                meta.append(entry)
                image_to_mos[entry["image"]].append(mos)
                
        except Exception as e:
            print(f"[Error] {fname}: {e}")
    
    if not meta:
        print("No valid entries found!")
        return

    print(f"Created {len(meta)} entries from {len(image_to_mos)} images")

    # 第三步：图像内归一化到 [1, 5]
    def normalize(value, min_val, max_val):
        if max_val == min_val:
            return 3.0  # 中位数，避免除零
        return round(1 + 4 * (value - min_val) / (max_val - min_val), 2)

    print("Performing per-image normalization...")
    for m in meta:
        image = m["image"]
        per_image_mos = image_to_mos[image]
        local_min = min(per_image_mos)
        local_max = max(per_image_mos)
        m["mos_norm_single"] = normalize(m["mos"], local_min, local_max)

    # 确保输出目录存在
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)

    # 保存为 JSON 文件
    with open(args.output_path, 'w') as f:
        json.dump(meta, f, indent=2)
    
    print(f"✅ Saved {len(meta)} entries to {args.output_path}")
    
    # 统计信息
    print(f"\nStatistics:")
    print(f"  Images processed: {len(image_to_mos)}")
    print(f"  Total entries: {len(meta)}")
    print(f"  Average boxes per image: {len(meta)/len(image_to_mos):.1f}")
    
    # 显示归一化后的统计
    single_norm_vals = [m["mos_norm_single"] for m in meta]
    print(f"  Single normalized range: [{min(single_norm_vals):.3f}, {max(single_norm_vals):.3f}]")


if __name__ == "__main__":
    main()
