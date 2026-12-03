import json
import os
import re


def parse_mos(filename):
    # {image_name}_x4_{ratio}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}.jpg
    pattern = r'(.+)_x4_(.+)_box-(\d+)-(\d+)-(\d+)-(\d+)_mos([0-9.]+)\.jpg'
    match = re.match(pattern, filename)
    if match is None:
        pattern = r'(.+)_x4_(.+)_box-(\d+)-(\d+)-(\d+)-(\d+)_mos([0-9.]+)_rot([\-0-9.]+)\.jpg'
        match = re.match(pattern, filename)
        assert match, f"Invalid filename: {filename}"
        _, _, _, _, _, _, mos, _ = match.groups()
    else:
        _, _, _, _, _, _, mos = match.groups()
    return float(mos)


if __name__ == "__main__":
    json_path = "your_absolute_dataset_path/CPCDataset/metas/test_shift_rotate_clip0.8_dino0.6_mergelq_6k.json"
    with open(json_path) as fr:
        data = json.load(fr)
    for img_name in data:
        # Collect all pairs across ratios for this image name
        all_pairs = []  # list of tuples: (mos, ratio, pair)
        for ratio, pair_list in data[img_name].items():
            for pair in pair_list:
                lq = pair[0]
                mos = parse_mos(os.path.basename(lq))
                all_pairs.append((mos, ratio, pair))

        # Filter to MOS < 2.0, then select the single pair with the lowest MOS
        filtered_pairs = [item for item in all_pairs if item[0] < 2.0]
        filtered_pairs.sort(key=lambda x: x[0])
        selected_pairs = filtered_pairs[:1]

        # Rebuild ratio dict keeping only selected pairs in their original ratio buckets
        new_ratio_dict = {ratio: [] for ratio in data[img_name]}
        for _, ratio, pair in selected_pairs:
            new_ratio_dict[ratio].append(pair)

        data[img_name] = new_ratio_dict

    num = 0
    for img_name in data:
        for ratio in data[img_name]:
            num += len(data[img_name][ratio])
    num_str = str(round(num / 1000)) + "k" if num > 1000 else str(num)
    save_json = f"your_absolute_dataset_path/CPCDataset/metas/test_shift_rotate_mergelqworst1_{num_str}.json"
    print(f"Saving {num} into {save_json}")
    with open(save_json, "w") as fw:
        fw.write(json.dumps(data, indent=2))
