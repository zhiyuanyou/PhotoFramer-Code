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
    json_path = "your_absolute_dataset_path/GAIC/metas/test_shift_rotate_mergelq_5k.json"
    with open(json_path) as fr:
        data = json.load(fr)
    for img_name in data:
        # Build per-ratio lists of pairs with MOS < 2.0
        per_ratio_pairs = {ratio: [] for ratio in data[img_name]}
        all_items = []  # list of tuples: (mos, ratio, pair)
        for ratio, pair_list in data[img_name].items():
            for pair in pair_list:
                lq = pair[0]
                mos = parse_mos(os.path.basename(lq))
                if mos < 2.0:
                    per_ratio_pairs[ratio].append((mos, pair))
                    all_items.append((mos, ratio, pair))

        # Sort each ratio bucket by MOS ascending
        for ratio in per_ratio_pairs:
            per_ratio_pairs[ratio].sort(key=lambda x: x[0])

        # Determine which ratios have at least one valid pair
        ratios_with_items = [r for r, items in per_ratio_pairs.items() if len(items) > 0]

        selected_pairs = []  # list of tuples: (mos, ratio, pair)
        if len(ratios_with_items) == 0:
            # No pairs with MOS < 2.0 for this image
            new_ratio_dict = {}
        elif len(ratios_with_items) == 1:
            # Only one ratio has valid pairs: take the lowest two from that ratio
            r = ratios_with_items[0]
            lowest_two = per_ratio_pairs[r][:2]
            selected_pairs = [(mos, r, pair) for (mos, pair) in lowest_two]
            new_ratio_dict = {}
            for _, ratio, pair in selected_pairs:
                new_ratio_dict.setdefault(ratio, []).append(pair)
        else:
            # Multiple ratios have valid pairs:
            # 1) select the single globally lowest MOS
            all_items.sort(key=lambda x: x[0])
            best_first = all_items[0]
            best_first_ratio = best_first[1]
            selected_pairs.append(best_first)

            # 2) select the lowest MOS from a different ratio (if any)
            second_candidates = [item for item in all_items if item[1] != best_first_ratio]
            if len(second_candidates) > 0:
                selected_pairs.append(second_candidates[0])

            # Rebuild ratio dict keeping only selected pairs in their original ratio buckets
            new_ratio_dict = {}
            for _, ratio, pair in selected_pairs:
                new_ratio_dict.setdefault(ratio, []).append(pair)

        data[img_name] = new_ratio_dict

    num = 0
    for img_name in data:
        for ratio in data[img_name]:
            num += len(data[img_name][ratio])
    num_str = str(round(num / 1000)) + "k" if num > 1000 else str(num)
    save_json = f"your_absolute_dataset_path/GAIC/metas/test_shift_rotate_mergelqworst2_{num_str}.json"
    print(f"Saving {num} into {save_json}")
    with open(save_json, "w") as fw:
        fw.write(json.dumps(data, indent=2))
