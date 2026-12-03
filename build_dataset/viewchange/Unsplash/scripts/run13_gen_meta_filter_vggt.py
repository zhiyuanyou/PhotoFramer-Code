import json
import os


ORIG_JSON = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/metas/train_viewchange_instruct_filter_ir_10k.json"
FILTER_JSON = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/metas/pairs_filter_vggt_3k.json"
OUTPUT_JSON = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/metas/train_viewchange_instruct_filter_vggt_ir_{num}.json"


def build_filter_set(filter_json_path: str) -> set:
    with open(filter_json_path, "r") as f:
        pairs = json.load(f)
    rel_set = set()
    for pair in pairs:
        edit_name = os.path.basename(pair[0])
        rel_set.add(edit_name)
    return rel_set


def filter_orig_json(orig_json_path: str, rel_to_remove: set) -> dict:
    with open(orig_json_path, "r") as f:
        data = json.load(f)

    total_before = 0
    total_after = 0
    removed = 0

    filtered = {}
    for img_name, ratio_dict in data.items():
        new_ratio_dict = {}
        for ratio, pair_list in ratio_dict.items():
            new_list = []
            for item in pair_list:
                rel_edit = os.path.basename(item["pair"][0])
                total_before += 1
                if rel_edit in rel_to_remove:
                    removed += 1
                    continue
                new_list.append(item)
                total_after += 1
            if new_list:
                new_ratio_dict[ratio] = new_list
        if new_ratio_dict:
            filtered[img_name] = new_ratio_dict

    print(f"Pairs before: {total_before}, after: {total_after}, removed: {removed}")
    return filtered, total_after


if __name__ == "__main__":
    rel_to_remove = build_filter_set(FILTER_JSON)
    filtered, num_pairs = filter_orig_json(ORIG_JSON, rel_to_remove)
    num_pairs = str(round(num_pairs / 1000)) + "k" if num_pairs > 1000 else str(num_pairs)
    OUTPUT_JSON = OUTPUT_JSON.format(num=num_pairs)
    os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
    with open(OUTPUT_JSON, "w") as fw:
        json.dump(filtered, fw, indent=2, ensure_ascii=False)
    print(f"Wrote filtered JSON to: {OUTPUT_JSON}")
