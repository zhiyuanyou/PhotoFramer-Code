import argparse
import json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Reverse DL3DV pairs from poor-to-good to good-to-poor.")
    parser.add_argument("--input", default="your_absolute_dataset_path/DL3DV/metas/pairs_vggt_best3_poor10_40k.json")
    parser.add_argument("--output", default="your_absolute_dataset_path/DL3DV/metas/pairs_vggt_best3_poor10_40k_reverse.json")
    args = parser.parse_args()
    with open(args.input, "r") as f:
        data = json.load(f)
    for img_name in data:
        for ratio in data[img_name]:
            pair_list = data[img_name][ratio]
            pair_list_new = [[pair[1], pair[0]] for pair in pair_list]
            data[img_name][ratio] = pair_list_new

    with open(args.output, "w") as f:
        json.dump(data, f, indent=2)
