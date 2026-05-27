import argparse
import json 
import os
import yaml
from easydict import EasyDict


def main(config, dataset, split):
    inst_dir = config[dataset][split]["inst_dir"]
    meta_path = config[dataset][split]["meta_path"]
    save_path = config[dataset][split]["save_path"]
    with open(meta_path, "r") as f:
            data_orig = json.load(f)

    num = 0
    data_save = {}
    for img_name in data_orig:
        for ratio in data_orig[img_name]:
            if img_name not in data_save:
                data_save[img_name] = {}
            if ratio not in data_save[img_name]:
                data_save[img_name][ratio] = []
            pair_list = data_orig[img_name][ratio]
            for pair_orig in pair_list:
                img_name_1 = os.path.splitext(os.path.basename(pair_orig[0]))[0]
                img_name_2 = os.path.splitext(os.path.basename(pair_orig[1]))[0]
                inst_file = os.path.join(inst_dir, img_name, ratio, f"{img_name_1}-{img_name_2}.json")
                if not os.path.exists(inst_file):
                    raise ValueError(f"Instruct file not found: {inst_file}")
                with open(inst_file, "r") as f:
                    data_inst = json.load(f)
                data_save[img_name][ratio].append(
                    {
                        "pair": pair_orig,
                        "text": data_inst["text"]
                    }
                )
                num += 1

    print(f"Save {num} pairs to {save_path}")
    with open(save_path, "w") as f:
        json.dump(data_save, f, indent=4)


parser = argparse.ArgumentParser()
parser.add_argument("--config", type=str, default="cfg_add_instruct.yaml")
parser.add_argument("--mode", type=str, default=None)
parser.add_argument("--dataset", type=str, default=None)
parser.add_argument("--split", type=str, default=None)


if __name__ == "__main__":
    args = parser.parse_args()
    with open(args.config, "r") as f:
        config = EasyDict(yaml.load(f, Loader=yaml.SafeLoader))
    if args.mode == "zoomin":
        config = config.zoomin
    elif args.mode == "shift":
        config = config.shift
    elif args.mode == "viewchange":
        config = config.viewchange
    elif args.mode == "viewchange_reverse":
        config = config.viewchange_reverse
    elif args.mode == "good":   
        config = config.good
    main(config, args.dataset, args.split)
