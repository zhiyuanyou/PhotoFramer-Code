import json
import os


if __name__ == "__main__":
    json_path = "/mnt/localssd/Data-IAA/Unsplash/metas/test_dist_25k.json"
    edit_dir = "/mnt/localssd/Data-IAA/Unsplash/results_reverse/checkpoint-0020000-ema/Unsplash_viewchange_reverse"
    with open(json_path, "r") as f:
        data = json.load(f)
    for img_name in data:
        for ratio in data[img_name]:
            pair_list = data[img_name][ratio]
            for idx, pair_dict in enumerate(pair_list):
                pair = pair_dict["pair"]
                edit_img = f"{img_name}_{ratio}_{img_name}_edit.jpg"
                edit_path = os.path.join(edit_dir, edit_img)
                assert os.path.exists(edit_path)
                pair_list[idx] = [edit_img, pair[0]]

    save_json = "/mnt/localssd/Data-IAA/Unsplash/metas/pairs_25k.json"
    with open(save_json, "w") as f:
        json.dump(data, f, indent=2)
