import json


if __name__ == "__main__":
    json_path = "/mnt/localssd/Data-IAA/DL3DV/metas/pairs_vggt_best3_poor10_40k.json"
    with open(json_path, "r") as f:
        data = json.load(f)
    for img_name in data:
        for ratio in data[img_name]:
            pair_list = data[img_name][ratio]
            pair_list_new = [[pair[1], pair[0]] for pair in pair_list]
            data[img_name][ratio] = pair_list_new

    save_json = "/mnt/localssd/Data-IAA/DL3DV/metas/pairs_vggt_best3_poor10_40k_reverse.json"
    with open(save_json, "w") as f:
        json.dump(data, f, indent=2)
