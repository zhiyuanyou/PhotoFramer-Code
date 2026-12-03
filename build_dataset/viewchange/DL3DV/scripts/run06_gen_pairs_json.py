import json
import os


if __name__ == "__main__":
    data_dir = "your_absolute_dataset_path/DL3DV/dl3dv_jpg"
    scene_ids = os.listdir(data_dir)

    save_json = "your_absolute_dataset_path/DL3DV/metas/pairs_vggt_best3_poor10_{num}.json"

    num_pairs = 0
    data_dict = {}
    for scene_id in scene_ids:
        raw_pairs_json = os.path.join(data_dir, scene_id, "raw_pairs_com_iaa_best3_poor10.json")
        if not os.path.exists(raw_pairs_json):
            continue

        filter_pairs_json = os.path.join(data_dir, scene_id, "filtered_pairs_com_iaa_best3_poor10.json")
        if not os.path.exists(filter_pairs_json):
            continue
        
        transform_json = os.path.join(data_dir, scene_id, "transforms.json")
        if not os.path.exists(transform_json):
            continue

        with open(transform_json, "r") as f:
            transform_data = json.load(f)
        w = transform_data["w"]
        h = transform_data["h"]
        if (w == 1920 and h == 1080) or (w == 3840 and h == 2160):
            ratio = "16x9_h<w"
        elif (w == 1080 and h == 1920) or (w == 2160 and h == 3840):
            ratio = "16x9_h>w"
        else:
            raise ValueError(f"Unknown ratio: {w}, {h} in {transform_json}")

        with open(raw_pairs_json, "r") as f:
            raw_metas = json.load(f)
        best_metas = raw_metas["best"]
        poor_metas = raw_metas["poor"]

        with open(filter_pairs_json, "r") as f:
            filter_pairs = json.load(f)

        pairs = []
        for best_meta in best_metas:
            for poor_meta in poor_metas:
                pair = [
                    poor_meta["image"],
                    best_meta["image"],
                ]
                if pair in filter_pairs:
                    continue
                pairs.append(pair)
        
        pairs_new = []
        for pair in pairs:
            pair = [
                os.path.join(scene_id, "images_4", pair[0]),
                os.path.join(scene_id, "images_4", pair[1]),
            ]
            pairs_new.append(pair)
        
        if pairs_new:
            data_dict[scene_id] = {ratio: pairs_new}
            num_pairs += len(pairs_new)

    if num_pairs > 1000:
        save_json = save_json.format(num=f"{round(num_pairs/1000)}k")
    else:
        save_json = save_json.format(num=num_pairs)
    with open(save_json, "w") as f:
        json.dump(data_dict, f, indent=2)
    print(f"Saved {num_pairs} pairs to: {save_json}")
