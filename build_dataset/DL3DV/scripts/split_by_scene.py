#!/usr/bin/env python3
import json
import random
from typing import Dict, Tuple


def split_keys(keys, ratio: float, seed: int) -> Tuple[list, list]:
    scene_ids = list(keys)
    random.Random(seed).shuffle(scene_ids)
    num_scenes = len(scene_ids)

    if num_scenes == 0:
        return [], []

    # Compute counts based on ratio
    num_train = int(round(ratio * num_scenes))

    # Ensure both splits are non-empty when possible
    if num_scenes >= 2:
        if num_train == 0:
            num_train = 1
        if num_train == num_scenes:
            num_train = num_scenes - 1

    train_ids = scene_ids[:num_train]
    test_ids = scene_ids[num_train:]
    return train_ids, test_ids


def _dedup_pairs_by_poor(pairs_list, rng: random.Random):
    poor_to_goods = {}
    for item in pairs_list:
        poor, good = item[0], item[1]
        poor_to_goods.setdefault(poor, []).append(good)

    deduped = []
    for poor, goods in poor_to_goods.items():
        chosen_good = rng.choice(goods)
        deduped.append([poor, chosen_good])

    return deduped


def dedup_test_split_by_poor(test_data: Dict, seed: int) -> Dict:
    rng = random.Random(seed)

    new_test_data = {}
    for scene_id, scene_val in test_data.items():
        new_scene_val = {}
        for ratio_key, pairs_list in scene_val.items():
            new_scene_val[ratio_key] = _dedup_pairs_by_poor(pairs_list, rng)
        new_test_data[scene_id] = new_scene_val
    return new_test_data


def main():
    input_json = "/mnt/localssd/Data-IAA/DL3DV/metas/pairs_vggt_15k_reverse.json"
    with open(input_json, "r", encoding="utf-8") as f:
        data = json.load(f)

    ratio = 0.9
    seed = 42
    train_out = "/mnt/localssd/Data-IAA/DL3DV/metas/train_viewchange_reverse_14k.json"
    test_out = "/mnt/localssd/Data-IAA/DL3DV/metas/test_viewchange_reverse_348.json"

    train_ids, test_ids = split_keys(data.keys(), ratio, seed)

    train_data = {k: data[k] for k in train_ids}
    test_data = {k: data[k] for k in test_ids}

    num_test_orig = 0
    for scene_id in test_data:
        for ratio_key in test_data[scene_id]:
            num_test_orig += len(test_data[scene_id][ratio_key])

    # Post-process test split
    test_data = dedup_test_split_by_poor(test_data, seed)

    with open(train_out, "w") as fw:
        fw.write(json.dumps(train_data, indent=2))

    with open(test_out, "w") as fw:
        fw.write(json.dumps(test_data, indent=2))

    num_train = 0
    for scene_id in train_data:
        for ratio_key in train_data[scene_id]:
            num_train += len(train_data[scene_id][ratio_key])
    num_test = 0
    for scene_id in test_data:
        for ratio_key in test_data[scene_id]:
            num_test += len(test_data[scene_id][ratio_key])

    print(
        "Done.\n"
        f"Scenes total: {num_train + num_test_orig}\n"
        f"Train scenes: {num_train} -> {train_out}\n"
        f"Test scenes:  {num_test_orig} -> {num_test} -> {test_out}"
    )


if __name__ == "__main__":
    main()
