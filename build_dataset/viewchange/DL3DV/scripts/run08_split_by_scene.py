#!/usr/bin/env python3
import argparse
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


def _dedup_pairs_by_source(pairs_list, rng: random.Random):
    source_to_targets = {}
    for item in pairs_list:
        source, target = item
        source_to_targets.setdefault(source, []).append(target)

    deduped = []
    for source, targets in source_to_targets.items():
        deduped.append([source, rng.choice(targets)])

    return deduped


def dedup_test_split_by_source(test_data: Dict, seed: int) -> Dict:
    rng = random.Random(seed)

    new_test_data = {}
    for scene_id, scene_val in test_data.items():
        new_scene_val = {}
        for ratio_key, pairs_list in scene_val.items():
            new_scene_val[ratio_key] = _dedup_pairs_by_source(pairs_list, rng)
        new_test_data[scene_id] = new_scene_val
    return new_test_data


def main():
    parser = argparse.ArgumentParser(description="Split pair metadata by scene and deduplicate test pairs by source.")
    parser.add_argument("--input", default="your_absolute_dataset_path/DL3DV/metas/pairs_vggt_15k_reverse.json")
    parser.add_argument("--train-output", default="your_absolute_dataset_path/DL3DV/metas/train_viewchange_reverse_14k.json")
    parser.add_argument("--test-output", default="your_absolute_dataset_path/DL3DV/metas/test_viewchange_reverse_348.json")
    args = parser.parse_args()
    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    ratio = 0.9
    seed = 42
    train_out = args.train_output
    test_out = args.test_output

    train_ids, test_ids = split_keys(data.keys(), ratio, seed)

    train_data = {k: data[k] for k in train_ids}
    test_data = {k: data[k] for k in test_ids}

    num_test_orig = 0
    for scene_id in test_data:
        for ratio_key in test_data[scene_id]:
            num_test_orig += len(test_data[scene_id][ratio_key])

    # Post-process test split
    test_data = dedup_test_split_by_source(test_data, seed)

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
        f"Pairs total: {num_train + num_test_orig}\n"
        f"Train pairs: {num_train} -> {train_out}\n"
        f"Test pairs:  {num_test_orig} -> {num_test} -> {test_out}"
    )


if __name__ == "__main__":
    main()
