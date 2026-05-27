#!/usr/bin/env python3
import json
import os
import random


def read_json_object(file_path):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert isinstance(data, dict)
    return data


def write_json(file_path, obj):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def main():
    input_path = "/mnt/localssd/Data-IAA/NextCam/metas/pairs_filter_7k.json"
    output_dir = "/mnt/localssd/Data-IAA/NextCam/metas"
    train_out_path = os.path.join(output_dir, "train_pairs_filter_{num}.json")
    test_out_path = os.path.join(output_dir, "test_pairs_filter_{num}.json")
    seed = 42

    data = read_json_object(input_path)

    image_ids = list(data.keys())
    total_images = len(image_ids)
    assert total_images > 0

    test_count = total_images // 10
    rng = random.Random(seed)
    rng.shuffle(image_ids)

    test_ids = set(image_ids[:test_count])
    train_ids = set(image_ids[test_count:])

    test_obj = {k: data[k] for k in test_ids}
    train_obj = {k: data[k] for k in train_ids}

    assert len(test_obj) + len(train_obj) == total_images
    assert test_ids.isdisjoint(train_ids)

    print(f"Done. total={total_images}, train={len(train_obj)}, test={len(test_obj)}")

    num_train = str(round(len(train_obj) / 1000)) + "k" if len(train_obj) > 1000 else str(len(train_obj))
    num_test = str(round(len(test_obj) / 1000)) + "k" if len(test_obj) > 1000 else str(len(test_obj))
    train_out_path = train_out_path.format(num=num_train)
    test_out_path = test_out_path.format(num=num_test)

    write_json(test_out_path, test_obj)
    write_json(train_out_path, train_obj)

    print(f"Train written to: {train_out_path}")
    print(f"Test written to:  {test_out_path}")


if __name__ == "__main__":
    main()
