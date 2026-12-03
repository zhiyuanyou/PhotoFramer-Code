import json
import os


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def main():
    base = "your_absolute_dataset_path/DL3DV/metas"
    deqa_path = os.path.join(base, "deqa_score.json")
    size_path = os.path.join(base, "size_score.json")
    train_path = os.path.join(base, "train_viewchange_instruct_14k.json")
    test_path = os.path.join(base, "test_viewchange_instruct_1k.json")

    deqa_thr = 3.5
    size_thr = 100.0  # KB

    deqa = load_json(deqa_path)
    size = load_json(size_path)

    def filter_meta(meta):
        kept = {}
        total = 0
        kept_total = 0
        for key, aspect_map in meta.items():
            new_aspect_map = {}
            for aspect, entries in aspect_map.items():
                new_entries = []
                for entry in entries:
                    pair = entry.get("pair")
                    if not isinstance(pair, list) or len(pair) < 2:
                        continue
                    img1 = pair[1]
                    total += 1
                    d = deqa.get(img1)
                    s = size.get(img1)
                    if d is None or s is None:
                        continue
                    if d >= deqa_thr and s >= size_thr:
                        new_entries.append(entry)
                        kept_total += 1
                if new_entries:
                    new_aspect_map[aspect] = new_entries
            if new_aspect_map:
                kept[key] = new_aspect_map
        return kept, kept_total, total

    train_meta = load_json(train_path)
    test_meta = load_json(test_path)

    train_kept, train_kept_cnt, train_total = filter_meta(train_meta)
    test_kept, test_kept_cnt, test_total = filter_meta(test_meta)

    num_train_kept = str(round(train_kept_cnt / 1000)) + "k" if train_kept_cnt > 1000 else train_kept_cnt
    num_test_kept = str(round(test_kept_cnt / 1000)) + "k" if test_kept_cnt > 1000 else test_kept_cnt
    out_train = os.path.join(base, f"train_viewchange_instruct_filter_{num_train_kept}.json")
    out_test = os.path.join(base, f"test_viewchange_instruct_filter_{num_test_kept}.json")
    with open(out_train, "w", encoding="utf-8") as f:
        json.dump(train_kept, f, ensure_ascii=False, indent=2)
    with open(out_test, "w", encoding="utf-8") as f:
        json.dump(test_kept, f, ensure_ascii=False, indent=2)

    print(f"train: kept {train_kept_cnt}/{train_total}")
    print(f"test: kept {test_kept_cnt}/{test_total}")
    print(f"saved: {out_train}\n       {out_test}")


if __name__ == "__main__":
    main()
