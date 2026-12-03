import json
import os


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_scores_mapping(path):
    data = load_json(path)
    if isinstance(data, dict):
        return {str(k): float(v) for k, v in data.items() if v is not None}
    if isinstance(data, list):
        mapping = {}
        for item in data:
            if not isinstance(item, dict):
                continue
            fname = item.get("image")
            val = item.get("extracted_answer")
            if fname is None or val is None:
                continue
            try:
                mapping[str(fname)] = float(val)
            except Exception:
                continue
        return mapping
    return {}


def main():
    pairs_path = "your_absolute_dataset_path/Unsplash/metas/pairs_25k.json"
    deqa_path = "your_absolute_dataset_path/Unsplash/metas/deqa_score.json"
    size_path = "your_absolute_dataset_path/Unsplash/metas/size_score.json"
    comp_path = "your_absolute_dataset_path/Unsplash/metas/composition_score.json"
    art_path = "your_absolute_dataset_path/Unsplash/metas/filter_art.json"

    deqa_threshold = 3.5
    size_threshold = 200.0
    comp_threshold = 3.0

    pairs = load_json(pairs_path)
    deqa = load_scores_mapping(deqa_path)
    size = load_scores_mapping(size_path)
    comp = load_scores_mapping(comp_path)
    art_list = load_json(art_path)
    art_set = set(art_list) if isinstance(art_list, list) else set()

    # pairs structure: { key: { aspect: [ [pair0, pair1], ... ] } }
    kept = {}
    removed_counts = {"art": 0, "deqa": 0, "size": 0, "composition": 0}

    num_pairs = 0
    for key, aspect_to_pairs in pairs.items():
        new_aspect_map = {}
        for aspect, pair_list in aspect_to_pairs.items():
            new_pairs = []
            for pair in pair_list:
                if not isinstance(pair, list) or len(pair) < 2:
                    continue
                img0, img1 = pair[0], pair[1]

                d = deqa.get(img1)
                s = size.get(img1)
                c = comp.get(img1)

                reason = None
                if img1 in art_set:
                    reason = "art"
                elif d < deqa_threshold:
                    reason = "deqa"
                elif s < size_threshold:
                    reason = "size"
                elif c < comp_threshold:
                    reason = "composition"

                if reason is None:
                    new_pairs.append([img0, img1])
                    num_pairs += 1
                else:
                    removed_counts[reason] += 1

            if new_pairs:
                new_aspect_map[aspect] = new_pairs
        if new_aspect_map:
            kept[key] = new_aspect_map

    num_pairs = round(num_pairs / 1000)
    out_path = f"your_absolute_dataset_path/Unsplash/metas/pairs_filter_{num_pairs}k.json"
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=2)

    print(f"Saved filtered pairs to: {out_path}")
    total_kept = sum(len(p) for m in kept.values() for p in m.values())
    total_in = sum(len(p) for m in pairs.values() for p in m.values())
    print(f"Kept {total_kept} / {total_in}")
    print("Removed counts:", removed_counts)


if __name__ == "__main__":
    main()
