import os
import json
import random
import shutil
import glob


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_comp_scores(path):
    data = load_json(path)
    out = {}
    for item in data:
        name = item.get("image")
        val = item.get("extracted_answer")
        if name is None or val is None:
            continue
        out[str(name)] = float(val)
    return out


def find_reverse_triplet(reverse_dir, stem):
    # Locate files like: {stem}_{aspect}_{stem}_orig.jpg and siblings _edit.jpg, _reason.txt
    pattern = os.path.join(reverse_dir, f"{stem}_*_{stem}_orig.jpg")
    candidates = glob.glob(pattern)
    if not candidates:
        return None
    orig_path = candidates[0]
    base = orig_path[:-9]  # strip 'orig.jpg'
    edit_path = base + "_edit.jpg"
    reason_path = base + "_reason.txt"
    paths = []
    for p in (orig_path, edit_path, reason_path):
        assert os.path.exists(p)
        paths.append(p)
    return tuple(paths)


def copy_triplets(file_list, reverse_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    kept = 0
    for name in file_list:
        if not name.lower().endswith('.jpg'):
            continue
        stem = os.path.splitext(os.path.basename(name))[0]
        triple = find_reverse_triplet(reverse_dir, stem)
        if triple is None:
            continue
        for src in triple:
            dst = os.path.join(out_dir, os.path.basename(src))
            shutil.copy2(src, dst)
        kept += 1
    return kept


def main():
    random.seed(0)

    # Inputs
    metas_dir = "your_absolute_dataset_path/Unsplash/metas"
    deqa_json = os.path.join(metas_dir, "deqa_score.json")
    size_json = os.path.join(metas_dir, "size_score.json")
    comp_json = os.path.join(metas_dir, "composition_score.json")

    reverse_dir = "your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/Unsplash_viewchange_reverse"
    out_root = "your_absolute_dataset_path/Unsplash/vis_reverse_samples"

    # Load scores
    deqa_scores = load_json(deqa_json)  # {fname: float}
    size_scores = load_json(size_json)  # {fname: KB}
    comp_scores = load_comp_scores(comp_json)  # {fname: float}

    # Buckets
    deqa_low = [fname for fname, v in deqa_scores.items() if v is not None and 1.0 <= float(v) < 2.0]
    size_small = [fname for fname, v in size_scores.items() if v is not None and float(v) < 100.0]
    comp_low = [fname for fname, v in comp_scores.items() if v is not None and 1.0 <= float(v) < 2.0]

    # Sample up to 30 each
    def sample_list(lst, k):
        lst2 = list(lst)
        random.shuffle(lst2)
        return lst2[: min(len(lst2), k)]

    sample_deqa = sample_list(deqa_low, 30)
    sample_size = sample_list(size_small, 30)
    sample_comp = sample_list(comp_low, 30)

    # Copy triplets
    n1 = copy_triplets(sample_deqa, reverse_dir, os.path.join(out_root, "deqa_1-2"))
    n2 = copy_triplets(sample_size, reverse_dir, os.path.join(out_root, "size_lt_100kb"))
    n3 = copy_triplets(sample_comp, reverse_dir, os.path.join(out_root, "comp_1-2"))

    print(f"deqa 1-2: requested 30, copied {n1}")
    print(f"size < 100KB: requested 30, copied {n2}")
    print(f"comp 1-2: requested 30, copied {n3}")


if __name__ == "__main__":
    main()
