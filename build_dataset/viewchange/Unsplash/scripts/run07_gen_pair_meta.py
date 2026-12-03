import argparse
import json
from pathlib import Path


def build_pairs(data, edit_dir):
    pairs = {}
    for image_id, groups in data.items():
        pairs[image_id] = {}
        for ratio, entries in groups.items():
            group = []
            for entry in entries:
                source = entry["pair"][0]
                edit_name = f"{Path(source).stem}_edit.jpg"
                if not (edit_dir / edit_name).is_file():
                    # Historical inference runs included the sample ID and ratio.
                    legacy_name = f"{image_id}_{ratio}_{image_id}_edit.jpg"
                    if not (edit_dir / legacy_name).is_file():
                        raise FileNotFoundError(edit_dir / edit_name)
                    edit_name = legacy_name
                group.append([edit_name, source])
            pairs[image_id][ratio] = group
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pair reverse edits with their original images.")
    parser.add_argument("--input", type=Path, default="your_absolute_dataset_path/Unsplash/metas/test_dist_25k.json")
    parser.add_argument("--edit-dir", type=Path, default="your_absolute_dataset_path/Unsplash/results_reverse/checkpoint-0020000-ema/Unsplash_viewchange_reverse")
    parser.add_argument("--output", type=Path, default="your_absolute_dataset_path/Unsplash/metas/pairs_25k.json")
    args = parser.parse_args()

    with args.input.open() as stream:
        pairs = build_pairs(json.load(stream), args.edit_dir)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w") as stream:
        json.dump(pairs, stream, indent=2)
