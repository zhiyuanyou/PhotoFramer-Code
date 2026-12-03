#!/usr/bin/env python3
import sys
import json
from collections import defaultdict
from pathlib import Path


def main():
    default_root = "your_absolute_dataset_path/DL3DV/dl3dv_jpg"
    root = sys.argv[1] if len(sys.argv) > 1 else default_root
    root_path = Path(root)

    wh_to_scenes = defaultdict(list)
    missing_or_invalid = []

    for scene_dir in sorted([p for p in root_path.iterdir() if p.is_dir()]):
        tf_path = scene_dir / "transforms.json"

        with open(tf_path, "r") as f:
            data = json.load(f)
        w = int(data.get("w")) if data.get("w") is not None else None
        h = int(data.get("h")) if data.get("h") is not None else None
        if w is None or h is None:
            missing_or_invalid.append((scene_dir.name, "missing w/h in transforms.json"))
            continue
        wh_to_scenes[(w, h)].append(scene_dir.name)

    standard = (3840, 2160)
    total_scenes = sum(len(v) for v in wh_to_scenes.values()) + len(missing_or_invalid)

    print(f"Total scenes scanned: {total_scenes}")
    if standard in wh_to_scenes:
        print(f"Standard {standard[0]}x{standard[1]} count: {len(wh_to_scenes[standard])}")

    print("Other w,h stats (w x h : count):")
    allowed = {standard, (standard[1], standard[0])}
    others = {k: v for k, v in wh_to_scenes.items() if k not in allowed}
    if not others:
        print("- None")
    else:
        for (w, h), scenes in sorted(others.items()):
            print(f"- {w}x{h}: {len(scenes)}")

    if missing_or_invalid:
        print("Scenes with missing/invalid transforms.json:")
        for name, reason in missing_or_invalid:
            print(f"- {name}: {reason}")

    # Write lists per requirement
    metas_dir = Path("your_absolute_dataset_path/DL3DV/metas")
    metas_dir.mkdir(parents=True, exist_ok=True)

    # Generate files for all non-compliant resolutions, combining both orientations
    # Skip both the standard (3840x2160) and its rotated form (2160x3840).
    non_compliant_pairs = set()
    for (w, h) in wh_to_scenes.keys():
        if (w, h) in allowed:
            continue
        key = tuple(sorted((w, h)))  # (min_dim, max_dim)
        non_compliant_pairs.add(key)

    for min_dim, max_dim in sorted(non_compliant_pairs):
        scenes = set()
        # gather both orientations
        scenes.update(wh_to_scenes.get((min_dim, max_dim), []))
        scenes.update(wh_to_scenes.get((max_dim, min_dim), []))
        scenes = sorted(scenes)
        out_path = metas_dir / f"scenes_{max_dim}x{min_dim}_or_{min_dim}x{max_dim}.txt"
        with open(out_path, "w") as f:
            for sid in scenes:
                f.write(f"{sid}\n")
        print(f"Wrote {len(scenes)} scene ids to: {out_path}")


if __name__ == "__main__":
    main()
