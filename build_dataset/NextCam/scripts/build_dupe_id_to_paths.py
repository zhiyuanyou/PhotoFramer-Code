#!/usr/bin/env python3
import json
import os
from collections import defaultdict
from typing import Dict, List


def load_map(path: str) -> Dict[str, str]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def invert_keep_dupes(path_to_idname: Dict[str, str]) -> Dict[str, List[str]]:
    id_to_paths: Dict[str, List[str]] = defaultdict(list)
    for p, idname in path_to_idname.items():
        id_to_paths[idname].append(p)
    return {k: v for k, v in id_to_paths.items() if len(v) > 1}


INPUT_PATH = "/mnt/localssd/Data-IAA/NextCam/metas/merge_id_map.json"
OUTPUT_PATH = "/mnt/localssd/Data-IAA/NextCam/metas/dupe_id_to_paths.json"


def main() -> None:
    m = load_map(INPUT_PATH)
    dupe = invert_keep_dupes(m)

    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(dupe, f, ensure_ascii=False, indent=2)

    print(f"Total entries: {len(m)}\nDuplicate ID groups: {len(dupe)}\nOutput: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
