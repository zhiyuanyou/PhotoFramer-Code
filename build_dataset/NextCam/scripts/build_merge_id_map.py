#!/usr/bin/env python3
import json
import os
import re
from typing import Dict, Iterable, List, Optional


# ID definition: starts with NXT_/CML_, then YYYYMMDD_HHMMSS, optional _digits
# We match as a PREFIX so that extra suffixes like " PM 2" are ignored when present
ID_PREFIX_RE = re.compile(r"^(?:NXT|CML)_[0-9]{8}_[0-9]{6}(?:_[0-9]+)?", re.IGNORECASE)


def read_lines(path: str) -> Iterable[str]:
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield line


def extract_id_from_path(s3_path: str) -> Optional[str]:
    # Strip scheme to parse segments
    key = s3_path.split("://", 1)[1].split("/", 1)[1] if s3_path.startswith("s3://") else s3_path
    segments: List[str] = [seg for seg in key.split("/") if seg]

    # 1) Try directory segments (from right to left: nearest to file often holds the ID)
    for seg in reversed(segments[:-1]):
        m = ID_PREFIX_RE.match(seg)
        if m:
            return m.group(0).upper()

    # 2) Try filename stem
    if segments:
        filename = segments[-1]
        stem, _ = os.path.splitext(filename)
        m = ID_PREFIX_RE.match(stem)
        if m:
            return m.group(0).upper()

    return None


INPUT_PATH = "/mnt/localssd/Data-IAA/NextCam/original_s3_paths_nextcam_burst.txt"
OUTPUT_PATH = "/mnt/localssd/Data-IAA/NextCam/metas/merge_id_map.json"


def main() -> None:
    all_lines = list(read_lines(INPUT_PATH))

    filtered: List[str] = []
    for ln in all_lines:
        key = ln.split("://", 1)[1].split("/", 1)[1] if ln.startswith("s3://") else ln
        parts = [p for p in key.split("/") if p]
        filename = parts[-1] if parts else ""
        if "merge" in filename.lower():
            filtered.append(ln)

    result: Dict[str, str] = {}
    missing: List[str] = []

    for p in filtered:
        scene_id = extract_id_from_path(p)
        if scene_id is None:
            missing.append(p)
            continue
        result[p] = f"{scene_id}_merged.dng"

    # Write JSON mapping
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)

    print(
        f"Total lines: {len(all_lines)}\n"
        f"Filtered by filename contains 'merge': {len(filtered)}\n"
        f"Mapped: {len(result)}\n"
        f"Missing ID: {len(missing)}\n"
        f"Output: {OUTPUT_PATH}"
    )
    if missing:
        sample_path = os.path.join(os.path.dirname(OUTPUT_PATH), "merge_id_missing_samples.txt")
        with open(sample_path, "w", encoding="utf-8") as f:
            for p in missing[:200]:
                f.write(p + "\n")
        print(f"Wrote samples of missing IDs: {sample_path}")


if __name__ == "__main__":
    main()
