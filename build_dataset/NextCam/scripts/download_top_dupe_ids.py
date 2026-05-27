#!/usr/bin/env python3
import hashlib
import json
import os
import random
import subprocess
from typing import Tuple


def safe_filename_from_uri(s3_uri: str) -> str:
    base = os.path.basename(s3_uri)
    h = hashlib.sha1(s3_uri.encode("utf-8")).hexdigest()[:8]
    if "." in base:
        name, ext = os.path.splitext(base)
        return f"{name}__{h}{ext}"
    return f"{base}__{h}"


def s3_cp(src: str, dst_dir: str) -> Tuple[bool, str]:
    os.makedirs(dst_dir, exist_ok=True)
    cmd = ["aws", "s3", "--no-sign-request", "cp", src, dst_dir]
    try:
        subprocess.run(cmd, check=True)
        return True, ""
    except subprocess.CalledProcessError as e:
        return False, f"exit {e.returncode}"
    except Exception as e:  # noqa: BLE001
        return False, str(e)


DUPES_JSON = "/mnt/localssd/Data-IAA/NextCam/metas/dupe_id_to_paths.json"
OUT_DIR = "/mnt/localssd/Data-IAA/NextCam/dupe_check"
TOP_N = 5
PER_ID = 3
SEED = 11


def main() -> None:
    with open(DUPES_JSON, "r", encoding="utf-8") as f:
        dupes = json.load(f)

    # Sort IDs by descending count
    items = sorted(dupes.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    items = items[: TOP_N]

    rnd = random.Random(SEED)

    total_requested = 0
    total_ok = 0
    total_err = 0

    for idname, paths in items:
        print(f"ID {idname} has {len(paths)} paths")
        sample = paths if len(paths) <= PER_ID else rnd.sample(paths, PER_ID)
        id_dir = os.path.join(OUT_DIR, idname)
        os.makedirs(id_dir, exist_ok=True)

        # Download into a temp file name first, then rename with hash to avoid collisions
        for uri in sample:
            target_dir = id_dir
            # Use aws cp into the dir; afterwards, rename with hash if a collision would occur
            ok, err = s3_cp(uri, target_dir)
            total_requested += 1
            if not ok:
                total_err += 1
                print(f"ERR {uri} :: {err}")
                continue
            total_ok += 1
            # rename to collision-safe name
            downloaded_name = os.path.basename(uri)
            downloaded_path = os.path.join(target_dir, downloaded_name)
            safe_name = safe_filename_from_uri(uri)
            safe_path = os.path.join(target_dir, safe_name)
            try:
                if os.path.exists(downloaded_path):
                    if downloaded_path != safe_path:
                        if os.path.exists(safe_path):
                            os.remove(downloaded_path)
                        else:
                            os.rename(downloaded_path, safe_path)
            except Exception as e:  # noqa: BLE001
                print(f"WARN rename failed for {downloaded_path} -> {safe_path}: {e}")

    print(f"Requested: {total_requested}, OK: {total_ok}, ERR: {total_err}. Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
