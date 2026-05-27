#!/usr/bin/env python3
import json
import os
import subprocess
from typing import Tuple
from concurrent.futures import ThreadPoolExecutor, as_completed


def s3_cp(src: str, dst_path: str) -> Tuple[bool, str]:
    os.makedirs(os.path.dirname(dst_path) or ".", exist_ok=True)
    # If target already exists, skip to avoid redundant downloads
    if os.path.exists(dst_path):
        return True, "exists"
    cmd = ["aws", "s3", "--no-sign-request", "cp", src, dst_path]
    try:
        subprocess.run(cmd, check=True)
        return True, ""
    except subprocess.CalledProcessError as e:
        return False, f"exit {e.returncode}"
    except Exception as e:  # noqa: BLE001
        return False, str(e)


MAP_PATH = "/mnt/localssd/Data-IAA/NextCam/metas/merge_id_map.json"
OUT_DIR = "/mnt/localssd/Data-IAA/NextCam/images_dng"


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(MAP_PATH, "r", encoding="utf-8") as f:
        m = json.load(f)
    items = list(m.items())

    total = len(items)
    ok = 0
    err = 0
    completed = 0

    max_workers = 64

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_item = {}
        for (s3_uri, idname) in items:
            dst = os.path.join(OUT_DIR, idname)
            future = executor.submit(s3_cp, s3_uri, dst)
            future_to_item[future] = (s3_uri, dst)

        for future in as_completed(future_to_item):
            s3_uri, _ = future_to_item[future]
            try:
                success, e = future.result()
            except Exception as ex:
                success, e = False, str(ex)
            completed += 1
            if success:
                ok += 1
            else:
                err += 1
                with open(os.path.join(OUT_DIR, "download_errors.txt"), "a", encoding="utf-8") as ef:
                    ef.write(f"{s3_uri}\t{e}\n")
            print(f"Progress: {completed}/{total} (OK {ok}, ERR {err})")

    print(f"Requested: {total}, OK: {ok}, ERR: {err}. Output: {OUT_DIR}")


if __name__ == "__main__":
    main()
