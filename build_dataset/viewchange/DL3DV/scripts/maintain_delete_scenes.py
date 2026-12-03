#!/usr/bin/env python3
import os
import sys
import shutil
from pathlib import Path


def read_scene_ids(file_path: str):
    p = Path(file_path)
    if not p.exists():
        return []
    with open(p, 'r') as f:
        return [line.strip() for line in f if line.strip()]


def main():
    root_dir = 'your_absolute_dataset_path/DL3DV/dl3dv_jpg'
    list_1080 = 'your_absolute_dataset_path/DL3DV/metas/scenes_1920x1080_or_1080x1920.txt'
    list_720 = 'your_absolute_dataset_path/DL3DV/metas/scenes_1280x720_or_720x1280.txt'

    # Allow overriding via CLI: delete_scenes.py [root_dir] [list_1080] [list_720]
    if len(sys.argv) >= 2:
        root_dir = sys.argv[1]
    if len(sys.argv) >= 3:
        list_1080 = sys.argv[2]
    if len(sys.argv) >= 4:
        list_720 = sys.argv[3]

    scene_ids = set(read_scene_ids(list_1080)) | set(read_scene_ids(list_720))

    root_path = Path(root_dir)

    count = 0
    for sid in sorted(scene_ids):
        scene_path = root_path / sid
        shutil.rmtree(scene_path)
        print(f'Deleted: {scene_path}')
        count += 1

    print(f'Total deleted: {count}')


if __name__ == '__main__':
    main()
