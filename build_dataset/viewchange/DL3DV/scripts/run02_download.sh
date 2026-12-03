python "$(dirname "$0")/run02_download.py" \
--hash_txt ../metas/scenes_1920x1080_or_1080x1920.txt \
--original_dir your_absolute_dataset_path/DL3DV/dl3dv_png \
--process_dir your_absolute_dataset_path/DL3DV/dl3dv_jpg \
--subset 1K \
--resolution 2K \
--file_type images+poses \
--clean_cache \
--workers 16
