import glob
import os
import pandas as pd
import threading

from concurrent.futures import ThreadPoolExecutor
from shutil import copyfile


min_view = float('inf')
min_download = float('inf')
max_view = float('-inf')
max_download = float('-inf')
threshold_view = 10000   # 10000 views
threshold_download = 100   # 100 downloads
resize = 1024
img_dir = f'your_absolute_dataset_path/Unsplash/images_{resize}/'
filter_dir = f'your_absolute_dataset_path/Unsplash/images_filter_viewnum/'
os.makedirs(filter_dir, exist_ok=True)
path = 'your_absolute_dataset_path/Unsplash/contents/'
documents = ['photos', 'keywords', 'collections', 'conversions', 'colors']
datasets = {}

for doc in documents:
    files = glob.glob(path + doc + ".csv*")
    subsets = []
    for filename in files:
        df = pd.read_csv(filename, sep='\t', header=0)
        subsets.append(df)
        datasets[doc] = pd.concat(subsets, axis=0, ignore_index=True)

photo_id = datasets['photos']['photo_id']
stats_views = datasets['photos']['stats_views']
stats_downloads = datasets['photos']['stats_downloads']
assert len(photo_id) == len(stats_views) == len(stats_downloads)

# Thread-safe counter
lock = threading.Lock()
processed_count = 0

def filter_image(idx):
    global processed_count
    global min_view
    global min_download
    global max_view
    global max_download

    img_id = photo_id[idx]
    orig_path = os.path.join(img_dir, f"{idx:06d}_{img_id}.jpg")
    filter_path = os.path.join(filter_dir, f"{idx:06d}_{img_id}.jpg")
    
    if not os.path.exists(orig_path):
        with lock:
            processed_count += 1
            print(f"Skipping {processed_count}/{total_images}: {orig_path} (not exists)")
        return

    if os.path.exists(filter_path):
        with lock:
            processed_count += 1
            print(f"Skipping {processed_count}/{total_images}: {filter_path} (already exists)")
        return

    processed_count += 1

    min_view = min(min_view, stats_views[idx])
    min_download = min(min_download, stats_downloads[idx])
    max_view = max(max_view, stats_views[idx])
    max_download = max(max_download, stats_downloads[idx])

    if stats_views[idx] < threshold_view:
        copyfile(orig_path, filter_path)
        with lock:
            print(f"Filtered {processed_count}/{total_images}: {filter_path}")
    else:
        with lock:
            print(f"Skipping {processed_count}/{total_images}: {orig_path} (viewtime > {threshold_view})")

    if stats_downloads[idx] < threshold_download:
        copyfile(orig_path, filter_path)
        with lock:
            print(f"Filtered {processed_count}/{total_images}: {filter_path}")
    else:
        with lock:
            print(f"Skipping {processed_count}/{total_images}: {orig_path} (download > {threshold_download})")


# Limit for testing
max_workers = 8
max_images = None
if max_images is not None:
    total_images = min(len(photo_id), max_images)
else:
    total_images = len(photo_id)
image_indices = list(range(total_images))

print(f"Starting download of {total_images} images with {max_workers} threads...")

# Use ThreadPoolExecutor to download images in parallel
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    executor.map(filter_image, image_indices)

print(f"Download completed! Total processed: {processed_count}")
print(f"Min view: {min_view}, Min download: {min_download}")
print(f"Max view: {max_view}, Max download: {max_download}")
