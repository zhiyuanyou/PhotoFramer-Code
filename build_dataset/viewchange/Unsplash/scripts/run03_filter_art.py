import glob
import os
import pandas as pd
import threading
import json

from concurrent.futures import ThreadPoolExecutor
from shutil import copyfile


keywords = ["abstract", "painting", "art", "artwork"]
resize = 1024
img_dir = f'your_absolute_dataset_path/Unsplash/images_{resize}/'
filter_dir = f'your_absolute_dataset_path/Unsplash/images_filter_art/'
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
ai_description = datasets['photos']['ai_description']
assert len(photo_id) == len(ai_description)

# Thread-safe counter
lock = threading.Lock()
processed_count = 0
art_filenames = []

def filter_image(idx):
    global processed_count

    img_id = photo_id[idx]
    base_name = f"{idx:06d}_{img_id}.jpg"
    orig_path = os.path.join(img_dir, base_name)
    filter_path = os.path.join(filter_dir, base_name)
    
    if not os.path.exists(orig_path):
        with lock:
            processed_count += 1
            print(f"Skipping {processed_count}/{total_images}: {orig_path} (not exists)")
        return

    processed_count += 1

    description = ai_description[idx]
    for keyword in keywords:
        if keyword in description:
            copyfile(orig_path, filter_path)
            with lock:
                art_filenames.append(base_name)
                print(f"Filtered {processed_count}/{total_images}: {filter_path}")
                print(img_id, description)
            break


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

# Save filtered art filenames list
out_json = 'your_absolute_dataset_path/Unsplash/metas/filter_art.json'
os.makedirs(os.path.dirname(out_json), exist_ok=True)
with open(out_json, 'w', encoding='utf-8') as f:
    json.dump(art_filenames, f, ensure_ascii=False, indent=2)
print(f"Saved {len(art_filenames)} art filenames to {out_json}")

print(f"Download completed! Total processed: {processed_count}")
