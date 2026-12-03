import pandas as pd
import glob
import requests
import os
from concurrent.futures import ThreadPoolExecutor
import threading

resize = 1024
save_dir = f'./images_{resize}/'
os.makedirs(save_dir, exist_ok=True)
path = './contents/'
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
photo_image_url = datasets['photos']['photo_image_url']
photo_height = datasets['photos']['photo_height']
photo_width = datasets['photos']['photo_width']
assert len(photo_image_url) == len(photo_height) == len(photo_width)

# Thread-safe counter
lock = threading.Lock()
processed_count = 0

def download_image(idx):
    global processed_count

    img_id = photo_id[idx]
    save_path = os.path.join(save_dir, f"{idx:06d}_{img_id}.jpg")
    
    if os.path.exists(save_path):
        with lock:
            processed_count += 1
            print(f"Skipping {processed_count}/{total_images}: {save_path} (already exists)")
        return
    
    img_url = photo_image_url[idx]
    w, h = photo_width[idx], photo_height[idx]
    edge = "w" if w < h else "h"
    img_url = img_url + f"?{edge}={resize}"
    
    r = requests.get(img_url)
    if r.status_code == 200:
        with open(save_path, "wb") as f:
            f.write(r.content)
        with lock:
            processed_count += 1
            print(f"Downloaded {processed_count}/{total_images}: {save_path}")
    else:
        with lock:
            processed_count += 1
            print(f"Failed {processed_count}/{total_images}: {img_url} (HTTP {r.status_code})")

# Limit for testing
max_workers = 8
max_images = None
if max_images is not None:
    total_images = min(len(photo_image_url), max_images)
else:
    total_images = len(photo_image_url)
image_indices = list(range(total_images))

print(f"Starting download of {total_images} images with {max_workers} threads...")

# Use ThreadPoolExecutor to download images in parallel
with ThreadPoolExecutor(max_workers=max_workers) as executor:
    executor.map(download_image, image_indices)

print(f"Download completed! Total processed: {processed_count}")
