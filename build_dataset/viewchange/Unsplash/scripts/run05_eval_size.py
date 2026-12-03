import os
import json


def list_image_paths(root_dir):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
    paths = []
    for entry in os.scandir(root_dir):
        if entry.is_file():
            _, ext = os.path.splitext(entry.name)
            if ext.lower() in exts:
                paths.append(entry.path)
    paths.sort()
    return paths


def main():
    images_dir = "your_absolute_dataset_path/Unsplash/images_1024"
    output_json = "your_absolute_dataset_path/Unsplash/metas/size_score.json"

    image_paths = list_image_paths(images_dir)
    print(f"num_images={len(image_paths)}")
    if not image_paths:
        raise FileNotFoundError(f"No images found in {images_dir}")

    results = {}

    for p in image_paths:
        try:
            size_bytes = os.path.getsize(p)
        except Exception as e:
            print(f"failed to stat {p}: {e}")
            continue
        name = os.path.basename(p)
        size_kb = round(size_bytes / 1024.0, 2)
        results[name] = size_kb

    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2, sort_keys=True)


if __name__ == "__main__":
    main()
