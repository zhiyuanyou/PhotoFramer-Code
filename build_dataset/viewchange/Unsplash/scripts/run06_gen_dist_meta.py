#!/usr/bin/env python3

import os
import json
import numpy as np
from PIL import Image
import glob

def get_image_ratio_category(width, height):
    """
    Determine the image ratio category based on width and height.
    
    Categories:
    - "1x1" (ratio = 1.0)
    - "7x6_h>w", "7x6_h<w" (ratio = 6/7 ≈ 0.857, 7/6 ≈ 1.167)
    - "4x3_h>w", "4x3_h<w" (ratio = 3/4 = 0.75, 4/3 ≈ 1.333)
    - "3x2_h>w", "3x2_h<w" (ratio = 2/3 ≈ 0.667, 3/2 = 1.5)
    - "16x9_h>w", "16x9_h<w" (ratio = 9/16 = 0.5625, 16/9 ≈ 1.778)
    - "2x1_h>w", "2x1_h<w" (ratio = 1/2 = 0.5, 2/1 = 2.0)
    """
    
    ratio = width / height
    
    # Define ratio categories with their target ratios
    ratio_categories = {
        "1x1": 1.0,
        "7x6_h<w": 7/6,      # ~1.167
        "7x6_h>w": 6/7,      # ~0.857
        "4x3_h<w": 4/3,      # ~1.333
        "4x3_h>w": 3/4,      # 0.75
        "3x2_h<w": 3/2,      # 1.5
        "3x2_h>w": 2/3,      # ~0.667
        "16x9_h<w": 16/9,    # ~1.778
        "16x9_h>w": 9/16,    # 0.5625
        "2x1_h<w": 2/1,      # 2.0
        "2x1_h>w": 1/2,      # 0.5
    }
    
    # Check if ratio is within valid range [0.45, 2.2]
    if ratio < 0.45 or ratio > 2.2:
        return None, ratio
    
    # Find the closest ratio category
    min_diff = float('inf')
    best_category = None
    
    for category, target_ratio in ratio_categories.items():
        diff = abs(ratio - target_ratio)
        if diff < min_diff:
            min_diff = diff
            best_category = category
    
    return best_category, ratio

def process_images(images_dir, output_path):
    """
    Process all images in the directory and create a JSON file.
    """
    
    # Get all jpg images
    image_files = glob.glob(os.path.join(images_dir, "*.jpg"))
    print(f"Found {len(image_files)} images to process")
    
    # Dictionary to store final results: {image_name_without_suffix: {ratio: [entry]}}
    final_results = {}
    category_counts = {}
    outliers = []
    
    for image_path in sorted(image_files):
        # Get image filename
        image_filename = os.path.basename(image_path)
        # Remove .jpg suffix for the key
        image_name_no_suffix = os.path.splitext(image_filename)[0]
        
        # Open image to get dimensions
        with Image.open(image_path) as img:
            width, height = img.size
            
        # Get ratio category
        category, ratio = get_image_ratio_category(width, height)
        
        if category is None:
            # Image ratio is outside [0.45, 2.2] range
            outliers.append({
                "filename": image_filename,
                "width": width,
                "height": height, 
                "ratio": ratio
            })
            print(f"Outlier: {image_filename} - {width}x{height} (ratio: {ratio:.3f})")
            continue
        
        # Count categories for summary
        if category not in category_counts:
            category_counts[category] = 0
        category_counts[category] += 1
        
        # Create entry
        entry = {
            "pair": [
                image_filename,  # First element: the image with suffix
                None             # Second element: None as requested
            ],
            "text": None         # Text value: None as requested
        }
        
        # Structure: {image_name_no_suffix: {ratio: [entry]}}
        final_results[image_name_no_suffix] = {
            category: [entry]
        }
    
    # Print summary
    print("\nProcessing Summary:")
    total_processed = 0
    for category, count in category_counts.items():
        total_processed += count
        print(f"  {category}: {count} images")
    
    print(f"  Total processed: {total_processed}")
    print(f"  Outliers (ratio outside [0.45, 2.2]): {len(outliers)}")
    
    # Save JSON file
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(final_results, f, indent=4, ensure_ascii=False)
    
    print(f"\nJSON file saved to: {output_path}")
    
    if outliers:
        print("\nOutlier images (ratio outside [0.45, 2.2]):")
        for outlier in outliers:
            print(f"  {outlier['filename']}: {outlier['width']}x{outlier['height']} (ratio: {outlier['ratio']:.3f})")

def main():
    # Paths
    images_dir = "your_absolute_dataset_path/Unsplash/images_1024"
    output_path = "your_absolute_dataset_path/Unsplash/metas/test_dist_25k.json"
    
    # Check if images directory exists
    if not os.path.exists(images_dir):
        print(f"Error: Images directory does not exist: {images_dir}")
        return
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(output_path)
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Process images and create JSON
    process_images(images_dir, output_path)
    
    print("Script completed successfully!")

if __name__ == "__main__":
    main()
