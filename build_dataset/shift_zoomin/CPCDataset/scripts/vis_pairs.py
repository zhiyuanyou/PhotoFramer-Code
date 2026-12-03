import json
import os
import random
import numpy as np
from PIL import Image
import argparse
from collections import defaultdict
import re


def load_pairs_json(json_path):
    """Load pairs from JSON file"""
    print(f"Loading pairs from: {json_path}")
    
    with open(json_path, 'r') as f:
        pairs_dict = json.load(f)
    
    # Convert to flat list of pairs
    pairs_list = []
    for image_name, ratios in pairs_dict.items():
        for ratio_name, pairs in ratios.items():
            for pair in pairs:
                pairs_list.append({
                    'image_name': image_name,
                    'ratio': ratio_name,
                    'path1': pair[0],
                    'path2': pair[1]
                })
    
    print(f"Loaded {len(pairs_list)} pairs from {len(pairs_dict)} images")
    return pairs_list


def extract_mos_from_path(path):
    """Extract MOS value from file path"""
    # Pattern: mos{value}.jpg
    pattern = r'mos([0-9.]+)\.jpg'
    match = re.search(pattern, path)
    if match:
        return float(match.group(1))
    raise ValueError(f"Cannot extract MOS value from path: {path}")


def determine_low_high_pair(pair):
    """Extract MOS values from paths, assuming path1 is low MOS and path2 is high MOS"""
    mos1 = extract_mos_from_path(pair['path1'])
    mos2 = extract_mos_from_path(pair['path2'])
    
    # Assert that the data follows expected ordering: path1 should be low MOS, path2 should be high MOS
    if mos1 >= mos2:
        raise ValueError(f"Data inconsistency: path1 MOS ({mos1}) should be < path2 MOS ({mos2}). "
                        f"Paths: {pair['path1']} vs {pair['path2']}")
    
    return {
        'image_name': pair['image_name'],
        'ratio': pair['ratio'],
        'low_path': pair['path1'],
        'high_path': pair['path2'],
        'low_mos': mos1,
        'high_mos': mos2
    }


def find_crop_image(relative_path, crops_base_dir):
    """Find cropped image file from relative path"""
    # relative_path format: image_name/ratio/filename.jpg
    full_path = os.path.join(crops_base_dir, relative_path)
    
    if os.path.exists(full_path):
        return full_path
    
    raise FileNotFoundError(f"Crop image not found: {full_path}")


def load_and_resize_pair(low_path, high_path, crops_base_dir):
    """Load cropped images and resize to smaller size"""
    
    # Find image files (will raise exception if not found)
    low_full_path = find_crop_image(low_path, crops_base_dir)
    high_full_path = find_crop_image(high_path, crops_base_dir)
    
    try:
        # Load images
        low_img = Image.open(low_full_path).convert('RGB')
        high_img = Image.open(high_full_path).convert('RGB')
        
        # Get sizes
        low_size = low_img.size  # (width, height)
        high_size = high_img.size
        
        # Determine target size (smaller of the two)
        target_width = min(low_size[0], high_size[0])
        target_height = min(low_size[1], high_size[1])
        target_size = (target_width, target_height)
        
        # Resize both images to target size
        low_resized = low_img.resize(target_size, Image.Resampling.LANCZOS)
        high_resized = high_img.resize(target_size, Image.Resampling.LANCZOS)
        
        return low_resized, high_resized, target_size
        
    except Exception as e:
        raise RuntimeError(f"Error loading/processing images {low_path} and {high_path}: {e}")


def save_individual_pairs(pairs_data, output_dir):
    """Save each pair as individual image file"""
    
    print(f"Saving {len(pairs_data)} individual pair images to: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    for i, pair_data in enumerate(pairs_data):
        # Create horizontal concatenation
        low_img_array = np.array(pair_data['low_img'])
        high_img_array = np.array(pair_data['high_img'])
        
        # Concatenate horizontally
        concat_img_array = np.hstack([low_img_array, high_img_array])
        concat_img = Image.fromarray(concat_img_array)
        
        # Generate filename with detailed info
        image_base = os.path.splitext(pair_data['image_name'])[0]
        filename = f"pair_{i:04d}_{image_base}_{pair_data['ratio']}_mos{pair_data['low_mos']:.1f}vs{pair_data['high_mos']:.1f}.jpg"
        
        # Clean filename (remove problematic characters)
        filename = filename.replace('/', '_').replace('\\', '_').replace(':', '_')
        
        output_path = os.path.join(output_dir, filename)
        
        # Save image
        concat_img.save(output_path, quality=95)
        
        if (i + 1) % 50 == 0:
            print(f"Saved {i + 1}/{len(pairs_data)} pairs")
    
    print(f"All {len(pairs_data)} pairs saved to {output_dir}")


def main():
    parser = argparse.ArgumentParser(description='Visualize MOS pairs from pairs JSON files')
    parser.add_argument('--train_pairs', 
                       default='your_absolute_dataset_path/CPCDataset/metas/train_pairs_mos_99k.json',
                       help='Path to train pairs JSON')
    parser.add_argument('--test_pairs', 
                       default='your_absolute_dataset_path/CPCDataset/metas/test_pairs_mos_11k.json',
                       help='Path to test pairs JSON')
    parser.add_argument('--crops_dir',
                       default='your_absolute_dataset_path/CPCDataset/crops_x4',
                       help='Base directory for cropped images')
    parser.add_argument('--num_pairs', type=int, default=500,
                       help='Number of pairs to sample')
    parser.add_argument('--output_dir', default='your_absolute_dataset_path/CPCDataset/vis_pairs_500',
                       help='Output directory for individual pair images')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    
    args = parser.parse_args()
    
    # Set random seed
    random.seed(args.seed)
    np.random.seed(args.seed)
    
    # Load pairs from both files
    print("Loading train pairs...")
    train_pairs = load_pairs_json(args.train_pairs)
    
    print("Loading test pairs...")
    test_pairs = load_pairs_json(args.test_pairs)
    
    # Combine all pairs
    all_pairs = train_pairs + test_pairs
    print(f"Total pairs available: {len(all_pairs)}")
    
    # Convert to low-high format 
    valid_pairs = []
    for pair in all_pairs:
        processed_pair = determine_low_high_pair(pair)
        valid_pairs.append(processed_pair)
    
    print(f"Valid pairs with MOS info: {len(valid_pairs)}")
    
    if len(valid_pairs) == 0:
        print("No valid pairs found!")
        return
    
    # Sample pairs
    num_to_sample = min(args.num_pairs, len(valid_pairs))
    sampled_pairs = random.sample(valid_pairs, num_to_sample)
    print(f"Sampled {num_to_sample} pairs")
    
    # Process pairs
    pairs_data = []
    
    for i, pair in enumerate(sampled_pairs):
        if i % 50 == 0:
            print(f"Processing pair {i+1}/{num_to_sample}")
        
        # Load and resize images (will raise exception if fails)
        low_img, high_img, size = load_and_resize_pair(
            pair['low_path'], pair['high_path'], args.crops_dir
        )
        
        pairs_data.append({
            'image_name': pair['image_name'],
            'ratio': pair['ratio'],
            'low_img': low_img,
            'high_img': high_img,
            'low_mos': pair['low_mos'],
            'high_mos': pair['high_mos'],
            'size': size
        })
    
    print(f"Successfully processed {len(pairs_data)} pairs")
    
    if len(pairs_data) == 0:
        print("No pairs could be processed!")
        return
    
    # Save individual pair images
    save_individual_pairs(pairs_data, args.output_dir)
    
    # Print statistics
    print(f"\nStatistics:")
    print(f"  Processed pairs: {len(pairs_data)}")
    print(f"  Average crop size: {np.mean([d['size'] for d in pairs_data], axis=0)}")
    
    ratio_counts = defaultdict(int)
    for data in pairs_data:
        ratio_counts[data['ratio']] += 1
    
    print(f"  Ratio distribution:")
    for ratio, count in sorted(ratio_counts.items()):
        print(f"    {ratio}: {count}")


if __name__ == "__main__":
    main()
