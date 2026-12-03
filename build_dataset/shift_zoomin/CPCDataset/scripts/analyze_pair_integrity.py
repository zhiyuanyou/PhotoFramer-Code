#!/usr/bin/env python3
import json
import os
import re
from collections import defaultdict


def normalize_image_name(image_name):
    """Ensure image name has .jpg extension"""
    if not image_name.endswith('.jpg'):
        return image_name + '.jpg'
    return image_name


def load_pairs_json(json_path):
    """Load pairs from JSON file and return as list"""
    print(f"Loading pairs from: {json_path}")
    
    with open(json_path, 'r') as f:
        pairs_dict = json.load(f)
    
    pairs_list = []
    image_names = set()
    
    for image_name, ratios in pairs_dict.items():
        # Normalize image name to include .jpg extension
        normalized_name = normalize_image_name(image_name)
        image_names.add(normalized_name)
        
        for ratio_name, pairs in ratios.items():
            for pair in pairs:
                pairs_list.append({
                    'image_name': normalized_name,
                    'ratio': ratio_name,
                    'path1': pair[0],
                    'path2': pair[1]
                })
    
    print(f"Loaded {len(pairs_list)} pairs from {len(image_names)} unique images")
    return pairs_list, image_names


def load_mos_json(json_path):
    """Load MOS optimization JSON and create lookup dict"""
    print(f"Loading MOS data from: {json_path}")
    
    with open(json_path, 'r') as f:
        mos_data = json.load(f)
    
    # Create lookup dict: {image_name: {box_tuple: mos_value}}
    mos_lookup = defaultdict(dict)
    
    for item in mos_data:
        # Normalize image name to include .jpg extension
        image_name = normalize_image_name(item['image'])
        box = tuple(item['box'])  # Convert to tuple for hashable key
        mos = item['mos']
        mos_lookup[image_name][box] = mos
    
    print(f"Loaded MOS data for {len(mos_lookup)} images")
    return mos_lookup


def parse_filename(filename):
    """Parse filename to extract image_name, ratio, box, and mos"""
    # Pattern: {image_name}_x4_{ratio}_box-{x1}-{y1}-{x2}-{y2}_mos{mos}.jpg
    pattern = r'(.+)_x4_(.+)_box-(\d+)-(\d+)-(\d+)-(\d+)_mos([0-9.]+)\.jpg'
    match = re.match(pattern, filename)
    
    if not match:
        raise ValueError(f"Cannot parse filename: {filename}")
    
    image_name, ratio, x1, y1, x2, y2, mos = match.groups()
    
    return {
        'image_name': normalize_image_name(image_name),  # Ensure .jpg extension
        'ratio': ratio,
        'box': (int(x1), int(y1), int(x2), int(y2)),
        'mos': float(mos)
    }


def extract_path_info(path):
    """Extract info from path: image_name/ratio/filename.jpg"""
    parts = path.split('/')
    if len(parts) != 3:
        raise ValueError(f"Invalid path format: {path}")
    
    image_name, ratio, filename = parts
    file_info = parse_filename(filename)
    
    # Normalize directory image name for comparison
    normalized_dir_image_name = normalize_image_name(image_name)
    
    # Verify consistency
    if file_info['image_name'] != normalized_dir_image_name:
        raise ValueError(f"Image name mismatch in path {path}: "
                        f"directory={normalized_dir_image_name}, filename={file_info['image_name']}")
    
    if file_info['ratio'] != ratio:
        raise ValueError(f"Ratio mismatch in path {path}: "
                        f"directory={ratio}, filename={file_info['ratio']}")
    
    return file_info


def check_train_test_separation(train_images, test_images):
    """Check that train and test images have no overlap"""
    print("\n=== Checking Train/Test Separation ===")
    
    overlap = train_images & test_images
    
    if overlap:
        print(f"❌ FAILED: Found {len(overlap)} overlapping images between train and test:")
        for img in sorted(list(overlap)[:10]):  # Show first 10
            print(f"  - {img}")
        if len(overlap) > 10:
            print(f"  ... and {len(overlap) - 10} more")
        return False
    else:
        print(f"✅ PASSED: No overlap between train ({len(train_images)}) and test ({len(test_images)}) images")
        return True


def check_mos_consistency(pairs, mos_lookup):
    """Check that MOS values in filenames match the JSON data"""
    print("\n=== Checking MOS Consistency ===")
    
    errors = []
    checked_count = 0
    
    for pair in pairs:
        for path_key in ['path1', 'path2']:
            path = pair[path_key]
            
            try:
                file_info = extract_path_info(path)
                image_name = file_info['image_name']
                box = file_info['box']
                file_mos = file_info['mos']
                
                # Check if image exists in MOS lookup
                if image_name not in mos_lookup:
                    errors.append(f"Image {image_name} not found in MOS JSON")
                    continue
                
                # Check if box exists for this image
                if box not in mos_lookup[image_name]:
                    errors.append(f"Box {box} not found for image {image_name} in MOS JSON")
                    continue
                
                # Check MOS consistency
                json_mos = mos_lookup[image_name][box]
                if abs(file_mos - json_mos) > 1e-6:  # Allow small floating point differences
                    errors.append(f"MOS mismatch for {path}: file={file_mos}, json={json_mos}")
                
                checked_count += 1
                
            except Exception as e:
                errors.append(f"Error processing {path}: {e}")
    
    if errors:
        print(f"❌ FAILED: Found {len(errors)} MOS consistency errors:")
        for error in errors[:10]:  # Show first 10
            print(f"  - {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
        return False
    else:
        print(f"✅ PASSED: All {checked_count} MOS values are consistent")
        return True


def check_pair_constraints(pairs):
    """Check pair-level constraints"""
    print("\n=== Checking Pair Constraints ===")
    
    errors = []
    
    for i, pair in enumerate(pairs):
        try:
            # Extract info from both paths
            info1 = extract_path_info(pair['path1'])
            info2 = extract_path_info(pair['path2'])
            
            mos1 = info1['mos']
            mos2 = info2['mos']
            
            # Check 1: First MOS should be smaller than second
            if mos1 >= mos2:
                errors.append(f"Pair {i}: mos1 ({mos1}) should be < mos2 ({mos2})")
            
            # Check 2: Second MOS should be >= 4.0
            if mos2 < 4.0:
                errors.append(f"Pair {i}: mos2 ({mos2}) should be >= 4.0")
            
            # Check 3: MOS difference should be >= 0.6
            mos_diff = mos2 - mos1
            if mos_diff < 0.6:
                errors.append(f"Pair {i}: MOS difference ({mos_diff:.3f}) should be >= 0.6")
            
            # Check 4: Both should be from same image and ratio
            if info1['image_name'] != info2['image_name']:
                errors.append(f"Pair {i}: Different images ({info1['image_name']} vs {info2['image_name']})")
            
            if info1['ratio'] != info2['ratio']:
                errors.append(f"Pair {i}: Different ratios ({info1['ratio']} vs {info2['ratio']})")
            
        except Exception as e:
            errors.append(f"Pair {i}: Error processing - {e}")
    
    if errors:
        print(f"❌ FAILED: Found {len(errors)} pair constraint violations:")
        for error in errors[:10]:  # Show first 10
            print(f"  - {error}")
        if len(errors) > 10:
            print(f"  ... and {len(errors) - 10} more")
        return False
    else:
        print(f"✅ PASSED: All {len(pairs)} pairs satisfy constraints")
        return True


def print_statistics(train_pairs, test_pairs, train_images, test_images):
    """Print overall statistics"""
    print("\n=== Statistics ===")
    print(f"Train pairs: {len(train_pairs)}")
    print(f"Test pairs: {len(test_pairs)}")
    print(f"Train images: {len(train_images)}")
    print(f"Test images: {len(test_images)}")
    print(f"Total unique images: {len(train_images | test_images)}")
    
    # Ratio distribution
    def get_ratio_counts(pairs):
        ratio_counts = defaultdict(int)
        for pair in pairs:
            info = extract_path_info(pair['path1'])
            ratio_counts[info['ratio']] += 1
        return ratio_counts
    
    print("\nTrain ratio distribution:")
    for ratio, count in sorted(get_ratio_counts(train_pairs).items()):
        print(f"  {ratio}: {count}")
    
    print("\nTest ratio distribution:")
    for ratio, count in sorted(get_ratio_counts(test_pairs).items()):
        print(f"  {ratio}: {count}")


def main():
    # File paths
    train_pairs_path = "your_absolute_dataset_path/CPCDataset/metas/train_pairs_mos_99k.json"
    test_pairs_path = "your_absolute_dataset_path/CPCDataset/metas/test_pairs_mos_11k.json"
    mos_json_path = "your_absolute_dataset_path/CPCDataset/metas/mos_optim_polynomial.json"
    
    print("🔍 Starting comprehensive data validation...")
    
    # Load data
    train_pairs, train_images = load_pairs_json(train_pairs_path)
    test_pairs, test_images = load_pairs_json(test_pairs_path)
    mos_lookup = load_mos_json(mos_json_path)
    
    # Combine all pairs for some checks
    all_pairs = train_pairs + test_pairs
    
    # Run all checks
    checks_passed = 0
    total_checks = 4
    
    if check_train_test_separation(train_images, test_images):
        checks_passed += 1
    
    if check_mos_consistency(all_pairs, mos_lookup):
        checks_passed += 1
    
    if check_pair_constraints(train_pairs):
        checks_passed += 1
    
    if check_pair_constraints(test_pairs):
        checks_passed += 1
    
    # Print statistics
    print_statistics(train_pairs, test_pairs, train_images, test_images)
    
    # Final result
    print(f"\n{'='*50}")
    if checks_passed == total_checks:
        print(f"🎉 ALL CHECKS PASSED ({checks_passed}/{total_checks})")
        print("✅ Data validation successful!")
    else:
        print(f"❌ SOME CHECKS FAILED ({checks_passed}/{total_checks})")
        print("🚨 Data validation failed!")
    print(f"{'='*50}")
    
    return checks_passed == total_checks


if __name__ == "__main__":
    success = main()
    exit(0 if success else 1) 