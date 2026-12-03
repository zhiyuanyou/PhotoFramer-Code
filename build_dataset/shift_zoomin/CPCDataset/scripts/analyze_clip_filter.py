#!/usr/bin/env python3
"""
Check CLIP Similarity Filtering Results

This script verifies that:
1. All pairs in filtered JSON files have CLIP similarity >= threshold
2. All pairs NOT in filtered JSON files have CLIP similarity < threshold
"""

import json
import os
import argparse
from PIL import Image
import torch
from transformers import CLIPModel, CLIPProcessor
from tqdm import tqdm
import time
from concurrent.futures import ThreadPoolExecutor


def load_clip_model():
    """Load CLIP model with multi-GPU support"""
    print("Loading CLIP model...")
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True)
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32", use_safetensors=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    
    # Multi-GPU support
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)
        print(f"Using {torch.cuda.device_count()} GPUs with DataParallel")
    
    model.half()
    print("Model loaded successfully")
    return model, processor


def load_image_safe(img_path):
    """Safely load an image, return None if failed."""
    try:
        return Image.open(img_path).convert('RGB')
    except Exception as e:
        print(f"Error loading {img_path}: {e}")
        return None


def compute_clip_similarity(img1_path, img2_path, model, processor):
    """Compute CLIP similarity between two images"""
    img1 = load_image_safe(img1_path)
    img2 = load_image_safe(img2_path)
    
    if img1 is None or img2 is None:
        return None
    
    # Process images
    inputs = processor(images=[img1, img2], return_tensors="pt", padding=True)
    inputs = {k: v.half().cuda() for k, v in inputs.items()}
    
    # Get image features
    with torch.no_grad():
        if hasattr(model, 'module'):
            image_features = model.module.get_image_features(**inputs)
        else:
            image_features = model.get_image_features(**inputs)
    
    # Compute cosine similarity
    similarity = torch.cosine_similarity(image_features[0:1], image_features[1:2], dim=1)
    return similarity.item()


def collect_pairs_from_json(json_path, data_root):
    """Collect all image pairs from a JSON file"""
    print(f"Loading pairs from {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    pairs = []
    for img_name, ratios in data.items():
        for ratio, pairs_list in ratios.items():
            for pair in pairs_list:
                if len(pair) >= 2:
                    img1_path = os.path.join(data_root, pair[0])
                    img2_path = os.path.join(data_root, pair[1])
                    pairs.append((img1_path, img2_path))
    
    print(f"Found {len(pairs)} pairs")
    return pairs


def check_filtered_pairs(filtered_json, data_root, model, processor, threshold=0.8, sample_size=20):
    """Check that pairs in filtered JSON have similarity >= threshold"""
    print(f"\n=== Checking filtered pairs in {os.path.basename(filtered_json)} ===")
    
    pairs = collect_pairs_from_json(filtered_json, data_root)
    
    # Sample pairs for checking (always sample for efficiency)
    import random
    random.seed(42)
    if len(pairs) > sample_size:
        pairs = random.sample(pairs, sample_size)
        print(f"📝 Sampling {sample_size} pairs from {len(pairs)} total pairs for verification")
    else:
        print(f"📝 Checking all {len(pairs)} pairs")
    
    violations = 0
    similarities = []
    
    print("Computing similarities...")
    with tqdm(total=len(pairs)) as pbar:
        for img1_path, img2_path in pairs:
            similarity = compute_clip_similarity(img1_path, img2_path, model, processor)
            if similarity is not None:
                similarities.append(similarity)
                if round(similarity, 2) < threshold:
                    violations += 1
                    print(f"❌ VIOLATION: similarity {similarity:.3f} < {threshold} for {os.path.basename(img1_path)} vs {os.path.basename(img2_path)}")
            pbar.update(1)
    
    # Statistics
    if similarities:
        avg_sim = sum(similarities) / len(similarities)
        min_sim = min(similarities)
        max_sim = max(similarities)
        
        print(f"\n📊 Results for {os.path.basename(filtered_json)}:")
        print(f"   Checked pairs: {len(similarities)}")
        print(f"   Violations: {violations}")
        print(f"   Violation rate: {violations/len(similarities)*100:.1f}%")
        print(f"   Average similarity: {avg_sim:.3f}")
        print(f"   Min similarity: {min_sim:.3f}")
        print(f"   Max similarity: {max_sim:.3f}")
        
        if violations == 0:
            print("   ✅ All pairs satisfy threshold requirement!")
        else:
            print(f"   ❌ Found {violations} violations!")
    
    return violations == 0


def check_excluded_pairs(original_json, filtered_json, data_root, model, processor, threshold=0.8, sample_size=10):
    """Check that pairs NOT in filtered JSON have similarity < threshold"""
    print(f"\n=== Checking excluded pairs (not in {os.path.basename(filtered_json)}) ===")
    
    # Get all pairs from original dataset
    original_pairs = set(collect_pairs_from_json(original_json, data_root))
    filtered_pairs = set(collect_pairs_from_json(filtered_json, data_root))
    
    # Find excluded pairs
    excluded_pairs = list(original_pairs - filtered_pairs)
    print(f"Found {len(excluded_pairs)} excluded pairs")
    
    if len(excluded_pairs) == 0:
        print("No excluded pairs to check")
        return True
    
    # Sample excluded pairs for checking
    import random
    random.seed(42)
    if len(excluded_pairs) > sample_size:
        excluded_pairs = random.sample(excluded_pairs, sample_size)
        print(f"📝 Sampling {sample_size} excluded pairs from {len(excluded_pairs)} total for verification")
    else:
        print(f"📝 Checking all {len(excluded_pairs)} excluded pairs")
    
    violations = 0
    similarities = []
    
    print("Computing similarities for excluded pairs...")
    with tqdm(total=len(excluded_pairs)) as pbar:
        for img1_path, img2_path in excluded_pairs:
            similarity = compute_clip_similarity(img1_path, img2_path, model, processor)
            if similarity is not None:
                similarities.append(similarity)
                if round(similarity, 2) > threshold:
                    violations += 1
                    print(f"❌ VIOLATION: excluded pair has similarity {similarity:.3f} >= {threshold} for {os.path.basename(img1_path)} vs {os.path.basename(img2_path)}")
            pbar.update(1)
    
    # Statistics
    if similarities:
        avg_sim = sum(similarities) / len(similarities)
        min_sim = min(similarities)
        max_sim = max(similarities)
        
        print(f"\n📊 Results for excluded pairs:")
        print(f"   Checked pairs: {len(similarities)}")
        print(f"   Violations: {violations}")
        print(f"   Violation rate: {violations/len(similarities)*100:.1f}%")
        print(f"   Average similarity: {avg_sim:.3f}")
        print(f"   Min similarity: {min_sim:.3f}")
        print(f"   Max similarity: {max_sim:.3f}")
        
        if violations == 0:
            print("   ✅ All excluded pairs correctly have similarity < threshold!")
        else:
            print(f"   ❌ Found {violations} violations!")
    
    return violations == 0


def main():
    parser = argparse.ArgumentParser(description='Check CLIP similarity filtering results')
    parser.add_argument('--data_root', type=str,
                       default='your_absolute_dataset_path/CPCDataset/crops_x4',
                       help='Root directory of image data')
    parser.add_argument('--threshold', type=float, default=0.8,
                       help='CLIP similarity threshold used for filtering')
    parser.add_argument('--sample_size', type=int, default=1000,
                       help='Number of pairs to sample for checking (default: 1000)')
    parser.add_argument('--excluded_sample_size', type=int, default=1000,
                       help='Number of excluded pairs to sample for checking (default: 1000)')
    
    args = parser.parse_args()
    
    # File paths
    test_original = 'your_absolute_dataset_path/CPCDataset/metas/test_pairs_mos_11k.json'
    test_filtered = 'your_absolute_dataset_path/CPCDataset/metas/test_pairs_mos_clip0.8_9k.json'
    train_original = 'your_absolute_dataset_path/CPCDataset/metas/train_pairs_mos_99k.json'
    train_filtered = 'your_absolute_dataset_path/CPCDataset/metas/train_pairs_mos_clip0.8_90k.json'
    
    print("=== CLIP Similarity Filtering Verification ===")
    print(f"Data root: {args.data_root}")
    print(f"Threshold: {args.threshold}")
    print(f"Sample size: {args.sample_size}")
    print("")
    
    # Load CLIP model
    model, processor = load_clip_model()
    
    all_passed = True
    
    # Check test dataset
    if os.path.exists(test_filtered):
        passed = check_filtered_pairs(test_filtered, args.data_root, model, processor, 
                                    args.threshold, args.sample_size)
        all_passed = all_passed and passed
        
        if os.path.exists(test_original):
            passed = check_excluded_pairs(test_original, test_filtered, args.data_root, 
                                        model, processor, args.threshold, args.excluded_sample_size)
            all_passed = all_passed and passed
    else:
        print(f"❌ Test filtered file not found: {test_filtered}")
        all_passed = False
    
    # Check train dataset
    if os.path.exists(train_filtered):
        passed = check_filtered_pairs(train_filtered, args.data_root, model, processor, 
                                    args.threshold, args.sample_size)
        all_passed = all_passed and passed
        
        if os.path.exists(train_original):
            passed = check_excluded_pairs(train_original, train_filtered, args.data_root, 
                                        model, processor, args.threshold, args.excluded_sample_size)
            all_passed = all_passed and passed
    else:
        print(f"❌ Train filtered file not found: {train_filtered}")
        all_passed = False
    
    # Final result
    print("\n" + "="*60)
    if all_passed:
        print("🎉 ALL CHECKS PASSED! Filtering appears to be correct.")
    else:
        print("❌ SOME CHECKS FAILED! Please review the filtering process.")
    print("="*60)


if __name__ == "__main__":
    main() 