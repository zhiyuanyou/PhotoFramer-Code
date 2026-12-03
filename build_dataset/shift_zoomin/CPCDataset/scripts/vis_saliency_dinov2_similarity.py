#!/usr/bin/env python3
"""
Visualize Image Pairs by Saliency-weighted DINOv2 Similarity Ranges
"""

import os
import json
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import random
from tqdm import tqdm
import argparse
from run06_filter_saliency_dinov2_similarity import SaliencyDINOv2Extractor

def load_pairs_data(json_path):
    """Load pairs data from JSON file"""
    print(f"Loading pairs data from: {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Flatten to list of pairs with metadata
    pairs_list = []
    for image_id, ratios in data.items():
        for ratio, pairs in ratios.items():
            for pair in pairs:
                img1_path, img2_path = pair
                pairs_list.append({
                    'image_id': image_id,
                    'ratio': ratio,
                    'img1_path': img1_path,
                    'img2_path': img2_path,
                })
    
    print(f"Found {len(pairs_list)} pairs total")
    return pairs_list

def compute_similarities(pairs_list, data_root, sample_size=200):
    """Compute saliency-weighted DINOv2 similarities for pairs"""
    print(f"Computing similarities for {min(sample_size, len(pairs_list))} pairs...")
    
    # Sample pairs if too many
    if len(pairs_list) > sample_size:
        pairs_sample = random.sample(pairs_list, sample_size)
        print(f"Sampled {sample_size} pairs from {len(pairs_list)} total")
    else:
        pairs_sample = pairs_list
    
    # Initialize extractor
    extractor = SaliencyDINOv2Extractor()
    
    results = []
    for pair in tqdm(pairs_sample, desc="Computing similarities"):
        img1_full = os.path.join(data_root, pair['img1_path'])
        img2_full = os.path.join(data_root, pair['img2_path'])
        
        # Extract features for both images
        features1, mask1 = extractor.extract_image_features(img1_full)
        features2, mask2 = extractor.extract_image_features(img2_full)
        
        # Compute similarity
        similarity = extractor.compute_similarity(features1, features2)
        
        # Add results
        pair_result = pair.copy()
        pair_result.update({
            'similarity': similarity,
            'img1_full': img1_full,
            'img2_full': img2_full,
            'mask1': mask1,
            'mask2': mask2
        })
        results.append(pair_result)
    
    print(f"Successfully computed {len(results)} similarities")
    return results

def categorize_by_similarity(results):
    """Categorize pairs by similarity ranges"""
    categories = {
        'very_low': {'range': '0.0-0.6', 'pairs': []},
        'low': {'range': '0.6-0.8', 'pairs': []},
        'medium': {'range': '0.8-0.9', 'pairs': []},
        'high': {'range': '0.9-1.0', 'pairs': []}
    }
    
    for result in results:
        sim = result['similarity']
        if sim < 0.6:
            categories['very_low']['pairs'].append(result)
        elif sim < 0.8:
            categories['low']['pairs'].append(result)
        elif sim < 0.9:
            categories['medium']['pairs'].append(result)
        else:
            categories['high']['pairs'].append(result)
    
    # Print statistics
    print(f"\n📊 Similarity Distribution:")
    for cat_name, cat_data in categories.items():
        count = len(cat_data['pairs'])
        percentage = count / len(results) * 100 if results else 0
        print(f"   {cat_data['range']}: {count} pairs ({percentage:.1f}%)")
    
    return categories

def create_pair_visualization(pair_result, output_path):
    """Create visualization for a single pair"""
    img1 = Image.open(pair_result['img1_full']).convert('RGB')
    img2 = Image.open(pair_result['img2_full']).convert('RGB')
    
    # Convert masks to PIL images
    mask1 = Image.fromarray((pair_result['mask1'] * 255).astype(np.uint8))
    mask2 = Image.fromarray((pair_result['mask2'] * 255).astype(np.uint8))
    
    # Resize for consistent display
    display_size = (200, 200)
    img1_resized = img1.resize(display_size)
    img2_resized = img2.resize(display_size)
    mask1_resized = mask1.resize(display_size)
    mask2_resized = mask2.resize(display_size)
    
    # Create 4-panel visualization
    panel_width = display_size[0]
    panel_height = display_size[1]
    comparison_width = panel_width * 4 + 30  # 4 panels + gaps
    comparison_height = panel_height + 80    # space for info
    
    comparison = Image.new('RGB', (comparison_width, comparison_height), 'white')
    
    # Paste images
    comparison.paste(img1_resized, (0, 60))
    comparison.paste(mask1_resized, (panel_width + 10, 60))
    comparison.paste(img2_resized, (panel_width * 2 + 20, 60))
    comparison.paste(mask2_resized, (panel_width * 3 + 30, 60))
    
    # Add text info
    draw = ImageDraw.Draw(comparison)
    font = ImageFont.load_default()
    
    # Title with similarity score
    sim = pair_result['similarity']
    title = f"Similarity: {sim:.3f}"
    draw.text((10, 10), title, fill='black', font=font)
    
    # Labels
    labels = ['Image 1', 'Mask 1', 'Image 2', 'Mask 2']
    for i, label in enumerate(labels):
        x = i * (panel_width + 10) + 10
        draw.text((x, 40), label, fill='black', font=font)
    
    # Save
    comparison.save(output_path)
    return output_path

def visualize_categories(categories, output_dir):
    """Create visualizations for each similarity category"""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n📁 Creating visualizations...")
    
    for cat_name, cat_data in categories.items():
        pairs = cat_data['pairs']
        if not pairs:
            print(f"   No pairs in category {cat_data['range']}")
            continue
        
        # Create category directory
        cat_dir = os.path.join(output_dir, f"{cat_name}_{cat_data['range'].replace('-', '_').replace('.', '')}")
        os.makedirs(cat_dir, exist_ok=True)
        
        # Sample pairs for visualization
        sample_pairs = pairs
        
        print(f"   {cat_data['range']}: Creating {len(sample_pairs)} visualizations")
        
        for i, pair_result in enumerate(sample_pairs):
            output_path = os.path.join(cat_dir, f"pair_{i+1}_sim{pair_result['similarity']:.3f}.png")
            create_pair_visualization(pair_result, output_path)
        
        # Create category summary
        similarities = [p['similarity'] for p in pairs]
        summary_path = os.path.join(cat_dir, "summary.txt")
        with open(summary_path, 'w') as f:
            f.write(f"Similarity Range: {cat_data['range']}\n")
            f.write(f"Total pairs: {len(pairs)}\n")
            f.write(f"Mean similarity: {np.mean(similarities):.3f}\n")
            f.write(f"Std similarity: {np.std(similarities):.3f}\n")
            f.write(f"Min similarity: {np.min(similarities):.3f}\n")
            f.write(f"Max similarity: {np.max(similarities):.3f}\n")
    
    print(f"✅ Visualizations saved to: {output_dir}")

def create_overall_summary(categories, results, output_dir):
    """Create overall summary visualization"""
    # Collect all similarities
    all_similarities = [r['similarity'] for r in results]
    
    # Create histogram data
    bins = np.linspace(0, 1, 21)  # 20 bins
    hist, _ = np.histogram(all_similarities, bins=bins)
    
    # Create simple text summary
    summary_path = os.path.join(output_dir, "overall_summary.txt")
    with open(summary_path, 'w') as f:
        f.write("=== Saliency-weighted DINOv2 Similarity Analysis ===\n\n")
        f.write(f"Total pairs analyzed: {len(results)}\n")
        f.write(f"Mean similarity: {np.mean(all_similarities):.3f}\n")
        f.write(f"Std similarity: {np.std(all_similarities):.3f}\n")
        f.write(f"Min similarity: {np.min(all_similarities):.3f}\n")
        f.write(f"Max similarity: {np.max(all_similarities):.3f}\n\n")
        
        f.write("Distribution by ranges:\n")
        for cat_name, cat_data in categories.items():
            count = len(cat_data['pairs'])
            percentage = count / len(results) * 100 if results else 0
            f.write(f"  {cat_data['range']}: {count} pairs ({percentage:.1f}%)\n")
        
        f.write(f"\nHistogram (20 bins):\n")
        for i, count in enumerate(hist):
            bin_start = bins[i]
            bin_end = bins[i+1]
            f.write(f"  [{bin_start:.2f}-{bin_end:.2f}): {count} pairs\n")
    
    print(f"📊 Summary saved to: {summary_path}")

def main():
    parser = argparse.ArgumentParser(description='Visualize pairs by similarity ranges')
    parser.add_argument('--json_path', type=str,
                       default='your_absolute_dataset_path/CPCDataset/metas/test_pairs_mos_clip0.8_9k.json',
                       help='Path to pairs JSON file')
    parser.add_argument('--data_root', type=str,
                       default='your_absolute_dataset_path/CPCDataset/crops_x4',
                       help='Root directory for image data')
    parser.add_argument('--output_dir', type=str,
                       default='/mnt/localssd/tests/test_saliency_dinov2_diff/similarity_visualization',
                       help='Output directory for visualizations')
    parser.add_argument('--sample_size', type=int, default=1000,
                       help='Number of pairs to sample for analysis')

    args = parser.parse_args()
    
    print("=== Saliency-weighted DINOv2 Similarity Visualization ===")
    print(f"JSON file: {args.json_path}")
    print(f"Data root: {args.data_root}")
    print(f"Output dir: {args.output_dir}")
    print(f"Sample size: {args.sample_size}")
    print("")
    
    # Set random seed for reproducibility
    random.seed(42)
    np.random.seed(42)
    
    # Load pairs data
    pairs_list = load_pairs_data(args.json_path)
    
    # Compute similarities
    results = compute_similarities(pairs_list, args.data_root, args.sample_size)

    # Categorize by similarity
    categories = categorize_by_similarity(results)
    
    # Create visualizations
    visualize_categories(categories, args.output_dir)
    
    # Create overall summary
    create_overall_summary(categories, results, args.output_dir)
    
    print(f"\n🎉 Analysis complete!")
    print(f"📁 Results saved to: {args.output_dir}")

if __name__ == "__main__":
    main() 