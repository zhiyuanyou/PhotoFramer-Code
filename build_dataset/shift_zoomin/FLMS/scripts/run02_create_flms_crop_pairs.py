#!/usr/bin/env python3
"""
Process FLMS crops to create zoom-in pairs
For each crop, calculate the largest box with same aspect ratio that:
1. Touches image edges and contains the small crop
2. Is as centered as possible
Then filter by area ratio (keep < 0.5, remove >= 0.5)
"""

import json
import os
import random
from PIL import Image


def calculate_large_box(small_box, img_width, img_height):
    """
    Calculate the largest box with same aspect ratio as small_box that:
    - Touches image edges
    - Contains the small_box  
    - Is as centered as possible
    
    Args:
        small_box: [x1, y1, x2, y2] (standard format)
        img_width: Image width
        img_height: Image height
        
    Returns:
        Large box in x1 y1 x2 y2 format [x1, y1, x2, y2]
    """
    x1, y1, x2, y2 = small_box
    box_w = x2 - x1
    box_h = y2 - y1
    
    # Calculate aspect ratio (height/width)
    box_ratio = box_h / box_w
    
    # Calculate large box dimensions: choose max size that fits in image
    if img_height / box_ratio <= img_width:
        # Height fills the image
        w_large = img_height / box_ratio
        h_large = img_height
    else:
        # Width fills the image  
        w_large = img_width
        h_large = img_width * box_ratio
    
    # Position large box centered in image initially
    w_start_large = (img_width - w_large) / 2
    h_start_large = (img_height - h_large) / 2
    
    # Adjust position to ensure it contains the small box
    if x1 < w_start_large:
        w_start_large = x1
    elif x2 > w_start_large + w_large:
        w_start_large = x2 - w_large
        
    if y1 < h_start_large:
        h_start_large = y1
    elif y2 > h_start_large + h_large:
        h_start_large = y2 - h_large
    
    # Ensure within image bounds
    w_start_large = max(0, min(w_start_large, img_width - w_large))
    h_start_large = max(0, min(h_start_large, img_height - h_large))
    
    w_end_large = w_start_large + w_large
    h_end_large = h_start_large + h_large
    
    # Return in x1 y1 x2 y2 format (w_min, h_min, w_max, h_max)
    return [int(w_start_large), int(h_start_large), int(w_end_large), int(h_end_large)]


def calculate_area_ratio(small_box, large_box):
    """
    Calculate area ratio between small and large box
    
    Args:
        small_box: [x1, y1, x2, y2] (standard format)
        large_box: [x1, y1, x2, y2] (standard format)
        
    Returns:
        Ratio of small_area / large_area
    """
    # Both boxes are in x1 y1 x2 y2 format [x1, y1, x2, y2]
    small_w = small_box[2] - small_box[0]
    small_h = small_box[3] - small_box[1]
    small_area = small_h * small_w
    
    large_w = large_box[2] - large_box[0]
    large_h = large_box[3] - large_box[1]
    large_area = large_h * large_w
    
    return small_area / large_area


def get_image_size(img_name, images_dir):
    """Get image dimensions"""
    img_path = os.path.join(images_dir, img_name)
    with Image.open(img_path) as img:
        return [img.height, img.width]  # (height, width)


def process_flms_crops(input_json_path, images_dir, output_json_path, threshold=0.5):
    """
    Process FLMS crops to create zoom-in pairs
    
    Args:
        input_json_path: Path to flms_crops.json
        images_dir: Directory containing images
        output_json_path: Output path for filtered pairs
        threshold: Area ratio threshold (keep < threshold)
    """
    
    print("🚀 Processing FLMS crops to create zoom-in pairs")
    print("="*60)
    
    # Load input data
    print(f"📁 Loading data from: {input_json_path}")
    with open(input_json_path, 'r') as f:
        crops_data = json.load(f)
    
    print(f"✅ Loaded {len(crops_data)} images")
    
    # Process each image
    output_data = {}
    analysis_data = {}  # For visualization
    total_crops = 0
    kept_pairs = 0
    processed_images = 0
    
    print(f"\n🔄 Processing crops (keeping ratio < {threshold:.1%})...")
    
    for img_name, crops in crops_data.items():
        total_crops += len(crops)
        
        # Get image dimensions
        img_height, img_width = get_image_size(img_name, images_dir)
        
        # Process each crop in this image
        pairs = []
        rejected_pairs = []  # For visualization
        
        for crop in crops:
            # crop is already in x1 y1 x2 y2 format from the updated gen_flms_crops.py
            # Calculate corresponding large box
            large_box = calculate_large_box(crop, img_width, img_height)
            
            if crop[2] > img_width or crop[3] > img_height:
                print("=" * 100)
                print(f"Invalid crop: {crop}, {img_width}, {img_height}")
                continue

            # Calculate area ratio
            ratio = calculate_area_ratio(crop, large_box)
            
            # Keep if ratio is below threshold
            if ratio < threshold:
                pairs.append({
                    "large_box": large_box,
                    "small_box": crop,  # crop is already in x1,y1,x2,y2 format
                    "ratio": round(ratio, 4)
                })
                kept_pairs += 1
            else:
                rejected_pairs.append({
                    "large_box": large_box,
                    "small_box": crop,  # crop is already in x1,y1,x2,y2 format
                    "ratio": round(ratio, 4)
                })
        
        # Save image if it has any valid pairs
        if pairs:
            output_data[img_name] = {
                "pairs": pairs,
                "image_size": [img_height, img_width],
                "original_crops": len(crops),
                "kept_pairs": len(pairs)
            }
            processed_images += 1
        
        # Save analysis data for visualization
        if pairs or rejected_pairs:
            analysis_data[img_name] = {
                "kept": pairs,
                "rejected": rejected_pairs,
                "image_size": [img_height, img_width],
                "original_crops": len(crops),
                "kept_pairs": len(pairs)
            }
        
        # Print progress
        if processed_images % 50 == 0:
            print(f"  Processed {processed_images} images...")
    
    # Save output
    print(f"\n💾 Saving results to: {output_json_path}")
    with open(output_json_path, 'w') as f:
        json.dump(output_data, f, indent=2)
    
    # Print statistics
    print(f"\n📊 Processing Statistics:")
    print(f"   Input images: {len(crops_data)}")
    print(f"   Processed images: {processed_images}")
    print(f"   Total input crops: {total_crops}")
    print(f"   Kept pairs: {kept_pairs}")
    print(f"   Filtered out: {total_crops - kept_pairs}")
    print(f"   Keep ratio: {kept_pairs / total_crops:.1%}")
    print(f"   Avg pairs per image: {kept_pairs / processed_images:.1f}")
    
    return output_data, analysis_data


def visualize_filtering_results(analysis_data, images_dir, vis_output_dir, num_samples=8):
    """Visualize filtering results: save each pair as separate image"""
    
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import numpy as np
    from io import BytesIO
    
    os.makedirs(vis_output_dir, exist_ok=True)
    
    print(f"\n🎨 Creating filtering results visualization")
    print(f"   Target samples: {num_samples} kept + {num_samples} rejected")
    
    kept_count = 0
    rejected_count = 0
    
    # Get list of images and shuffle for random sampling
    image_list = list(analysis_data.keys())
    random.shuffle(image_list)
    
    for image_name in image_list:
        if kept_count >= num_samples and rejected_count >= num_samples:
            break
            
        data = analysis_data[image_name]
        kept_pairs = data['kept']
        rejected_pairs = data['rejected']
        
        # Load image
        image_path = os.path.join(images_dir, image_name)
        image = Image.open(image_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image_array = np.array(image)
        
        # Save kept pairs
        for i, pair_info in enumerate(kept_pairs):
            if kept_count >= num_samples:
                break
                
            large_box = pair_info['large_box']
            small_box = pair_info['small_box'] 
            ratio = pair_info['ratio']
            
            # Create visualization
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            ax.imshow(image_array)
            ax.set_title(f'✅ KEPT Pair\n{image_name} - Area Ratio: {ratio:.1%}', 
                        fontsize=14, fontweight='bold', color='green')
            ax.axis('off')
            
            # Draw large box (dashed green) - x1 y1 x2 y2 format
            x1_large, y1_large, x2_large, y2_large = large_box
            large_rect = patches.Rectangle((x1_large, y1_large), 
                                         x2_large - x1_large, y2_large - y1_large,
                                         linewidth=3, edgecolor='green', linestyle='--',
                                         facecolor='none', alpha=0.8)
            ax.add_patch(large_rect)
            
            # Draw small box (solid green) - x1 y1 x2 y2 format
            x1_small, y1_small, x2_small, y2_small = small_box
            small_rect = patches.Rectangle((x1_small, y1_small), 
                                         x2_small - x1_small, y2_small - y1_small,
                                         linewidth=4, edgecolor='green', 
                                         facecolor='none', alpha=1.0)
            ax.add_patch(small_rect)
            
            # Add labels
            ax.text(x1_small, y1_small-10, f'✓ KEPT {ratio:.1%}', 
                   color='green', fontsize=12, weight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
            
            # Add box info
            large_area = (y2_large - y1_large) * (x2_large - x1_large)
            small_area = (y2_small - y1_small) * (x2_small - x1_small)
            ax.text(x1_large, y2_large+5, 
                   f'Large: {x2_large-x1_large}×{y2_large-y1_large} ({large_area:,} px)', 
                   color='green', fontsize=10,
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgreen", alpha=0.7))
            ax.text(x1_small, y2_small+5, 
                   f'Small: {x2_small-x1_small}×{y2_small-y1_small} ({small_area:,} px)', 
                   color='green', fontsize=10,
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="lightgreen", alpha=0.7))
            
            plt.tight_layout()
            
            # Save as JPG
            output_filename = f'kept_{kept_count+1:02d}_{os.path.splitext(image_name)[0]}_pair{i+1}.jpg'
            output_path = os.path.join(vis_output_dir, output_filename)
            
            buffer = BytesIO()
            plt.savefig(buffer, dpi=200, bbox_inches='tight', facecolor='white', format='png')
            buffer.seek(0)
            
            pil_image = Image.open(buffer)
            pil_image = pil_image.convert('RGB')
            pil_image.save(output_path, 'JPEG', quality=95, optimize=True)
            
            buffer.close()
            plt.close()
            
            kept_count += 1
            print(f"  ✓ KEPT [{kept_count:02d}/{num_samples}] {output_filename}")
        
        # Save rejected pairs
        for i, pair_info in enumerate(rejected_pairs):
            if rejected_count >= num_samples:
                break
                
            large_box = pair_info['large_box']
            small_box = pair_info['small_box']
            ratio = pair_info['ratio']
            
            # Create visualization
            fig, ax = plt.subplots(1, 1, figsize=(12, 8))
            ax.imshow(image_array)
            ax.set_title(f'❌ REJECTED Pair\n{image_name} - Area Ratio: {ratio:.1%}', 
                        fontsize=14, fontweight='bold', color='red')
            ax.axis('off')
            
            # Draw large box (dashed red) - x1 y1 x2 y2 format
            x1_large, y1_large, x2_large, y2_large = large_box
            large_rect = patches.Rectangle((x1_large, y1_large), 
                                         x2_large - x1_large, y2_large - y1_large,
                                         linewidth=3, edgecolor='red', linestyle='--',
                                         facecolor='none', alpha=0.8)
            ax.add_patch(large_rect)
            
            # Draw small box (solid red) - x1 y1 x2 y2 format
            x1_small, y1_small, x2_small, y2_small = small_box
            small_rect = patches.Rectangle((x1_small, y1_small), 
                                         x2_small - x1_small, y2_small - y1_small,
                                         linewidth=4, edgecolor='red', 
                                         facecolor='none', alpha=1.0)
            ax.add_patch(small_rect)
            
            # Add labels
            ax.text(x1_small, y1_small-10, f'✗ REJECTED {ratio:.1%}', 
                   color='red', fontsize=12, weight='bold',
                   bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9))
            
            # Add box info
            large_area = (y2_large - y1_large) * (x2_large - x1_large)
            small_area = (y2_small - y1_small) * (x2_small - x1_small)
            ax.text(x1_large, y2_large+5, 
                   f'Large: {x2_large-x1_large}×{y2_large-y1_large} ({large_area:,} px)', 
                   color='red', fontsize=10,
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="lightcoral", alpha=0.7))
            ax.text(x1_small, y2_small+5, 
                   f'Small: {x2_small-x1_small}×{y2_small-y1_small} ({small_area:,} px)', 
                   color='red', fontsize=10,
                   bbox=dict(boxstyle="round,pad=0.2", facecolor="lightcoral", alpha=0.7))
            
            plt.tight_layout()
            
            # Save as JPG
            output_filename = f'rejected_{rejected_count+1:02d}_{os.path.splitext(image_name)[0]}_pair{i+1}.jpg'
            output_path = os.path.join(vis_output_dir, output_filename)
            
            buffer = BytesIO()
            plt.savefig(buffer, dpi=200, bbox_inches='tight', facecolor='white', format='png')
            buffer.seek(0)
            
            pil_image = Image.open(buffer)
            pil_image = pil_image.convert('RGB')
            pil_image.save(output_path, 'JPEG', quality=95, optimize=True)
            
            buffer.close()
            plt.close()
            
            rejected_count += 1
            print(f"  ✗ REJECTED [{rejected_count:02d}/{num_samples}] {output_filename}")
    
    print(f"\n✅ Visualization complete!")
    print(f"   Kept examples: {kept_count}")
    print(f"   Rejected examples: {rejected_count}")


def main():
    """Main processing function"""
    
    # File paths
    input_json = "your_absolute_dataset_path/FLMS/metas/flms_crops.json"
    images_dir = "your_absolute_dataset_path/FLMS/images"
    output_json = "your_absolute_dataset_path/FLMS/metas/flms_zoom_pairs.json"
    vis_output_dir = "your_absolute_dataset_path/FLMS/filtering_visualization"
    
    # Check input files
    if not os.path.exists(input_json):
        print(f"❌ Input file not found: {input_json}")
        return
        
    if not os.path.exists(images_dir):
        print(f"❌ Images directory not found: {images_dir}")
        return
    
    # Create output directories
    os.makedirs(os.path.dirname(output_json), exist_ok=True)
    os.makedirs(vis_output_dir, exist_ok=True)
    
    # Process crops
    processed_data, analysis_data = process_flms_crops(
        input_json_path=input_json,
        images_dir=images_dir, 
        output_json_path=output_json,
        threshold=0.5
    )
        
    # Create visualizations
    print(f"\n🎨 Creating visualizations...")
    visualize_filtering_results(
        analysis_data=analysis_data,
        images_dir=images_dir,
        vis_output_dir=vis_output_dir,
        num_samples=10  # Create 10 kept + 10 rejected examples
    )
    
    print(f"\n🎉 Processing complete!")
    print(f"   Detailed format: {output_json}")
    print(f"   Visualizations: {vis_output_dir}")


if __name__ == "__main__":
    main() 