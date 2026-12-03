#!/usr/bin/env python3
"""
Visualize FLMS crops by drawing bounding boxes on images
"""

import json
import os
import random
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import numpy as np


def load_crops_data():
    """Load the crops data from JSON file"""
    crops_file = "your_absolute_dataset_path/FLMS/metas/flms_crops.json"
    
    with open(crops_file, 'r') as f:
        crops_data = json.load(f)
    
    print(f"✅ Loaded crops for {len(crops_data)} images")
    return crops_data


def find_available_images(crops_data):
    """Find images that exist in the images directory"""
    images_dir = "your_absolute_dataset_path/FLMS/images"
    available_images = []
    
    for img_name in crops_data.keys():
        img_path = os.path.join(images_dir, img_name)
        if os.path.exists(img_path):
            available_images.append(img_name)
    
    print(f"📁 Found {len(available_images)} available images")
    return available_images


def visualize_single_image(img_name, crops, images_dir, output_dir):
    """Visualize crops for a single image"""
    
    # Load image
    img_path = os.path.join(images_dir, img_name)
    try:
        image = Image.open(img_path)
        if image.mode != 'RGB':
            image = image.convert('RGB')
    except Exception as e:
        print(f"❌ Error loading {img_name}: {e}")
        return False
    
    # Create figure
    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(image)
    ax.set_title(f"FLMS Crops: {img_name}\n{len(crops)} crops", fontsize=14, fontweight='bold')
    
    # Define colors for different crops
    colors = plt.cm.tab10(np.linspace(0, 1, len(crops)))
    
    # Draw each crop
    for i, crop in enumerate(crops):
        x1, y1, x2, y2 = crop  # x1, y1, x2, y2 format
        
        # Create rectangle patch
        rect = patches.Rectangle(
            (x1, y1), 
            x2 - x1, 
            y2 - y1,
            linewidth=2, 
            edgecolor=colors[i], 
            facecolor='none',
            alpha=0.8
        )
        ax.add_patch(rect)
        
        # Add crop number label
        ax.text(x1 + 5, y1 + 15, f'{i+1}', 
                color=colors[i], fontsize=10, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.2", facecolor='white', alpha=0.8))
    
    # Remove axes
    ax.set_xticks([])
    ax.set_yticks([])
    
    # Save figure
    output_path = os.path.join(output_dir, f"{img_name}_crops.png")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved: {output_path}")
    return True


def visualize_crops_grid(img_names, crops_data, images_dir, output_dir, max_images=9):
    """Visualize multiple images with their crops in a grid"""
    
    # Limit number of images
    img_names = img_names[:max_images]
    
    # Calculate grid size
    n_imgs = len(img_names)
    cols = 3
    rows = (n_imgs + cols - 1) // cols
    
    fig, axes = plt.subplots(rows, cols, figsize=(15, 5*rows))
    if rows == 1:
        axes = axes.reshape(1, -1)
    elif cols == 1:
        axes = axes.reshape(-1, 1)
    
    fig.suptitle(f"FLMS Dataset: Crop Visualization ({n_imgs} images)", fontsize=16, fontweight='bold')
    
    for idx, img_name in enumerate(img_names):
        row = idx // cols
        col = idx % cols
        ax = axes[row, col]
        
        # Load and display image
        img_path = os.path.join(images_dir, img_name)
        try:
            image = Image.open(img_path)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            ax.imshow(image)
            crops = crops_data[img_name]
            
            # Draw crops with different colors
            colors = plt.cm.Set3(np.linspace(0, 1, len(crops)))
            
            for i, crop in enumerate(crops):
                x1, y1, x2, y2 = crop  # x1, y1, x2, y2 format
                rect = patches.Rectangle(
                    (x1, y1), 
                    x2 - x1, 
                    y2 - y1,
                    linewidth=1.5, 
                    edgecolor=colors[i], 
                    facecolor='none',
                    alpha=0.7
                )
                ax.add_patch(rect)
            
            ax.set_title(f"{img_name[:20]}...\n{len(crops)} crops", fontsize=10)
            
        except Exception as e:
            ax.text(0.5, 0.5, f"Error loading\n{img_name}", 
                   ha='center', va='center', transform=ax.transAxes)
            ax.set_title(f"Error: {img_name[:20]}...", fontsize=10)
        
        ax.set_xticks([])
        ax.set_yticks([])
    
    # Hide unused subplots
    for idx in range(n_imgs, rows * cols):
        row = idx // cols
        col = idx % cols
        axes[row, col].axis('off')
    
    # Save grid
    grid_output = os.path.join(output_dir, "flms_crops_grid.png")
    plt.tight_layout()
    plt.savefig(grid_output, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved grid: {grid_output}")


def visualize_crop_statistics(crops_data, output_dir):
    """Visualize statistics about crop distributions"""
    
    # Collect statistics
    crop_counts = []
    areas = []
    aspect_ratios = []
    
    for img_name, crops in crops_data.items():
        crop_counts.append(len(crops))
        
        for crop in crops:
            x1, y1, x2, y2 = crop  # x1, y1, x2, y2 format
            width = x2 - x1
            height = y2 - y1
            area = height * width
            aspect_ratio = width / height if height > 0 else 1.0
            
            areas.append(area)
            aspect_ratios.append(aspect_ratio)
    
    # Create statistics plot
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("FLMS Dataset: Crop Statistics", fontsize=16, fontweight='bold')
    
    # Plot 1: Number of crops per image
    axes[0, 0].hist(crop_counts, bins=range(min(crop_counts), max(crop_counts)+2), 
                    alpha=0.7, color='skyblue', edgecolor='black')
    axes[0, 0].set_title("Crops per Image")
    axes[0, 0].set_xlabel("Number of Crops")
    axes[0, 0].set_ylabel("Number of Images")
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Crop areas
    axes[0, 1].hist(areas, bins=50, alpha=0.7, color='lightgreen', edgecolor='black')
    axes[0, 1].set_title("Crop Areas Distribution")
    axes[0, 1].set_xlabel("Area (pixels)")
    axes[0, 1].set_ylabel("Number of Crops")
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Aspect ratios
    axes[1, 0].hist(aspect_ratios, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
    axes[1, 0].set_title("Aspect Ratios Distribution")
    axes[1, 0].set_xlabel("Aspect Ratio (width/height)")
    axes[1, 0].set_ylabel("Number of Crops")
    axes[1, 0].axvline(x=1.0, color='red', linestyle='--', label='Square (1:1)')
    axes[1, 0].axvline(x=1.618, color='gold', linestyle='--', label='Golden Ratio')
    axes[1, 0].legend()
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Summary statistics
    axes[1, 1].axis('off')
    stats_text = f"""
    Dataset Summary:
    
    • Total Images: {len(crops_data)}
    • Total Crops: {sum(crop_counts)}
    • Avg Crops/Image: {np.mean(crop_counts):.1f}
    
    • Avg Crop Area: {np.mean(areas):,.0f} px
    • Avg Aspect Ratio: {np.mean(aspect_ratios):.2f}
    
    • Min Crops/Image: {min(crop_counts)}
    • Max Crops/Image: {max(crop_counts)}
    """
    axes[1, 1].text(0.1, 0.9, stats_text, transform=axes[1, 1].transAxes, 
                    fontsize=12, verticalalignment='top',
                    bbox=dict(boxstyle="round,pad=0.5", facecolor='lightblue', alpha=0.8))
    
    # Save statistics
    stats_output = os.path.join(output_dir, "flms_crop_statistics.png")
    plt.tight_layout()
    plt.savefig(stats_output, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Saved statistics: {stats_output}")


def main():
    """Main visualization function"""
    print("🎨 FLMS Crops Visualization")
    print("="*50)
    
    # Setup
    images_dir = "your_absolute_dataset_path/FLMS/images"
    output_dir = "your_absolute_dataset_path/FLMS/visualizations"
    os.makedirs(output_dir, exist_ok=True)
    
    # Load data
    crops_data = load_crops_data()
    available_images = find_available_images(crops_data)
    
    if not available_images:
        print("❌ No images found for visualization")
        return
    
    # Generate visualizations
    print(f"\n📊 Generating statistics...")
    visualize_crop_statistics(crops_data, output_dir)
    
    print(f"\n🖼️ Creating grid visualization...")
    sample_images = random.sample(available_images, min(9, len(available_images)))
    visualize_crops_grid(sample_images, crops_data, images_dir, output_dir)
    
    print(f"\n🎯 Creating detailed visualizations for sample images...")
    # Create detailed views for first few images
    for i, img_name in enumerate(sample_images[:3]):
        visualize_single_image(img_name, crops_data[img_name], images_dir, output_dir)
    
    print(f"\n🎉 Visualization complete!")
    print(f"   Output directory: {output_dir}")
    print(f"   Files generated:")
    print(f"     - flms_crop_statistics.png")
    print(f"     - flms_crops_grid.png")
    print(f"     - Individual crop visualizations")


if __name__ == "__main__":
    main() 