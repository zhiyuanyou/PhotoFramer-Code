import os
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import Counter
import argparse


def load_boxes_and_ratios(input_dir):
    """Load all boxes and calculate their ratios"""
    all_ratios = []
    all_boxes = []
    file_info = []
    
    print(f"Loading boxes from: {input_dir}")
    
    for fname in sorted(os.listdir(input_dir)):
        if not fname.endswith('.txt') or fname.startswith('._'):
            continue
            
        fpath = os.path.join(input_dir, fname)
        
        try:
            with open(fpath, 'r', encoding='utf-8') as f:
                raw = f.read()
            data = json.loads(json.loads(raw))
            bboxes = data['bboxes']  # x1, y1, x2, y2 format
            
            # Calculate ratios for this file
            file_ratios = []
            for box in bboxes:
                x1, y1, x2, y2 = box
                width = x2 - x1
                height = y2 - y1
                
                if height > 0:  # Avoid division by zero
                    ratio = width / height
                    all_ratios.append(ratio)
                    all_boxes.append(box)
                    file_ratios.append(ratio)
                else:
                    print(f"[Warning] Invalid box in {fname}: {box}")
            
            file_info.append({
                'filename': fname.replace('.txt', ''),
                'num_boxes': len(file_ratios),
                'ratios': file_ratios,
                'mean_ratio': np.mean(file_ratios) if file_ratios else 0,
                'std_ratio': np.std(file_ratios) if file_ratios else 0
            })
            
        except Exception as e:
            print(f"[Error] {fname}: {e}")
    
    return np.array(all_ratios), all_boxes, file_info


def analyze_ratios(ratios):
    """Analyze ratio distribution and categorize"""
    
    print(f"\nRatio Analysis ({len(ratios)} boxes):")
    print("-" * 50)
    
    # Basic statistics
    stats = {
        'count': len(ratios),
        'mean': np.mean(ratios),
        'std': np.std(ratios),
        'min': np.min(ratios),
        'max': np.max(ratios),
        'median': np.median(ratios),
        'q25': np.percentile(ratios, 25),
        'q75': np.percentile(ratios, 75)
    }
    
    print(f"Basic Statistics:")
    print(f"  Count:    {stats['count']:,}")
    print(f"  Mean:     {stats['mean']:.3f}")
    print(f"  Std:      {stats['std']:.3f}")
    print(f"  Min:      {stats['min']:.3f}")
    print(f"  Max:      {stats['max']:.3f}")
    print(f"  Median:   {stats['median']:.3f}")
    print(f"  Q25:      {stats['q25']:.3f}")
    print(f"  Q75:      {stats['q75']:.3f}")
    
    # Common aspect ratios
    def categorize_ratio(ratio):
        """Categorize ratio into common aspect ratios"""
        common_ratios = {
            '1:1': (1.0, 0.05),      # Square
            '4:3': (4/3, 0.05),      # 1.333
            '3:2': (3/2, 0.05),      # 1.5
            '16:9': (16/9, 0.05),    # 1.778
            '16:10': (16/10, 0.05),  # 1.6
            '2:1': (2.0, 0.05),      # 2.0
            '3:1': (3.0, 0.1),       # 3.0
            '1:2': (0.5, 0.05),      # 0.5 (portrait)
            '2:3': (2/3, 0.05),      # 0.667 (portrait)
            '3:4': (3/4, 0.05),      # 0.75 (portrait)
            '9:16': (9/16, 0.05),    # 0.5625 (portrait)
        }
        
        for name, (target, tolerance) in common_ratios.items():
            if abs(ratio - target) <= tolerance:
                return name
        
        # Categorize by range
        if ratio < 0.5:
            return 'Very Tall (< 1:2)'
        elif ratio < 0.8:
            return 'Tall (1:2 to 4:5)'
        elif ratio < 1.2:
            return 'Nearly Square (4:5 to 5:4)'
        elif ratio < 2.0:
            return 'Wide (5:4 to 2:1)'
        elif ratio < 3.0:
            return 'Very Wide (2:1 to 3:1)'
        else:
            return 'Extremely Wide (> 3:1)'
    
    # Categorize all ratios
    categories = [categorize_ratio(r) for r in ratios]
    category_counts = Counter(categories)
    
    print(f"\nAspect Ratio Categories:")
    print("-" * 50)
    for category, count in category_counts.most_common():
        percentage = count / len(ratios) * 100
        print(f"  {category:<20} {count:5d} ({percentage:5.1f}%)")
    
    return stats, category_counts


def plot_ratio_distribution(ratios, save_path=None):
    """Create ratio distribution plots"""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Histogram of all ratios
    ax1.hist(ratios, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.set_xlabel('Width/Height Ratio')
    ax1.set_ylabel('Count')
    ax1.set_title('Distribution of Box Aspect Ratios')
    ax1.grid(True, alpha=0.3)
    
    # Add vertical lines for common ratios
    common_ratios = [1.0, 4/3, 3/2, 16/9, 2.0]
    labels = ['1:1', '4:3', '3:2', '16:9', '2:1']
    for ratio, label in zip(common_ratios, labels):
        ax1.axvline(ratio, color='red', linestyle='--', alpha=0.7)
        ax1.text(ratio, ax1.get_ylim()[1]*0.9, label, rotation=90, ha='right')
    
    # 2. Log-scale histogram for better view of extremes
    ax2.hist(ratios, bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
    ax2.set_xlabel('Width/Height Ratio')
    ax2.set_ylabel('Count (log scale)')
    ax2.set_title('Distribution (Log Scale)')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    
    # 3. Box plot
    ax3.boxplot(ratios, vert=True)
    ax3.set_ylabel('Width/Height Ratio')
    ax3.set_title('Box Plot of Aspect Ratios')
    ax3.grid(True, alpha=0.3)
    
    # 4. Cumulative distribution
    sorted_ratios = np.sort(ratios)
    cumulative = np.arange(1, len(sorted_ratios) + 1) / len(sorted_ratios)
    ax4.plot(sorted_ratios, cumulative, linewidth=2, color='green')
    ax4.set_xlabel('Width/Height Ratio')
    ax4.set_ylabel('Cumulative Probability')
    ax4.set_title('Cumulative Distribution')
    ax4.grid(True, alpha=0.3)
    
    # Add percentile lines
    percentiles = [0.25, 0.5, 0.75]
    for p in percentiles:
        ratio_val = np.percentile(ratios, p*100)
        ax4.axvline(ratio_val, color='red', linestyle='--', alpha=0.7)
        ax4.text(ratio_val, p, f'P{int(p*100)}', rotation=90, ha='right')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def export_ratio_data(ratios, boxes, file_info, output_path):
    """Export detailed ratio data to JSON"""
    
    # Prepare export data
    export_data = {
        'summary': {
            'total_boxes': len(ratios),
            'total_files': len(file_info),
            'mean_ratio': float(np.mean(ratios)),
            'std_ratio': float(np.std(ratios)),
            'min_ratio': float(np.min(ratios)),
            'max_ratio': float(np.max(ratios)),
            'median_ratio': float(np.median(ratios))
        },
        'ratios': ratios.tolist(),
        'boxes': boxes,
        'file_info': file_info
    }
    
    with open(output_path, 'w') as f:
        json.dump(export_data, f, indent=2)
    
    print(f"Detailed ratio data exported to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='Analyze aspect ratios of bounding boxes')
    parser.add_argument('--input_dir', default='../CollectedAnnotationsRaw',
                       help='Input directory containing annotation files')
    parser.add_argument('--save_plot', default='ratio_distribution.png',
                       help='Path to save distribution plot')
    parser.add_argument('--export_data', default='ratio_data.json',
                       help='Path to export detailed ratio data')
    parser.add_argument('--no_plot', action='store_true',
                       help='Skip plotting (useful for headless environments)')
    
    args = parser.parse_args()
    
    # Load data
    ratios, boxes, file_info = load_boxes_and_ratios(args.input_dir)
    
    if len(ratios) == 0:
        print("No valid boxes found!")
        return
    
    # Analyze ratios
    stats, category_counts = analyze_ratios(ratios)
    
    # Create plots
    if not args.no_plot:
        save_path = args.save_plot if args.save_plot != 'None' else None
        plot_ratio_distribution(ratios, save_path)
    
    # Export detailed data
    if args.export_data:
        export_ratio_data(ratios, boxes, file_info, args.export_data)
    
    # Additional statistics
    print(f"\nAdditional Statistics:")
    print(f"  Files processed: {len(file_info)}")
    print(f"  Average boxes per file: {len(ratios)/len(file_info):.1f}")
    
    # Show extreme ratios
    extreme_indices = np.where((ratios < 0.1) | (ratios > 10))[0]
    if len(extreme_indices) > 0:
        print(f"\nExtreme ratios found ({len(extreme_indices)} boxes):")
        for i in extreme_indices[:10]:  # Show first 10
            print(f"  Ratio: {ratios[i]:.3f}, Box: {boxes[i]}")
        if len(extreme_indices) > 10:
            print(f"  ... and {len(extreme_indices)-10} more")
    else:
        print(f"\nNo extreme ratios found (< 0.1 or > 10)")


if __name__ == "__main__":
    main() 