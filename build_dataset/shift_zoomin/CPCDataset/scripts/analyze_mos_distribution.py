import argparse
import json
import matplotlib.pyplot as plt
import numpy as np
import os

from glob import glob


def load_mos_predictions(mos_pred_dir, crop_range=None):
    """Load MOS predictions from JSON files"""
    mos_jsons = glob(os.path.join(mos_pred_dir, "*.json"))
    
    all_mos_values = []
    file_info = []
    
    print(f"Found {len(mos_jsons)} JSON files")
    
    for mos_json in mos_jsons:
        with open(mos_json, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Choose the better model (same logic as compare_mos.py)
        if data["loss_adam"] is None:
            mos_pred = data['score_lbfgs']
            method = 'lbfgs'
        else:
            if data["loss_adam"] < data["loss_lbfgs"]:
                mos_pred = data['score_adam']
                method = 'adam'
            else:
                mos_pred = data['score_lbfgs']
                method = 'lbfgs'
        
        # Store all MOS values from this file
        mos_values = np.array(mos_pred)
        
        # Apply cropping if specified
        if crop_range is not None:
            min_val, max_val = crop_range
            original_count = len(mos_values)
            mos_values = mos_values[(mos_values >= min_val) & (mos_values <= max_val)]
            cropped_count = len(mos_values)
            if original_count != cropped_count:
                print(f"  {os.path.basename(mos_json)}: cropped {original_count-cropped_count}/{original_count} values")
        
        all_mos_values.extend(mos_values)
        
        file_info.append({
            'filename': os.path.basename(mos_json),
            'method': method,
            'loss_adam': data["loss_adam"],
            'loss_lbfgs': data["loss_lbfgs"],
            'mos_values': mos_values,
            'mean_mos': np.mean(mos_values) if len(mos_values) > 0 else 0,
            'std_mos': np.std(mos_values) if len(mos_values) > 0 else 0,
            'min_mos': np.min(mos_values) if len(mos_values) > 0 else 0,
            'max_mos': np.max(mos_values) if len(mos_values) > 0 else 0
        })
    
    return np.array(all_mos_values), file_info


def analyze_distribution(mos_values, n_bins=10):
    """Analyze MOS distribution with statistics"""
    
    # Basic statistics
    stats = {
        'count': len(mos_values),
        'mean': np.mean(mos_values),
        'std': np.std(mos_values),
        'min': np.min(mos_values),
        'max': np.max(mos_values),
        'median': np.median(mos_values),
        'q25': np.percentile(mos_values, 25),
        'q75': np.percentile(mos_values, 75)
    }
    
    # Create bins
    bin_edges = np.linspace(stats['min'], stats['max'], n_bins + 1)
    hist, _ = np.histogram(mos_values, bins=bin_edges)
    
    # Calculate bin centers and proportions
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    proportions = hist / len(mos_values)
    
    return stats, bin_edges, hist, proportions, bin_centers


def print_statistics(stats, bin_edges, hist, proportions):
    """Print detailed statistics"""
    print("\n" + "="*60)
    print("MOS DISTRIBUTION ANALYSIS")
    print("="*60)
    
    print(f"Total samples: {stats['count']:,}")
    print(f"Mean: {stats['mean']:.4f}")
    print(f"Std:  {stats['std']:.4f}")
    print(f"Min:  {stats['min']:.4f}")
    print(f"Max:  {stats['max']:.4f}")
    print(f"Median: {stats['median']:.4f}")
    print(f"Q25:  {stats['q25']:.4f}")
    print(f"Q75:  {stats['q75']:.4f}")
    
    print(f"\nBin Distribution ({len(hist)} bins):")
    print("-" * 60)
    print(f"{'Bin Range':<20} {'Count':<8} {'Proportion':<12} {'Percentage':<10}")
    print("-" * 60)
    
    for i in range(len(hist)):
        bin_start = bin_edges[i]
        bin_end = bin_edges[i+1]
        count = hist[i]
        prop = proportions[i]
        percentage = prop * 100
        
        print(f"[{bin_start:6.3f}, {bin_end:6.3f}) {count:6d}   {prop:8.4f}    {percentage:6.2f}%")


def plot_distribution(mos_values, bin_edges, hist, proportions, save_path=None, crop_range=None):
    """Create visualization plots"""
    
    # Create title suffix for crop info
    crop_suffix = f" (Cropped: [{crop_range[0]}, {crop_range[1]}])" if crop_range else ""
    
    fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(15, 10))
    
    # 1. Histogram
    ax1.hist(mos_values, bins=bin_edges, alpha=0.7, color='skyblue', edgecolor='black')
    ax1.set_xlabel('MOS Values')
    ax1.set_ylabel('Count')
    ax1.set_title(f'MOS Distribution - Histogram{crop_suffix}')
    ax1.grid(True, alpha=0.3)
    
    # 2. Proportion bar chart
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    ax2.bar(bin_centers, proportions, width=(bin_edges[1] - bin_edges[0])*0.8, 
            alpha=0.7, color='lightcoral', edgecolor='black')
    ax2.set_xlabel('MOS Values')
    ax2.set_ylabel('Proportion')
    ax2.set_title(f'MOS Distribution - Proportions{crop_suffix}')
    ax2.grid(True, alpha=0.3)
    
    # 3. Box plot
    ax3.boxplot(mos_values, vert=True)
    ax3.set_ylabel('MOS Values')
    ax3.set_title(f'MOS Distribution - Box Plot{crop_suffix}')
    ax3.grid(True, alpha=0.3)
    
    # 4. Cumulative distribution
    sorted_mos = np.sort(mos_values)
    cumulative = np.arange(1, len(sorted_mos) + 1) / len(sorted_mos)
    ax4.plot(sorted_mos, cumulative, linewidth=2, color='green')
    ax4.set_xlabel('MOS Values')
    ax4.set_ylabel('Cumulative Probability')
    ax4.set_title(f'Cumulative Distribution Function{crop_suffix}')
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")


def analyze_by_method(file_info):
    """Analyze distribution by optimization method"""
    adam_files = [f for f in file_info if f['method'] == 'adam']
    lbfgs_files = [f for f in file_info if f['method'] == 'lbfgs']
    
    print(f"\nMethod Usage:")
    print(f"Adam:   {len(adam_files):3d} files ({len(adam_files)/len(file_info)*100:.1f}%)")
    print(f"LBFGS:  {len(lbfgs_files):3d} files ({len(lbfgs_files)/len(file_info)*100:.1f}%)")
    
    if adam_files and lbfgs_files:
        adam_mos = np.concatenate([f['mos_values'] for f in adam_files])
        lbfgs_mos = np.concatenate([f['mos_values'] for f in lbfgs_files])
        
        print(f"\nMOS by Method:")
        print(f"Adam  - Mean: {np.mean(adam_mos):.4f}, Std: {np.std(adam_mos):.4f}")
        print(f"LBFGS - Mean: {np.mean(lbfgs_mos):.4f}, Std: {np.std(lbfgs_mos):.4f}")


def main():
    parser = argparse.ArgumentParser(description='Analyze MOS prediction distribution')
    parser.add_argument('--mos_dir', default='../mos_pred_polynomial', 
                       help='Directory containing MOS prediction JSON files')
    parser.add_argument('--bins', type=int, default=5, 
                       help='Number of bins for histogram')
    parser.add_argument('--save_plot', default='mos_distribution.png',
                       help='Path to save the plot (set to None to not save)')
    parser.add_argument('--crop_min', type=float, default=-3,
                       help='Minimum MOS value to include (default: -10)')
    parser.add_argument('--crop_max', type=float, default=3,
                       help='Maximum MOS value to include (default: 5)')
    
    args = parser.parse_args()
    
    # Set up crop range
    crop_range = (args.crop_min, args.crop_max)
    
    # Load data
    print(f"Loading MOS predictions from: {args.mos_dir}")
    print(f"Cropping MOS values to range: [{args.crop_min}, {args.crop_max}]")
    mos_values, file_info = load_mos_predictions(args.mos_dir, crop_range)
    
    if len(mos_values) == 0:
        print("No MOS values found!")
        return
    
    # Analyze distribution
    stats, bin_edges, hist, proportions, bin_centers = analyze_distribution(mos_values, args.bins)
    
    # Print results with crop info
    print(f"\nCrop Range: [{args.crop_min}, {args.crop_max}]")
    print_statistics(stats, bin_edges, hist, proportions)
    
    # Analyze by method
    analyze_by_method(file_info)
    
    # Create plots
    save_path = args.save_plot if args.save_plot != 'None' else None
    plot_distribution(mos_values, bin_edges, hist, proportions, save_path, crop_range)
    
    # Export detailed results
    results = {
        'crop_range': [args.crop_min, args.crop_max],
        'statistics': stats,
        'bin_edges': bin_edges.tolist(),
        'histogram': hist.tolist(),
        'proportions': proportions.tolist(),
        'file_summary': {
            'total_files': len(file_info),
            'adam_files': len([f for f in file_info if f['method'] == 'adam']),
            'lbfgs_files': len([f for f in file_info if f['method'] == 'lbfgs'])
        }
    }
    
    results_file = 'mos_distribution_results.json'
    with open(results_file, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nDetailed results saved to: {results_file}")


if __name__ == "__main__":
    main()
