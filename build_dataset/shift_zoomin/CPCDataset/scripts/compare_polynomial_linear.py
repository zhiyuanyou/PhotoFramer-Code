import os
import json
import numpy as np
import matplotlib.pyplot as plt
from glob import glob
from scipy import stats
import argparse


def load_mos_results(mos_dir, dir_name):
    """Load MOS results from a directory"""
    mos_jsons = glob(os.path.join(mos_dir, "*.json"))
    
    results = {}
    print(f"Loading {dir_name} from {mos_dir}...")
    print(f"Found {len(mos_jsons)} JSON files")
    
    for mos_json in mos_jsons:
        with open(mos_json, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Choose the better model (same logic as compare_mos.py)
        if data["loss_adam"] is None:
            mos_pred = data['score_lbfgs']
            method = 'lbfgs'
            loss = data['loss_lbfgs']
        else:
            if data["loss_adam"] < data["loss_lbfgs"]:
                mos_pred = data['score_adam']
                method = 'adam'
                loss = data['loss_adam']
            else:
                mos_pred = data['score_lbfgs']
                method = 'lbfgs'
                loss = data['loss_lbfgs']
        
        filename = os.path.basename(mos_json)
        results[filename] = {
            'mos_pred': np.array(mos_pred),
            'method': method,
            'loss': loss,
            'p1': np.array(data['p1']),
            'p2': np.array(data['p2'])
        }
    
    print(f"  Loaded {len(results)} files")
    return results


def compare_results(results1, results2, name1, name2):
    """Compare two sets of MOS results"""
    
    # Find common files
    common_files = set(results1.keys()) & set(results2.keys())
    print(f"\nFound {len(common_files)} common files between {name1} and {name2}")
    
    if len(common_files) == 0:
        print("No common files found!")
        return None
    
    # Collect data for comparison
    mos1_all = []
    mos2_all = []
    file_errors = []
    file_info = []
    
    for filename in common_files:
        mos1 = results1[filename]['mos_pred']
        mos2 = results2[filename]['mos_pred']

        file_errors.append({
            'correlation': stats.pearsonr(mos1, mos2)[0],
            'filename': filename,
            'method1': results1[filename]['method'],
            'method2': results2[filename]['method'],
            'loss1': results1[filename]['loss'],
            'loss2': results2[filename]['loss']
        })
        
        mos1_all.extend(mos1)
        mos2_all.extend(mos2)
        file_info.append((filename, mos1, mos2))
    
    mos1_all = np.array(mos1_all)
    mos2_all = np.array(mos2_all)
    
    return {
        'common_files': len(common_files),
        'mos1_all': mos1_all,
        'mos2_all': mos2_all,
        'file_errors': file_errors,
        'file_info': file_info
    }


def print_comparison_stats(comparison, name1, name2):
    """Print detailed comparison statistics"""
    
    print("\n" + "="*80)
    print(f"COMPARISON: {name1} vs {name2}")
    print("="*80)

    file_errors = comparison['file_errors']

    # Correlation
    correlations = [f['correlation'] for f in file_errors]
    correlation = np.mean(correlations)
    print(f"Correlation: {correlation:.6f}")
    
    # Method comparison
    methods1 = [f['method1'] for f in file_errors]
    methods2 = [f['method2'] for f in file_errors]
    
    print(f"\nMethod Usage:")
    print(f"  {name1}: Adam={methods1.count('adam')}, LBFGS={methods1.count('lbfgs')}")
    print(f"  {name2}: Adam={methods2.count('adam')}, LBFGS={methods2.count('lbfgs')}")
    
    # Loss comparison
    losses1 = [f['loss1'] for f in file_errors]
    losses2 = [f['loss2'] for f in file_errors]
    
    print(f"\nLoss Comparison:")
    print(f"  {name1}: Mean={np.mean(losses1):.6f}, Std={np.std(losses1):.6f}")
    print(f"  {name2}: Mean={np.mean(losses2):.6f}, Std={np.std(losses2):.6f}")

def plot_comparison(comparison, name1, name2, save_path=None):
    """Create comparison plots"""
    
    mos1_all = comparison['mos1_all']
    mos2_all = comparison['mos2_all']
    file_errors = comparison['file_errors']
    
    fig, (ax1, ax2, ax3, ) = plt.subplots(3, 1, figsize=(6, 12))

    # 1. Scatter plot
    ax1.scatter(mos1_all, mos2_all, alpha=0.5, s=1)
    min_val = min(np.min(mos1_all), np.min(mos2_all))
    max_val = max(np.max(mos1_all), np.max(mos2_all))
    ax1.plot([min_val, max_val], [min_val, max_val], 'r--', alpha=0.8)
    ax1.set_xlabel(f'{name1} MOS')
    ax1.set_ylabel(f'{name2} MOS')
    ax1.set_title('MOS Prediction Comparison')
    ax1.grid(True, alpha=0.3)
    
    # Add correlation text
    correlation, _ = stats.pearsonr(mos1_all, mos2_all)
    ax1.text(0.05, 0.95, f'r = {correlation:.4f}', transform=ax1.transAxes, 
             bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    # 2. Error distribution
    errors = mos1_all - mos2_all
    ax2.hist(errors, bins=50, alpha=0.7, edgecolor='black')
    ax2.axvline(0, color='red', linestyle='--', alpha=0.8)
    ax2.set_xlabel(f'{name1} - {name2}')
    ax2.set_ylabel('Frequency')
    ax2.set_title('Error Distribution')
    ax2.grid(True, alpha=0.3)
    
    # 3. Loss comparison
    losses1 = [f['loss1'] for f in file_errors]
    losses2 = [f['loss2'] for f in file_errors]
    ax3.scatter(losses1, losses2, alpha=0.6)
    min_loss = min(min(losses1), min(losses2))
    max_loss = max(max(losses1), max(losses2))
    ax3.plot([min_loss, max_loss], [min_loss, max_loss], 'r--', alpha=0.8)
    ax3.set_xlabel(f'{name1} Loss')
    ax3.set_ylabel(f'{name2} Loss')
    ax3.set_title('Optimization Loss Comparison')
    ax3.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to: {save_path}")
    
    plt.show()


def main():
    parser = argparse.ArgumentParser(description='Compare MOS prediction algorithms')
    parser.add_argument('--dir1', default='../mos_pred_linear', 
                       help='First MOS prediction directory')
    parser.add_argument('--dir2', default='../mos_pred_polynomial',
                       help='Second MOS prediction directory')
    parser.add_argument('--name1', default='Original',
                       help='Name for first algorithm')
    parser.add_argument('--name2', default='Polynomial',
                       help='Name for second algorithm')
    parser.add_argument('--save_plot', default='mos_comparison.png',
                       help='Path to save comparison plot')
    
    args = parser.parse_args()
    
    # Load results
    results1 = load_mos_results(args.dir1, args.name1)
    results2 = load_mos_results(args.dir2, args.name2)
    
    if not results1 or not results2:
        print("Failed to load results!")
        return
    
    # Compare results
    comparison = compare_results(results1, results2, args.name1, args.name2)
    
    if comparison is None:
        return
    
    # Print statistics
    print_comparison_stats(comparison, args.name1, args.name2)
    
    # Create plots
    save_path = args.save_plot if args.save_plot != 'None' else None
    plot_comparison(comparison, args.name1, args.name2, save_path)
    
    # Save detailed results
    results_file = 'mos_algorithm_comparison.json'
    detailed_results = {
        'overall_stats': {
            'correlation': float(stats.pearsonr(comparison['mos1_all'], comparison['mos2_all'])[0]),
            'total_samples': len(comparison['mos1_all'])
        },
        'file_count': comparison['common_files'],
        'algorithm_names': [args.name1, args.name2]
    }
    
    with open(results_file, 'w') as f:
        json.dump(detailed_results, f, indent=2)
    print(f"\nDetailed results saved to: {results_file}")


if __name__ == "__main__":
    main()
