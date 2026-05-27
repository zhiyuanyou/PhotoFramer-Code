#!/usr/bin/env python3
import argparse
import matplotlib.pyplot as plt
import numpy as np
import os
import pandas as pd
import re


def parse_log_file(log_path):
    """Parse the log file to extract step numbers and loss values."""
    steps = []
    mse_losses = []
    ce_losses = []
    
    # Pattern to match the log entries with losses
    pattern = r'\(step=(\d+)\) Train Loss mse: ([\d.]+), Train Loss ce: ([\d.]+)'
    
    with open(log_path, 'r') as f:
        for line in f:
            match = re.search(pattern, line)
            if match:
                step = int(match.group(1))
                mse = float(match.group(2))
                ce = float(match.group(3))
                
                steps.append(step)
                mse_losses.append(mse)
                ce_losses.append(ce)
    
    return np.array(steps), np.array(mse_losses), np.array(ce_losses)


def moving_average(data, window_size):
    """Calculate moving average with given window size."""
    return pd.Series(data).rolling(window=window_size, min_periods=1).mean().values


def plot_losses(steps, mse_losses, ce_losses, window_size=500):
    """Plot the losses with moving average smoothing."""
    
    # Calculate moving averages
    mse_smooth = moving_average(mse_losses, window_size)
    ce_smooth = moving_average(ce_losses, window_size)
    
    # Create the plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot MSE Loss
    ax1.plot(steps, mse_losses, alpha=0.3, color='blue', linewidth=0.5, label='MSE Loss (raw)')
    ax1.plot(steps, mse_smooth, color='blue', linewidth=2, label=f'MSE Loss (MA-{window_size})')
    ax1.set_ylabel('MSE Loss', fontsize=12)
    ax1.set_title('Training Losses Over Time', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Plot CE Loss
    ax2.plot(steps, ce_losses, alpha=0.3, color='red', linewidth=0.5, label='CE Loss (raw)')
    ax2.plot(steps, ce_smooth, color='red', linewidth=2, label=f'CE Loss (MA-{window_size})')
    ax2.set_xlabel('Training Steps', fontsize=12)
    ax2.set_ylabel('Cross Entropy Loss', fontsize=12)
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    # Adjust layout
    plt.tight_layout()
    
    # Add some statistics to the plot
    print(f"Training Statistics:")
    print(f"Total steps: {len(steps):,}")
    print(f"MSE Loss - Start: {mse_losses[0]:.4f}, End: {mse_losses[-1]:.4f}, Min: {mse_losses.min():.4f}")
    print(f"CE Loss - Start: {ce_losses[0]:.4f}, End: {ce_losses[-1]:.4f}, Min: {ce_losses.min():.4f}")
    
    return fig


parser = argparse.ArgumentParser()
parser.add_argument("--exp_dir", type=str, required=True)
args = parser.parse_args()


def main():
    log_path = os.path.join(args.exp_dir, "log.txt")    
    print("Parsing log file...")
    steps, mse_losses, ce_losses = parse_log_file(log_path)
    print(f"Loaded {len(steps):,} training steps")

    # Create the plot with moving average smoothing
    print("Creating plots with moving average smoothing...")
    fig = plot_losses(steps, mse_losses, ce_losses, window_size=500)

    # Save the plot
    output_path = os.path.join(args.exp_dir, "training_losses_plot.png")
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Plot saved to: {output_path}")


if __name__ == "__main__":
    main()
