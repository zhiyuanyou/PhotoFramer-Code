#!/bin/bash

# PhotoFramer Gradio Demo Launcher
# ============================

echo "🥯 Starting PhotoFramer Demo..."

# Set environment variables
export PYTHONPATH=../:$PYTHONPATH
export WANDB_MODE=disabled

# Check if in correct directory
if [ ! -f "gradio_demo.py" ]; then
    echo "❌ Error: Please run this script from the PhotoFramer-Code/gradio directory"
    exit 1
fi

# Check if CUDA is available
python -c "import torch; exit(0 if torch.cuda.is_available() else 1)"
if [ $? -ne 0 ]; then
    echo "❌ Error: CUDA is not available. Please ensure you have a GPU and PyTorch with CUDA support."
    exit 1
fi

# Basic environment check (silent)
python -c "import sys, torch" 2>/dev/null

echo "🚀 Launching PhotoFramer Demo..."
echo ""

# Launch the demo - Python handles all configuration
python gradio_demo.py
