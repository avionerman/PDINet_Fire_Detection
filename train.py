#!/usr/bin/env python3
"""
PIDNet Fire Segmentation Training Script

Train PIDNet on fire/smoke/burnt segmentation dataset.
Supports Small, Medium, and Large model variants.

Usage:
    python train.py                        # Train Small model with defaults
    python train.py --epochs 100           # Train for 100 epochs
    python train.py --model medium         # Train Medium model
    python train.py --model large          # Train Large model
    python train.py --batch-size 4         # Use batch size 4
"""

import os
import sys
import argparse
import subprocess

def main():
    parser = argparse.ArgumentParser(description='Train PIDNet for fire segmentation')
    parser.add_argument('--epochs',     type=int,   default=50,     help='Number of training epochs')
    parser.add_argument('--batch-size', type=int,   default=2,      help='Batch size per GPU')
    parser.add_argument('--lr',         type=float, default=0.01,   help='Learning rate')
    parser.add_argument('--model',      type=str,   default='small', choices=['small', 'medium', 'large'],
                        help='PIDNet model size')
    args = parser.parse_args()

    # Paths
    project_dir = os.path.dirname(os.path.abspath(__file__))
    pidnet_dir = os.path.join(project_dir, 'PIDNet')
    config_path = f'configs/fire_segmentation/pidnet_{args.model}_fire.yaml'

    # Update config if custom parameters provided
    config_file = os.path.join(pidnet_dir, config_path)
    if os.path.exists(config_file):
        import yaml
        import torch

        with open(config_file, 'r') as f:
            config = yaml.safe_load(f)

        config['TRAIN']['END_EPOCH'] = args.epochs
        config['TRAIN']['BATCH_SIZE_PER_GPU'] = args.batch_size
        config['TRAIN']['LR'] = args.lr

        # Ensure CPU compatibility (disable GPU settings if no CUDA available)
        if not torch.cuda.is_available():
            config['GPUS'] = []
            config['CUDNN'] = {'BENCHMARK': False, 'DETERMINISTIC': False, 'ENABLED': False}

        with open(config_file, 'w') as f:
            yaml.dump(config, f, default_flow_style=False)

        print(f"Training PIDNet- {args.model.upper()}")
        print(f"  Epochs:        {args.epochs}")
        print(f"  Batch size:    {args.batch_size}")
        print(f"  Learning rate: {args.lr}")
        print("-" * 40)

    # Run training
    os.chdir(pidnet_dir)
    sys.path.insert(0, pidnet_dir)

    result = subprocess.run([
        sys.executable, 'tools/train.py',
        '--cfg', config_path
    ])

    if result.returncode == 0:
        print(f"\nDone. Model saved to: PIDNet/output/fire_segmentation/")
    else:
        print(f"\nTraining failed with exit code {result.returncode}")
        sys.exit(1)

if __name__ == '__main__':
    main()
