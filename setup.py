#!/usr/bin/env python3
"""
PIDNet Setup Script

Verifies pretrained models are installed and provides download instructions if missing.
Run this once after extracting the project.

Usage:
    python setup.py
"""

import os
import sys

# Required pretrained models
PRETRAINED_MODELS = {
    'small': {
        'filename': 'PIDNet_S_Cityscapes_val.pt',
        'size_mb': 30
    },
    'medium': {
        'filename': 'PIDNet_M_Cityscapes_val.pt',
        'size_mb': 133
    },
    'large': {
        'filename': 'PIDNet_L_Cityscapes_val.pt',
        'size_mb': 143
    }
}

GOOGLE_DRIVE_URL = "https://drive.google.com/drive/folders/1LuLDkmIeeWuCcvfiPBJJJxMbZ7qHwV9M"

def check_pretrained_models():
    """Check if pretrained models exist."""
    project_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(project_dir, 'PIDNet', 'pretrained_models', 'imagenet')

    print("=" * 60)
    print("PIDNet Setup - Checking Pretrained Models")
    print("=" * 60)
    print()

    missing = []
    found = []

    for model_name, model_info in PRETRAINED_MODELS.items():
        filepath = os.path.join(models_dir, model_info['filename'])

        if os.path.exists(filepath):
            file_size = os.path.getsize(filepath) / (1024 * 1024)
            print(f"[OK] {model_name.upper()}: {model_info['filename']} ({file_size:.1f} MB)")
            found.append(model_name)
        else:
            print(f"[MISSING] {model_name.upper()}: {model_info['filename']}")
            missing.append(model_info)

    print()

    if not missing:
        print("=" * 60)
        print("All pretrained models are installed!")
        print("=" * 60)
        print()
        print("You can now train with:")
        print("  python train.py --model small --epochs 50")
        print("  python train.py --model medium --epochs 50")
        print("  python train.py --model large --epochs 50")
        return True
    else:
        print("=" * 60)
        print(f"Missing {len(missing)} pretrained model(s)")
        print("=" * 60)
        print()
        print("Please download the missing models manually:")
        print()
        print(f"1. Open: {GOOGLE_DRIVE_URL}")
        print()
        print("2. Download these files:")
        for m in missing:
            print(f"   - {m['filename']} (~{m['size_mb']} MB)")
        print()
        print("3. Place them in:")
        print(f"   {models_dir}/")
        print()
        print("4. Run this script again to verify.")
        return False

def check_dependencies():
    """Check if required Python packages are installed."""
    print()
    print("Checking dependencies...")

    required = ['torch', 'torchvision', 'numpy', 'opencv-python', 'pyyaml', 'tqdm']
    missing = []

    for package in required:
        pkg_name = package.replace('-', '_')
        if pkg_name == 'opencv_python':
            pkg_name = 'cv2'
        elif pkg_name == 'pyyaml':
            pkg_name = 'yaml'
        try:
            __import__(pkg_name)
            print(f"  [OK] {package}")
        except ImportError:
            print(f"  [MISSING] {package}")
            missing.append(package)

    if missing:
        print()
        print("Install missing packages with:")
        print(f"  pip install {' '.join(missing)}")
        return False

    print("  All dependencies installed!")
    return True

if __name__ == '__main__':
    deps_ok = check_dependencies()
    print()
    models_ok = check_pretrained_models()

    if deps_ok and models_ok:
        print()
        print("Setup complete! Ready to train.")
        sys.exit(0)
    else:
        sys.exit(1)
