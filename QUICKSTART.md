# PIDNet Fire Segmentation - Quick Start Guide

## Prerequisites

1. Python 3.8+
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

3. Download pretrained models (place in `PIDNet/pretrained_models/imagenet/`):
   - PIDNet_S_Cityscapes_val.pt (Small)
   - PIDNet_M_Cityscapes_val.pt (Medium)
   - PIDNet_L_Cityscapes_val.pt (Large)

4. Prepare your dataset in `fire_smoke_data/` folder with train/test splits

## Training

### Basic Training (Small Model, 50 epochs)
```bash
python train.py
```

### Train for Specific Epochs
```bash
python train.py --epochs 100
python train.py --epochs 200
python train.py --epochs 500
```

### Train Different Model Sizes

**Small Model (fastest, ~7M params):**
```bash
python train.py --model small --epochs 100
```

**Medium Model (balanced, ~28M params):**
```bash
python train.py --model medium --epochs 100
```

**Large Model (best accuracy, ~37M params):**
```bash
python train.py --model large --epochs 100
```

### Adjust Batch Size and Learning Rate
```bash
python train.py --model small --epochs 100 --batch-size 4 --lr 0.005
```

## Training Time Estimates (CPU)

| Model  | 1 Epoch | 50 Epochs | 100 Epochs | 200 Epochs |
|--------|---------|-----------|------------|------------|
| Small  | ~3 min  | ~2.5 hrs  | ~5 hrs     | ~10 hrs    |
| Medium | ~5 min  | ~4 hrs    | ~8 hrs     | ~16 hrs    |
| Large  | ~6 min  | ~5 hrs    | ~10 hrs    | ~20 hrs    |

GPU training is significantly faster (10-20x).

## Inference

After training, run inference on images:
```bash
python inference.py --image path/to/image.jpg --model small
```

## Output

- Trained models: `PIDNet/output/fire_segmentation/`
- Logs: `PIDNet/log/fire_segmentation/`
- Metrics: `PIDNet/output/fire_segmentation/cityscapes/pidnet_{model}_fire/metrics.json`

## Metrics Tracking

Training automatically tracks and saves the following metrics after each epoch:

### Metrics Computed
| Metric | Description |
|--------|-------------|
| **mIoU** | Mean Intersection over Union (primary segmentation metric) |
| **Accuracy** | Overall pixel accuracy (correct pixels / total pixels) |
| **Precision** | TP / (TP + FP) - how many predicted positives are correct |
| **Recall** | TP / (TP + FN) - how many actual positives are found |
| **F1 Score** | Harmonic mean of precision and recall |
| **Loss** | Validation loss value |

### Per-Class Metrics
All metrics are computed both as mean (across all classes) and per-class:
- Class 0: Background
- Class 1: Burnt
- Class 2: Fire
- Class 3: Smoke

### Metrics Output

**Console Output** (after each epoch):
```
============================================================
Epoch 0 Validation Results:
  Loss:      1.4710
  mIoU:      0.1803
  Accuracy:  0.6783
  Precision: 0.2533
  Recall:    0.2526
  F1 Score:  0.2097
  Per-class IoU: [0.67381329 0.         0.         0.04739565]
============================================================
```

**JSON File** (`metrics.json`):
```json
[
  {
    "epoch": 0,
    "loss": 1.4710,
    "mIoU": 0.1803,
    "accuracy": 0.6783,
    "precision": 0.2533,
    "recall": 0.2526,
    "f1": 0.2097,
    "iou_per_class": [0.6738, 0.0, 0.0, 0.0474],
    "precision_per_class": [0.6944, 0.0, 0.0, 0.3186],
    "recall_per_class": [0.9578, 0.0, 0.0, 0.0527],
    "f1_per_class": [0.8051, 0.0, 0.0, 0.0336]
  }
]
```

### Best Model Saving
The model with the best mIoU is automatically saved as `best_model.pt`.

## Google Colab (GPU Training)

For faster training with GPU, use the provided Colab notebook:

1. Upload `PIDNet_FireSegmentation_Colab.ipynb` to Google Colab
2. Set runtime to GPU: Runtime > Change runtime type > GPU
3. Upload your dataset and pretrained models
4. Run all cells to train S, M, L models with full metrics

The notebook generates:
- `holistic_metrics_report.json` - Comprehensive metrics for all models
- `training_metrics_plot.png` - Training curves visualization
- `per_class_iou_comparison.png` - Class-wise IoU comparison

## Model Comparison

| Model  | Parameters | Speed    | Accuracy |
|--------|------------|----------|----------|
| Small  | 7.6M       | Fastest  | Good     |
| Medium | 28.5M      | Medium   | Better   |
| Large  | 37.1M      | Slowest  | Best     |

For fire segmentation, Small or Medium models typically provide sufficient accuracy with reasonable training times.

## Citation

```
@misc{xu2022pidnet,
      title={PIDNet: A Real-time Semantic Segmentation Network Inspired from PID Controller}, 
      author={Jiacong Xu and Zixiang Xiong and Shankar P. Bhattacharyya},
      year={2022},
      eprint={2206.02066},
      archivePrefix={arXiv},
      primaryClass={cs.CV}
}
```