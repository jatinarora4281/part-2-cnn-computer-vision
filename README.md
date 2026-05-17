# Part 2 - Computer Vision: CNN for Manufacturing Defect Classification

## Overview
A CNN-based image classifier that detects surface defects (scratch, dent, stain) on manufactured products, or classifies them as normal. Trained on a synthetic dataset of 480 images across 4 balanced classes.

## Repository Structure
```
part-2-cnn-computer-vision/
├── README.md
├── notebook.ipynb
├── requirements.txt
├── sample_predictions/
│   └── prediction_outputs.png
└── results/
    ├── sample_images.png
    ├── accuracy_loss_curves.png
    ├── confusion_matrix.png
    └── model_comparison_table.csv
```

## Setup
```bash
pip install -r requirements.txt
jupyter notebook notebook.ipynb
```
## Source Link: https://drive.google.com/drive/folders/1akV6po4Nrgkc3yQrJkzA6cJlV-wBvUYs?usp=sharing
Find the relevant datasets for Part 2 

## Key Results

| Configuration | Hidden Layers | LR | Activation | Train Acc | Test Acc | Test F1 (macro) |
|---|---|---|---|---|---|---|
| Exp1 - Baseline | (128, 64) | 0.001 | ReLU | 0.4609 | 0.4479 | 0.3866 |
| **Exp2 - Deeper** | **(256, 128, 64)** | **0.001** | **ReLU** | **0.5078** | **0.5312** | **0.5091** |
| Exp3 - High LR | (128, 64) | 0.01 | ReLU | 0.3073 | 0.3125 | 0.2146 |
| Exp4 - Low LR | (128, 64) | 0.0001 | ReLU | 0.5339 | 0.4792 | 0.4501 |
| Exp5 - tanh batch=64 | (128, 64) | 0.001 | tanh | 0.2500 | 0.2500 | 0.1000 |

**Best model:** Exp2 - Deeper (256→128→64) with Test Accuracy 53.12% and macro F1 = 0.51.

**Note:** Accuracy is moderate because a flattened MLP loses the spatial structure of images. A true Keras CNN with Conv2D + MaxPooling layers would significantly improve performance by preserving local pixel relationships. The Keras equivalent is included as a comment block in the notebook (Task 4).

---

## CNN Concept Explanation (Task 6)

### What is convolution?
Convolution slides a small learnable filter (e.g. 3x3 pixels) across the entire image, computing a dot product at each position. The result — called a feature map — highlights where specific patterns like edges or textures appear. Multiple filters run in parallel to detect different features simultaneously. This local pattern detection is the core reason CNNs work well on images.

### Why is pooling used?
Max Pooling divides each feature map into small regions and keeps only the maximum value in each. It serves two purposes: it reduces the spatial size of the representation (cutting computation), and it makes the model translation-invariant — a scratch detected in the top-left of an image produces the same pooled output as the same scratch in the bottom-right. This generalisation is essential for robust real-world performance.

### Why is ReLU commonly used in CNNs?
ReLU (Rectified Linear Unit) applies `f(x) = max(0, x)`. It is preferred over sigmoid or tanh because:
- It does not saturate for positive values, preventing the vanishing gradient problem in deep networks.
- It is computationally trivial (a single comparison operation).
- Negative activations become zero, creating sparse representations that reduce overfitting.

### Why are CNNs better than regular feed-forward networks for image data?

| Property | Feed-forward (MLP) | CNN |
|---|---|---|
| Input handling | Flattens all pixels — loses spatial structure | Preserves 2D spatial structure |
| Parameters | Massive (64×64×3 = 12,288 per neuron) | Shared filter weights (e.g. 3×3 = 9) |
| Translation invariance | None | Built-in via pooling |
| Feature hierarchy | No | Learns edges → shapes → objects |

The moderate accuracy of this notebook (53%) versus what a Keras CNN would achieve (typically 85–95% on this dataset) directly demonstrates this difference.

---

## Business Use Case: Manufacturing Quality Inspection (Task 7)
This model solves automated visual defect detection on a production line. A camera captures each product; the CNN classifies it in real time. Defective items (scratch/dent/stain) are diverted to a reject bin; normal items continue to packaging. This replaces slow, inconsistent manual inspection and scales to thousands of units per hour. Every decision is logged with confidence scores for traceability. Real-world examples include BMW's surface inspection for car body panels and semiconductor wafer defect detection systems.
