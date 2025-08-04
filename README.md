# Hand Gesture Recognition Training Pipeline

A PyTorch-based training pipeline for hand gesture recognition using deep learning models. This project trains models to classify hand gestures into categories A, B, and C using computer vision techniques.

## Features

- **Custom Dataset Handling**: Automatically loads and preprocesses hand gesture images from organized folders
- **Multiple Model Architectures**: Supports both ResNet-18 and MobileNet-V2 for different performance requirements
- **Data Augmentation**: Includes random horizontal flips and ImageNet normalization for better training
- **Training Pipeline**: Complete training loop with validation, progress tracking, and model saving
- **Performance Evaluation**: Measures inference time and accuracy for model comparison

## Dataset Structure

```
DATASET/
├── A/              # Gesture A images
├── B/              # Gesture B images  
└── C/              # Gesture C images
```

## Quick Start

1. **Install Dependencies**:
   ```bash
   uv pip install torch torchvision tqdm
   ```

2. **Run Training**:
   Open `train.ipynb` in Jupyter Notebook and execute all cells to:
   - Load and preprocess the dataset
   - Train the model (default: 2 epochs)
   - Save the trained model as `final_model_mbnet_v2.pth`

## Model Architecture

- **Primary Model**: ResNet-18 with custom classifier head
- **Alternative Model**: MobileNet-V2 for mobile deployment
- **Input Size**: 224x224 RGB images
- **Output Classes**: 3 (A, B, C gestures)

## Training Configuration

- **Batch Size**: 32
- **Learning Rate**: 1e-4
- **Optimizer**: Adam
- **Loss Function**: CrossEntropyLoss
- **Train/Val Split**: 80/20

## Results

The trained model achieves:
- **Training Accuracy**: 100%
- **Validation Accuracy**: 100%
- **Inference Time**: ~23-25ms per image

## Files

- `train.ipynb` - Main training notebook with complete pipeline
- `final_model.pth` - Saved ResNet model weights
- `final_model_mbnet_v2.pth` - Saved MobileNet model weights