# AI-Based Medical Image Analysis
**Lightweight Deep Learning Models for Low-Resource Healthcare Settings**

This project provides an end-to-end framework for training, evaluating, optimizing, and deploying lightweight medical image classification models (Pneumonia from Chest X-Rays, Skin Cancer) suitable for rural hospitals relying on standard CPUs and mobile devices.

## Features
- **Data Augmentation & Handling:** Handles raw images, resizing, and addresses class imbalance.
- **Lightweight Models:** Implements Custom CNN, MobileNetV2, and EfficientNet-Lite optimized via transfer learning.
- **Model Optimization:** Reduces model size and CPU inference latency via Magnitude Pruning and TFLite 8-bit Post-Training Quantization.
- **Streamlit Web App:** Premium glassmorphism interface to upload images, evaluate TFLite models, get predictions, and generate Black-Box Attention Maps (Occlusion Sensitivity) in real-time.

## Project Structure
```
Project/
├── app/
│   ├── app.py             # Streamlit deployment app
│   └── requirements.txt   # Python dependencies
├── data/
│   ├── raw/               # Store original datasets here (e.g., train, val, test)
│   └── processed/         # Processed data
├── models/
│   ├── saved_models/      # .h5 models saved during training
│   ├── optimized/         # Pruned and .tflite quantized models
│   └── logs/              # Accuracy/Loss plots and Confusion Matrices
├── notebooks/             # For exploratory analysis
├── paper/
│   └── research_paper.md  # Academic paper components
└── src/
    ├── data_processing.py # Image generators and class weights
    ├── models.py          # Model architecture definitions
    ├── train.py           # Training pipeline
    ├── evaluate.py        # Model evaluation and metrics
    └── optimize.py        # Export to TFLite and benchmarking
```

## Setup & Installation

1. **Install dependencies:**
```bash
pip install -r app/requirements.txt
```

2. **Prepare Data:**
Place your dataset (e.g., Chest X-Ray) in `data/raw/` organized by class subfolders:
```
data/raw/
  train/
    NORMAL/
    PNEUMONIA/
  val/
    NORMAL/
    PNEUMONIA/
  test/
    NORMAL/
    PNEUMONIA/
```

## Usage Pipeline

**1. Train the Model**
Choose the model architecture (`custom_cnn`, `mobilenetv2`, `efficientnet_lite`):
```bash
python src/train.py --model efficientnet_lite --train_dir data/chest_xray/train --val_dir data/chest_xray/val --epochs 5
```

**2. Evaluate the Model**
Visualize performance on the test set:
```bash
python src/evaluate.py --model_path models/saved_models/best_mobilenetv2.h5 --test_dir data/raw/test
```
*Outputs confusion matrix and ROC curves to `models/logs/`*.

**3. Optimize for Edge Devices (TFLite Export)**
Apply pruning and quantization to reduce size (<20MB) and ensure inference under 1s:
```bash
python src/optimize.py --model_path models/saved_models/best_mobilenetv2.h5
```

**4. Deploy with Streamlit**
Run the inference application locally:
```bash
cd app
streamlit run app.py
```
