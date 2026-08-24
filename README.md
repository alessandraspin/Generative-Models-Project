# Universal Attribution of Generative Models (AEROBLADE + CLIP)

This project implements a hybrid pipeline for the origin attribution of AI-generated images, specifically addressing the **Open-Set Recognition** problem (identifying known generators while rejecting unseen ones).

The system extracts two types of features:
1. **Semantic Features:** Via the `CLIP` image encoder (ViT-L/14).
2. **Reconstruction Artifacts:** Via a pool of pre-trained Autoencoders, measuring perceptual distance (`LPIPS`) and pixel-level error (`MSE`).

## 📊 Pipeline Overview

```mermaid
graph TD
    A[Input Image] --> B[CLIP ViT-L/14]
    A --> C[Autoencoder Pool]
    
    B -->|512-dim Vector| D(Feature Fusion)
    C -->|LPIPS + MSE Errors| D
    
    D --> E[Standard Scaler]
    E --> F[Logistic Regression Classifier]
    
    F --> G{Confidence > Threshold?}
    G -->|Yes| H[Predict Known Generator: Wukong, Midjourney, etc.]
    G -->|No| I[Reject as UNKNOWN]
```

## ⚙️ Setup and Installation

Ensure you have Python 3.9+ and a virtual environment (Conda is recommended). Clone the repository and install the dependencies:

```bash
git clone [https://github.com/your-username/Generative-Models-Project.git](https://github.com/your-username/Generative-Models-Project.git)
cd Generative-Models-Project
pip install -r requirements.txt
```

## 🚀 Usage

The dataset used is a sub-sample of *GenImage* and is downloaded **automatically** in streaming mode by the code.
The `dataset/` and `features_cache/` folders in the root directory act as placeholders and will be populated automatically when running the script.

To start extraction, training, and evaluation:

```bash
# Optional: If you have an HF Token, set it to speed up the download
export HF_TOKEN="your_token_here"

python aero_universal_attribution_simple_pipeline_v2.py
```

The results (confusion matrix, ROC curves, histograms, and the official metrics table) will be automatically saved in the `results/` folder.