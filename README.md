---
title: SurfaceGuard AI
sdk: gradio
app_file: app.py
pinned: false
---
# SurfaceGuard AI: Industrial Surface Anomaly Segmentation

Aashish - Roll No: 23f3001835

Gradio demo for the Kaggle competition. A U-Net with an ImageNet-pretrained ResNet-34 encoder (input upsampled 1.5x)
segments four defect types (defect_a to defect_d) on 128 x 800 grayscale surface images.
Per-class threshold, minimum-area and minimum-peak rules clean the masks, with optional 4-flip test-time augmentation.

Files: app.py (interface and prediction), model.safetensors (weights), config.json (architecture, labels, post-processing),
preprocessor_config.json (input size and normalisation), requirements.txt, samples/ (training-set images).

Run locally:
    pip install -r requirements.txt
    python app.py

Run with a temporary public link (for example in Colab):
    SHARE=1 python app.py

The competition submission averaged 9 models (public score 0.67736). This demo uses one of them to stay light enough to host.

Launch (Colab):

!git clone https://github.com/<your-username>/surfaceguard-ai-demo.git

%cd surfaceguard-ai-demo

!pip install -q -r requirements.txt

!SHARE=1 python app.py
