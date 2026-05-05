# Real-Time Face Mask Detection using YOLO and PyTorch

This project implements a real-time face mask detection system using a hybrid deep learning pipeline. It combines YOLO for object detection and a pretrained ResNet18 model in PyTorch for classification. The system processes live webcam input and displays predictions with bounding boxes and confidence scores.

---

## Overview

This project demonstrates:

- Real-time video processing using OpenCV  
- Object detection using YOLO (Ultralytics)  
- Image classification using PyTorch (ResNet18 with transfer learning)  
- Hybrid detection-classification pipeline  
- Modular and production-style code structure  

---

## Pipeline

Webcam Frame → YOLO Detection → Crop Region → CNN Classification → Display Result

---

## Project Structure

real-time-face-mask-detection-yolo-pytorch/

model.py            # CNN model (ResNet18 transfer learning)  
utils.py            # Training and evaluation utilities  
main.py             # Model training pipeline  
app.py              # FastAPI deployment (optional)  
webcam_face.py      # Real-time detection script  
README.md  

---

## Model Details

### Detection Model
- YOLOv8 (Ultralytics)
- Used for detecting regions of interest (faces/persons)

### Classification Model
- ResNet18 (pretrained on ImageNet)
- Fine-tuned for mask classification:
  - with_mask  
  - without_mask  

---

## Features

- Real-time webcam inference  
- Bounding box visualization  
- Class prediction with confidence score  
- GPU acceleration (if available)  
- Modular architecture for easy extension  

---

## Installation

### 1. Clone the repository

git clone https://github.com/your-username/real-time-face-mask-detection-yolo-pytorch.git  
cd real-time-face-mask-detection-yolo-pytorch  

---

### 2. Create virtual environment

python3 -m venv .venv  
source .venv/bin/activate  

---

### 3. Install dependencies

pip install torch torchvision opencv-python pillow ultralytics  

---

## Dataset

You can use the following dataset:

https://www.kaggle.com/datasets/prashantycode/face-mask-dataset/

### Dataset Structure

data/
├── train/
│   ├── with_mask/
│   ├── without_mask/
│
├── val/
│   ├── with_mask/
│   ├── without_mask/

---

## Training

python3 main.py  

This will generate a trained model file:

model.pth  

---

## Run Real-Time Detection

python3 webcam_face.py  

Press 'q' to exit the webcam window.

---

## Output

- Real-time bounding boxes  
- Mask classification label  
- Confidence score  

Example:

with_mask (92.4%)  
without_mask (87.1%)  

---

## Notes

- YOLO detects objects, not specifically faces.  
- You may filter detections (e.g., only 'person' class) for better results.  
- Ensure transform used in inference matches training pipeline.  

---

## Future Improvements

- Replace YOLO with face-specific detector  
- Add multi-class support (incorrect mask usage)  
- Deploy as web application  
- Add tracking for multiple faces  
- Optimize FPS for performance  

---

## Learnings

- Integration of detection and classification models  
- Real-time computer vision pipeline design  
- Transfer learning for efficient model training  
- Model deployment and inference optimization  

---

## Author

Prashant Yadav  

---

## Acknowledgment

Developed as part of a structured deep learning roadmap focusing on real-world applications and deployment.
