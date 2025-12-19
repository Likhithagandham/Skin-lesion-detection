# Skin Lesion Detection with YOLO + OpenCV

## Project Overview
AI-powered skin lesion detection system for educational purposes, combining YOLO object detection with OpenCV-based ABCDE criteria analysis.

## Dataset
- **Source:** HAM10000 dermoscopy dataset
- **Classes:** 4 (Melanoma, Benign Nevus, Basal Cell Carcinoma, Benign Keratosis)
- **Annotated:** 400 images with bounding boxes
- **Split:** 70% train, 15% validation, 15% test

## Model Performance
- **Architecture:** YOLOv8n (transfer learning)
- **Training:** 50 epochs on Google Colab (Tesla T4 GPU)
- **mAP50:** 69.8%
- **Precision:** 68.1%
- **Recall:** 72.2%

## Technical Implementation

### YOLO Detection
- Detects and localizes skin lesions
- Classifies into 4 lesion types
- Real-time inference (~100ms/image)

### OpenCV Analysis (ABCDE Criteria)
- **Asymmetry:** Compares left/right halves
- **Border:** Measures edge irregularity using Canny detection
- **Color:** Counts unique hues and variance in HSV space
- **Diameter:** Measures bounding box dimensions
- **Evolution:** Framework ready for time-series analysis

## Key Files
- `data.yaml` - Dataset configuration
- `train_skin_lesion.py` - Training script
- `test_model.py` - Model evaluation
- `opencv_analysis.py` - ABCDE analysis implementation
- `trained_model/weights/best.pt` - Trained model weights

## Educational Use Only
⚠️ This is an educational tool, NOT a diagnostic device. Always consult medical professionals for skin lesion evaluation.

## Technologies Used
- Python 3.8
- Ultralytics YOLOv8
- OpenCV
- Label Studio
- Google Colab (GPU training)

## Results
Model successfully detects and analyzes skin lesions with ABCDE criteria visualization, suitable for educational demonstrations and further research.
