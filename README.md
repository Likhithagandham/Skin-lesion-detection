# 🔬 Skin Lesion Detection with YOLO + OpenCV

An AI-powered skin lesion detection system combining **YOLOv8 object detection** with **OpenCV-based ABCDE criteria analysis** for educational purposes.
Application link : https://skin-lesion-detection.streamlit.app/

![Python](https://img.shields.io/badge/Python-3.8-blue)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Ultralytics-purple)
![OpenCV](https://img.shields.io/badge/OpenCV-4.x-green)
![License](https://img.shields.io/badge/License-Educational-orange)

---

## 📋 Project Overview

This project demonstrates the application of deep learning and computer vision techniques for skin lesion detection and analysis. It uses:

- **YOLO (You Only Look Once)** for real-time lesion detection and classification
- **OpenCV** for implementing dermatological ABCDE criteria analysis
- **Transfer Learning** on pre-trained YOLOv8 weights

### 🎯 Objectives
- Detect and localize skin lesions in dermoscopic images
- Classify lesions into 4 categories
- Analyze lesions using ABCDE criteria (Asymmetry, Border, Color, Diameter, Evolution)

---

## 🏥 Dataset

**Source:** HAM10000 (Human Against Machine with 10,000 training images)

**Classes (4):**
- `mel` - Melanoma (malignant)
- `nv` - Melanocytic nevi / benign moles
- `bcc` - Basal cell carcinoma (malignant)
- `bkl` - Benign keratosis

**Annotation:**
- 400 images manually annotated using Label Studio
- Bounding boxes for lesion localization
- Split: 70% train / 15% validation / 15% test

---

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| **mAP50** | 69.8% |
| **mAP50-95** | 37.5% |
| **Precision** | 68.1% |
| **Recall** | 72.2% |

**Training Details:**
- Model: YOLOv8n (nano)
- Epochs: 50
- Batch Size: 16
- Image Size: 640x640
- Hardware: Google Colab (Tesla T4 GPU)
- Training Time: ~45 minutes

---

## 🔧 Technical Implementation

### YOLO Detection Pipeline
```python
from ultralytics import YOLO

# Load trained model
model = YOLO('trained_model/weights/best.pt')

# Detect lesions
results = model('test_image.jpg')
```

### OpenCV ABCDE Analysis
The system analyzes detected lesions using dermatological criteria:

- **A - Asymmetry:** Compares left/right halves using pixel-wise differences
- **B - Border Irregularity:** Measures edge smoothness using Canny edge detection
- **C - Color Variation:** Counts unique hues in HSV color space
- **D - Diameter:** Measures lesion dimensions in pixels
- **E - Evolution:** Framework for time-series analysis (future work)

---

## 🚀 Installation & Usage

### Prerequisites
```bash
pip install ultralytics opencv-python numpy pandas
```

### Training
```bash
python train_skin_lesion.py
```

### Testing
```bash
python test_model.py
```

### ABCDE Analysis
```bash
python opencv_analysis.py
```

---

## 📁 Project Structure
```
skin_lesion_dataset/
├── data.yaml                      # Dataset configuration
├── train_skin_lesion.py          # Training script
├── test_model.py                 # Evaluation script
├── opencv_analysis.py            # ABCDE criteria analysis
├── organize_images.py            # Dataset organization
├── split_dataset.py              # Train/val/test split
├── yolo_dataset/
│   └── labels/                   # YOLO format annotations
├── trained_model/                # Training results
│   ├── results.png               # Training curves
│   ├── confusion_matrix.png      # Classification results
│   └── val_batch*_pred.jpg       # Validation predictions
├── opencv_analysis_results/      # ABCDE analysis outputs
└── PROJECT_SUMMARY.md            # Detailed documentation
```

---

## 📈 Results

### Sample Detections

The model successfully detects and classifies skin lesions with confidence scores and ABCDE analysis:
```
📷 Image: test_image.jpg
   Lesion 1: bcc (conf: 0.67)
   ├─ Asymmetry Score: 36.93
   ├─ Border Irregularity: 95.57
   ├─ Color Variation: 43 unique hues
   ├─ Color Variance: 4423.72
   └─ Diameter: 361 pixels
```

### Training Visualizations

See `trained_model/` folder for:
- Training/validation loss curves
- Precision-Recall curves
- Confusion matrix
- Sample predictions with ground truth

---

## ⚠️ Disclaimer

**This is an EDUCATIONAL project and NOT a medical diagnostic tool.**

- Not intended to replace professional dermatological examination
- Should not be used for clinical decision-making
- Always consult qualified healthcare professionals for medical advice
- Intended for learning computer vision and AI techniques

---

## 🛠️ Technologies Used

- **Python 3.8**
- **YOLOv8** (Ultralytics)
- **OpenCV** (cv2)
- **Label Studio** (annotation)
- **Google Colab** (GPU training)
- **NumPy & Pandas** (data processing)

---

## 📚 References

- [HAM10000 Dataset](https://www.kaggle.com/datasets/kmader/skin-cancer-mnist-ham10000)
- [Ultralytics YOLOv8 Documentation](https://docs.ultralytics.com/)
- [ABCDE Rule for Melanoma Detection](https://www.aad.org/public/diseases/skin-cancer/find/at-risk/abcdes)

---

## 📝 Future Improvements

- [ ] Expand to all 7 lesion classes
- [ ] Implement temporal analysis for Evolution criterion
- [ ] Add segmentation masks for precise lesion boundaries
- [ ] Deploy as web application
- [ ] Increase dataset size for better generalization

---

## 👤 Author

**Likhitha Gandham**

- GitHub: [@Likhithagandham](https://github.com/Likhithagandham)
- Project: [Skin-lesion-detection](https://github.com/Likhithagandham/Skin-lesion-detection)

---

## 📄 License

This project is for **educational purposes only**. Dataset attribution goes to HAM10000 creators.

---

⭐ If you find this project helpful, please consider giving it a star!
