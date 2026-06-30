# 🧠 Brain Tumor Detection & Classification

A deep learning project that classifies brain MRI scans into 4 tumor types using MobileNetV2 transfer learning with TensorFlow/Keras served via a Flask REST API.

![Training Results](training_results.png)

## 📌 Project Overview

| Detail | Info |
|--------|------|
| **Model** | MobileNetV2 (Transfer Learning) |
| **Framework** | TensorFlow / Keras |
| **Classes** | Glioma Meningioma No Tumor Pituitary |
| **Test Accuracy** | 86.06% |
| **Best Validation Accuracy** | 94.20% (epoch 12) |
| **Deployment** | Flask REST API |

## 🗂️ Project Structure

```
brain-tumor-classification/
├── dataset/
│   ├── Training/
│   │   ├── glioma/
│   │   ├── meningioma/
│   │   ├── notumor/
│   │   └── pituitary/
│   └── Testing/
│       └── ... (same structure)
├── templates/
│   └── index.html           # Web UI
├── brain_tumor_classification.ipynb  # Main notebook
├── app.py                   # Flask API
├── requirements.txt
├── setup_and_run.bat        # Windows one-click setup
├── training_results.png     # Accuracy/loss curves
├── confusion_matrix.png     # Evaluation results
├── best_model.h5            # Best checkpoint during training
└── brain_tumor_model.h5     # Final saved model
```

## ⚙️ Setup & Installation

### Step 1 - Get the Dataset
Download from Kaggle: [Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset)

Extract it into the `dataset/` folder following the structure above.

### Step 2 - Run Setup (Windows)
Double-click `setup_and_run.bat` or set up manually:
```bash
python -m venv brain_env
brain_env\Scripts\activate
pip install -r requirements.txt
jupyter notebook
```

### Step 3 - Train the Model
Open `brain_tumor_classification.ipynb` and run all cells top to bottom. Training runs for 15 epochs on CPU and took roughly 80 minutes in our run. The best checkpoint is saved automatically as `best_model.h5` and the final model as `brain_tumor_model.h5`.

### Step 4 - Run the Flask API
```bash
python app.py
```
Then open `http://localhost:5000` in your browser and upload a brain MRI image.

## 🧪 API Endpoint

**POST** `/predict`
```bash
curl -X POST -F "file=@mri_image.jpg" http://localhost:5000/predict
```
**Response format:**
```json
{
  "prediction": "glioma",
  "confidence": "91.20%",
  "probabilities": {
    "glioma": "91.20%",
    "meningioma": "5.30%",
    "notumor": "2.10%",
    "pituitary": "1.40%"
  }
}
```
Actual values depend on the uploaded image — this is just the response shape.

**GET** `/health` - returns model load status and the list of classes.

## 📊 Results

The model was trained for 15 epochs. Validation accuracy peaked at 94.20% at epoch 12 and the best weights from that epoch were restored before final evaluation.

| Metric | Score |
|--------|-------|
| Test Accuracy | 86.06% |
| Test Loss | 0.5318 |
| Best Val Accuracy | 94.20% |
| Model Size | ~14 MB |

### Per-Class Performance (Test Set)

| Class | Precision | Recall | F1-score | Support |
|-------|-----------|--------|----------|---------|
| Glioma | 0.94 | 0.71 | 0.81 | 400 |
| Meningioma | 0.81 | 0.75 | 0.78 | 400 |
| No Tumor | 0.92 | 0.99 | 0.96 | 400 |
| Pituitary | 0.80 | 0.99 | 0.89 | 400 |

The gap between validation accuracy (94.20%) and test accuracy (86.06%) suggests some overfitting to the validation split. Glioma and meningioma have the lowest recall and are the main source of misclassification — the model sometimes confuses these two with each other rather than with no-tumor or pituitary cases. See the confusion matrix below.

![Confusion Matrix](confusion_matrix.png)

## 🔮 Possible Improvements

- Unfreeze the last few MobileNetV2 layers and fine-tune at a low learning rate to close the train/test gap
- Add stronger augmentation or class-balanced sampling for glioma and meningioma
- Try a deeper backbone (EfficientNetB0 or ResNet50) and compare against MobileNetV2
- Add Grad-CAM visualization so predictions can be inspected visually

## 🔍 Model Architecture

```
MobileNetV2 (pretrained on ImageNet frozen)
    ↓
GlobalAveragePooling2D
    ↓
BatchNormalization → Dropout(0.3)
    ↓
Dense(256 relu)
    ↓
BatchNormalization → Dropout(0.3)
    ↓
Dense(128 relu)
    ↓
Dense(4 softmax)  ← Output: 4 tumor classes
```

## 🛠️ Tech Stack

- Python 3.10
- TensorFlow / Keras — model training
- MobileNetV2 — transfer learning backbone
- Flask — REST API
- scikit-learn — evaluation metrics
- OpenCV / Pillow — image preprocessing
- Matplotlib / Seaborn — visualization

## 📚 Dataset

[Brain Tumor MRI Dataset](https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset) by Masoud Nickparvar on Kaggle.

7023 MRI images across 4 classes (5600 training / 1600 testing) collected from figshare the SARTAJ dataset and Br35H.

## 👤 Author

**Salman Umar**
CS Undergraduate — COMSATS University Islamabad

LinkedIn: linkedin.com/in/salman-umar-17641228a
