# Orange Spoilage Detection using Deep Learning and OpenCV

## Project Overview

This project detects and classifies defects in oranges using Computer Vision techniques. Two different approaches are implemented:

1. Convolutional Neural Network (CNN) using TensorFlow/Keras
2. Classical Image Processing using OpenCV

The objective is to classify oranges into four categories and calculate the spoilage percentage of defective fruits.

---

## Dataset

The dataset contains images belonging to four classes:

- Fresh
- Blackspot
- Canker
- Grenning

### Dataset Summary

| Class | Number of Images |
|--------|-----------------:|
| Blackspot | 184 |
| Canker | 179 |
| Fresh | 281 |
| Grenning | 347 |

**Total Images : 991**

**Total Classes : 4**

All images were resized to **224 × 224** before training.

---

## Technologies Used

- Python
- TensorFlow
- Keras
- OpenCV
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## Project Structure

```
Orange_project/
│
├── dataset/
│   ├── train/
│   └── test/
│
├── outputs/
│   ├── accuracy.png
│   ├── loss.png
│   ├── confusion_matrix.png
│   ├── classical_detection.png
│   ├── classical_result.png
│   └── spoilage.png
│
├── dataset_analysis.py
├── cnn_model.py
├── classical_model.py
├── spoilage.py
├── predict.py
├── orange_classifier.keras
├── dataset_summary.csv
└── README.md
```

---

## Methodology

### 1. Dataset Analysis

- Counted the number of images in each class.
- Generated dataset summary.
- Visualized class distribution.

### 2. CNN-Based Classification

- Image resizing (224 × 224)
- Data augmentation
- Three Convolution layers
- MaxPooling layers
- Dense layer with Dropout
- Softmax output layer

Optimizer:
- Adam

Loss Function:
- Categorical Crossentropy

Epochs:
- 10

### 3. Classical Image Processing

- Read image using OpenCV
- Convert RGB image to HSV color space
- Apply thresholding to detect defective regions
- Perform morphological operations
- Detect contours
- Calculate spoilage percentage

### 4. Prediction

The trained CNN model predicts the defect class of a new orange image and provides the prediction confidence.

---

## Results

### CNN Model Performance

| Metric | Value |
|---------|-------|
| Accuracy | 97% |
| Precision | 97% |
| Recall | 97% |
| F1-Score | 97% |

Classification Report:

| Class | Precision | Recall | F1-Score |
|--------|----------:|-------:|---------:|
| Blackspot | 1.00 | 0.86 | 0.93 |
| Canker | 0.88 | 1.00 | 0.94 |
| Fresh | 1.00 | 1.00 | 1.00 |
| Grenning | 1.00 | 1.00 | 1.00 |

Overall Accuracy: **97%**

---

## Classical Image Processing Result

Spoilage Percentage:

- Total Pixels: **160000**
- Spoiled Pixels: **13581**
- Spoilage Percentage: **8.49%**

---

## Sample Prediction

```
Prediction : fresh
Confidence : 100.00%
```

---

## Generated Outputs

The project generates:

- Dataset Summary CSV
- Dataset Distribution Graph
- Training Accuracy Graph
- Training Loss Graph
- Confusion Matrix
- Classical Defect Detection Image
- Spoilage Percentage Image

---

## How to Run

### Activate Virtual Environment

```
venv\Scripts\activate
```

### Dataset Analysis

```
python dataset_analysis.py
```

### Train CNN Model

```
python cnn_model.py
```

### Classical Image Processing

```
python classical_model.py
```

### Calculate Spoilage Percentage

```
python spoilage.py
```

### Predict a New Image

```
python predict.py
```

---

## Future Improvements

- Increase dataset size
- Improve class balance
- Implement lightweight deep learning models (MobileNet/EfficientNet)
- Develop a real-time mobile application
- Deploy the model as a web application

---

## Conclusion

The project successfully classifies oranges into four defect categories using a CNN model with an overall accuracy of **97%**. The OpenCV-based approach effectively identifies spoiled regions and estimates the spoilage percentage (**8.49%** for the tested sample). Combining deep learning with classical image processing provides both accurate classification and visual analysis of fruit defects.

---

## Author

**Harshita Jeetendra Bhute**

B.Tech – Computer Science Engineering (Data Science)

Dayananda Sagar University