# 🚦 Traffic Sign Recognition using Deep Learning

An advanced Traffic Sign Recognition system built using Deep Learning and Convolutional Neural Networks (CNN).

The project uses the German Traffic Sign Recognition Benchmark (GTSRB) dataset containing 43 different traffic sign classes.

The trained model can classify traffic sign images and is deployed as an interactive Streamlit web application.

---

## 📌 Project Overview

Traffic Sign Recognition is an important computer vision problem used in intelligent transportation systems and autonomous driving applications.

In this project, a CNN-based deep learning model is trained to recognize 43 different categories of German traffic signs.

The project includes:

- Exploratory Data Analysis
- Image preprocessing
- Custom CNN development
- Improved CNN architecture
- Transfer Learning experimentation
- Model comparison
- Error analysis
- Final test evaluation
- Real-time image prediction
- Streamlit deployment

---

## 🎯 Objectives

- Build an image classification model for traffic signs
- Recognize 43 different traffic sign classes
- Compare multiple deep learning approaches
- Analyze model errors and confusion between classes
- Build a real-time prediction application
- Deploy the final model using Streamlit

---

## 📂 Dataset

Dataset:

German Traffic Sign Recognition Benchmark (GTSRB)

The dataset contains:

- 43 traffic sign classes
- Training images
- Test images
- Class labels
- Traffic sign metadata

Dataset structure:

```text
GTSRB/
├── Train/
├── Test/
├── Meta.csv
├── Train.csv
└── Test.csv
```

# Technologies Used
- Python 
- Tensorflow/Keras
- Pandas
- Numpy
- Matplotlib
- Seaborn
- Pillow
- Scikit-Learn
- Streamlit


# Project Workflow

GTSRB Dataset
                       │
                       ▼
              Data Exploration
                       │
                       ▼
             Image Preprocessing
                       │
                       ▼
          Resize Images to 64×64
                       │
                       ▼
             Pixel Normalization
                       │
                       ▼
          Train / Validation Split
                       │
                       ▼
               Baseline CNN
                       │
                       ▼
             Improved CNN V2
                       │
                       ▼
              MobileNetV2
                       │
                       ▼
            Fine-Tuned Model
                       │
                       ▼
             Model Comparison
                       │
                       ▼
              Error Analysis
                       │
                       ▼
          Final Test Evaluation
                       │
                       ▼
            Best CNN V2 Model
                       │
                       ▼
          Prediction System
                       │
                       ▼
           Streamlit Web App

# Application Workflow

Upload Traffic Sign Image
          ↓
      Image Preview
          ↓
    Analyze Traffic Sign
          ↓
       CNN V2 Model
          ↓
     Traffic Sign Class
          ↓
     Confidence Score
          ↓
      Top-3 Results

# Run Streamlit Application

python -m streamlit run app.py
