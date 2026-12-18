# Industrial Surface Defect Classification Using Machine Learning

A machine learning project for classifying steel surface defects using the **NEU Surface Defect Database (NEU-CLS)**. This project performs image preprocessing, HOG feature extraction, comparison of seven classical machine learning algorithms, PCA-based dimensionality reduction, and K-Means clustering. It is developed as part of the **M.Tech Machine Learning Techniques** assignment. fileciteturn0file0L27-L46

---

## Features

- Image preprocessing using OpenCV
- HOG (Histogram of Oriented Gradients) feature extraction
- Seven Machine Learning classifiers:
  - Logistic Regression
  - Support Vector Machine (RBF)
  - K-Nearest Neighbors
  - Decision Tree
  - Random Forest
  - Gaussian Naive Bayes
  - Gradient Boosting
- PCA for dimensionality reduction
- K-Means clustering
- Performance comparison using:
  - Accuracy
  - Precision
  - Recall
  - F1-Score
  - Confusion Matrix
  - ARI
  - NMI

---

## Dataset

Dataset: **NEU Surface Defect Database (NEU-CLS)**

The dataset contains six defect classes:

```
crazing
inclusion
patches
pitted_surface
rolled-in_scale
scratches
```

Place the dataset inside:

```
dataset/
└── NEU-CLS/
    ├── crazing/
    ├── inclusion/
    ├── patches/
    ├── pitted_surface/
    ├── rolled-in_scale/
    └── scratches/
```

fileciteturn0file0L50-L87

---

## Project Structure

```text
NEU_Industrial_Defect_ML/
│
├── dataset/
│   └── NEU-CLS/
│       ├── crazing/
│       ├── inclusion/
│       ├── patches/
│       ├── pitted_surface/
│       ├── rolled-in_scale/
│       └── scratches/
│
├── notebooks/
│   ├── Industrial_Surface_Defect_Classification.ipynb
│   └── .ipynb_checkpoints/
│
├── reports/
│
├── results/
│   ├── figures/
│   │   ├── confusion_matrix.png
│   │   ├── kmeans_cluster_distribution.png
│   │   ├── model_accuracy_comparison.png
│   │   └── pca_explained_variance.png
│   │
│   ├── models/
│   │   ├── hyperparameter_comparison.csv
│   │   ├── kmeans_contingency_table.csv
│   │   ├── model_comparison_results.csv
│   │   └── pca_results.csv
│
├── src/
│   └── Industrial_Surface_Defect_Classification.py
│
├── venv/                 # Virtual Environment (ignored by Git)
│
├── .gitignore
├── README.md
└── requirements.txt
```

# Requirements

- Python 3.10+
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Scikit-image
- Seaborn

---

# Installation

## Clone the repository

```bash
git clone https://github.com/2200031725cser/NEU_Industrial_Defect_ML.git
cd NEU_Industrial_Defect_ML
```

---

## Create Virtual Environment

### Windows

```powershell
python -m venv venv
venv\Scripts\activate
```

### Linux / Ubuntu / Kali

```bash
python3 -m venv venv
source venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

or

```bash
pip install numpy pandas matplotlib opencv-python scikit-image scikit-learn seaborn jupyter
```

---

# Running the Project

## Launch Jupyter Notebook

```bash
jupyter notebook
```

Open:

```
notebooks/Industrial_Defect_Classification.ipynb
```

Run all cells.

---

## Run Python Scripts

Image preprocessing

```bash
python src/preprocessing.py
```

Feature extraction

```bash
python src/feature_extraction.py
```

Train classifiers

```bash
python src/classifiers.py
```

PCA analysis

```bash
python src/pca_analysis.py
```

K-Means clustering

```bash
python src/kmeans.py
```

---

# Models Implemented

- Logistic Regression
- Support Vector Machine (RBF)
- KNN
- Decision Tree
- Random Forest
- Gaussian Naive Bayes
- Gradient Boosting

---

# Evaluation Metrics

- Accuracy
- Precision
- Recall
- F1 Score
- Confusion Matrix
- ARI
- NMI

---

# Results

The project compares seven classical machine learning models on the NEU Surface Defect dataset using HOG features. PCA is applied for dimensionality reduction, and K-Means clustering is evaluated using ARI and NMI scores. fileciteturn0file0L91-L128

---

# Technologies Used

- Python
- OpenCV
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- Scikit-image
- Jupyter Notebook

---

# Author

**Balla Mahesh**

GitHub:
https://github.com/2200031725cser

LinkedIn:
https://www.linkedin.com/in/balla-mahesh-b3066831b/

---
