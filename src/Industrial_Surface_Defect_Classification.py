#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from collections import Counter

print("All libraries imported successfully!")


# In[2]:


# Step 2: Load the NEU-CLS dataset

DATASET_PATH = Path("../dataset/NEU-CLS")

class_mapping = {
    "Cr": "Crazing",
    "In": "Inclusion",
    "Pa": "Patches",
    "PS": "Pitted_surface",
    "RS": "Rolled-in_scale",
    "Sc": "Scratches"
}

images = []
labels = []
filenames = []

for file_path in sorted(DATASET_PATH.glob("*.bmp")):
    prefix = file_path.stem.split("_")[0]

    if prefix in class_mapping:
        image = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)

        if image is not None:
            image = cv2.resize(image, (128, 128))

            images.append(image)
            labels.append(class_mapping[prefix])
            filenames.append(file_path.name)

images = np.array(images)
labels = np.array(labels)

print("Dataset loaded successfully!")
print("Total images:", len(images))
print("Image dimensions:", images.shape)
print("Number of classes:", len(np.unique(labels)))

print("\nClass distribution:")
print(pd.Series(labels).value_counts().sort_index())


# In[3]:


# Step 3: Visualize one image from each class

class_names = sorted(np.unique(labels))

plt.figure(figsize=(15, 7))

for i, class_name in enumerate(class_names):
    index = np.where(labels == class_name)[0][0]

    plt.subplot(2, 3, i + 1)
    plt.imshow(images[index], cmap="gray")
    plt.title(class_name)
    plt.axis("off")

plt.suptitle("NEU-CLS Steel Surface Defect Samples", fontsize=16)
plt.tight_layout()
plt.show()


# In[4]:


# Step 4: Compare original and Gaussian filtered images

sample_index = 0

original_image = images[sample_index]

gaussian_image = cv2.GaussianBlur(
    original_image,
    (5, 5),
    0
)

plt.figure(figsize=(10, 4))

plt.subplot(1, 2, 1)
plt.imshow(original_image, cmap="gray")
plt.title("Original Image")
plt.axis("off")

plt.subplot(1, 2, 2)
plt.imshow(gaussian_image, cmap="gray")
plt.title("Gaussian Filtered Image")
plt.axis("off")

plt.tight_layout()
plt.show()


# In[5]:


# Step 5: Extract HOG features

from skimage.feature import hog

hog_features = []

for image in images:
    features = hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

    hog_features.append(features)

X = np.array(hog_features)
y = labels

print("HOG feature extraction completed!")
print("Feature matrix shape:", X.shape)
print("Target labels shape:", y.shape)


# In[6]:


# Step 6: Split dataset into training and testing sets

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("Dataset split completed!")
print("Training samples:", X_train.shape[0])
print("Testing samples:", X_test.shape[0])

print("\nTraining class distribution:")
print(pd.Series(y_train).value_counts().sort_index())

print("\nTesting class distribution:")
print(pd.Series(y_test).value_counts().sort_index())


# In[7]:


# Step 7: Standardize HOG features

from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Feature standardization completed!")
print("Training data shape:", X_train_scaled.shape)
print("Testing data shape:", X_test_scaled.shape)


# In[8]:


# Step 8.1: Import machine learning classifiers

from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.naive_bayes import GaussianNB

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import time

print("All seven classifiers imported successfully!")


# In[9]:


# Step 8.2: Define seven machine learning models

models = {
    "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),

    "SVM (RBF)": SVC(kernel="rbf", random_state=42),

    "KNN": KNeighborsClassifier(n_neighbors=5),

    "Decision Tree": DecisionTreeClassifier(random_state=42),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    ),

    "Gaussian Naive Bayes": GaussianNB(),

    "Gradient Boosting": GradientBoostingClassifier(random_state=42)
}

print("Seven models are ready for training:")
for model_name in models:
    print("-", model_name)


# In[10]:


# Step 8.3: Train and evaluate all seven classifiers

results = []

trained_models = {}

for name, model in models.items():

    print(f"\nTraining {name}...")

    start_time = time.time()

    model.fit(X_train_scaled, y_train)

    training_time = time.time() - start_time

    y_pred = model.predict(X_test_scaled)

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="macro")
    recall = recall_score(y_test, y_pred, average="macro")
    f1 = f1_score(y_test, y_pred, average="macro")

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1-Score": f1,
        "Training Time (seconds)": training_time
    })

    trained_models[name] = model

    print(f"{name} completed!")

results_df = pd.DataFrame(results)

print("\nAll models trained successfully!")


# In[11]:


# Step 8.4: Display model comparison table

results_df = results_df.sort_values(
    by="Accuracy",
    ascending=False
).reset_index(drop=True)

display(
    results_df.style.format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1-Score": "{:.4f}",
        "Training Time (seconds)": "{:.2f}"
    })
)


# In[12]:


print("X exists:", "X" in globals())
print("X_train_scaled exists:", "X_train_scaled" in globals())
print("models exists:", "models" in globals())
print("results exists:", "results" in globals())
print("results_df exists:", "results_df" in globals())


# In[13]:


display(results_df.sort_values(by="Accuracy", ascending=False))


# In[14]:


plt.figure(figsize=(12, 6))

sns.barplot(
    data=results_df.sort_values(by="Accuracy", ascending=False),
    x="Model",
    y="Accuracy"
)

plt.title("Accuracy Comparison of Seven ML Classifiers")
plt.xlabel("Machine Learning Models")
plt.ylabel("Accuracy")
plt.xticks(rotation=35)
plt.tight_layout()

plt.savefig("../results/figures/model_accuracy_comparison.png", dpi=300)
plt.show()


# In[15]:


results_df.to_csv(
    "../results/model_comparison.csv",
    index=False
)

print("Model comparison results saved successfully!")


# In[17]:


# Step 10: Generate confusion matrices for all seven models

from sklearn.metrics import ConfusionMatrixDisplay

class_order = sorted(np.unique(y_test))

fig, axes = plt.subplots(3, 3, figsize=(18, 16))
axes = axes.flatten()

for i, (name, model) in enumerate(trained_models.items()):

    y_pred = model.predict(X_test_scaled)

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=class_order
    )

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_order,
        yticklabels=class_order,
        ax=axes[i]
    )

    axes[i].set_title(name)
    axes[i].set_xlabel("Predicted Label")
    axes[i].set_ylabel("Actual Label")
    axes[i].tick_params(axis="x", rotation=45)
    axes[i].tick_params(axis="y", rotation=0)

for j in range(len(trained_models), len(axes)):
    axes[j].axis("off")

plt.suptitle("Confusion Matrices of Seven ML Classifiers", fontsize=18)
plt.tight_layout()

plt.savefig("../results/figures/confusion_matrices_all_models.png", dpi=300)
plt.show()



# In[18]:


# Step 11.1: Import hyperparameter tuning libraries

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

print("Hyperparameter tuning libraries imported successfully!")


# In[19]:


# Step 11.2: SVM hyperparameter tuning

svm_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", SVC(kernel="rbf"))
])

svm_param_grid = {
    "classifier__C": [0.1, 1, 10, 100],
    "classifier__gamma": ["scale", "auto", 0.001, 0.01]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

svm_grid = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=svm_param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

svm_grid.fit(X_train, y_train)

print("\nSVM tuning completed!")
print("Best parameters:", svm_grid.best_params_)
print("Best cross-validation accuracy:", svm_grid.best_score_)


# In[20]:


# Step 11.3: Gaussian Naive Bayes hyperparameter tuning

gnb_pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", GaussianNB())
])

gnb_param_grid = {
    "classifier__var_smoothing": np.logspace(-12, -6, 7)
}

gnb_grid = GridSearchCV(
    estimator=gnb_pipeline,
    param_grid=gnb_param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
    verbose=1
)

gnb_grid.fit(X_train, y_train)

print("\nGaussian Naive Bayes tuning completed!")
print("Best parameters:", gnb_grid.best_params_)
print("Best cross-validation accuracy:", gnb_grid.best_score_)


# In[21]:


# Step 11.4: Compare original and tuned classifiers

comparison_models = {
    "Original SVM": trained_models["SVM (RBF)"],
    "Tuned SVM": svm_grid.best_estimator_,
    "Original Gaussian NB": trained_models["Gaussian Naive Bayes"],
    "Tuned Gaussian NB": gnb_grid.best_estimator_
}

tuning_results = []

for name, model in comparison_models.items():

    if name.startswith("Original"):
        y_pred = model.predict(X_test_scaled)
    else:
        y_pred = model.predict(X_test)

    tuning_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="macro"),
        "Recall": recall_score(y_test, y_pred, average="macro"),
        "F1-Score": f1_score(y_test, y_pred, average="macro")
    })

tuning_results_df = pd.DataFrame(tuning_results)

print("Original vs Tuned Model Comparison")
display(tuning_results_df.round(4))


# In[22]:


# Step 12.1: Import PCA

from sklearn.decomposition import PCA

print("PCA imported successfully!")


# In[23]:


# Step 12.2: Apply PCA retaining 95% variance

pca = PCA(n_components=0.95, random_state=42)

X_train_pca = pca.fit_transform(X_train_scaled)
X_test_pca = pca.transform(X_test_scaled)

print("PCA completed successfully!")

print("Original number of features:", X_train_scaled.shape[1])
print("Reduced number of features:", X_train_pca.shape[1])

print("Explained variance ratio:",
      round(np.sum(pca.explained_variance_ratio_), 4))


# In[24]:


# Step 12.3: Train tuned classifiers on PCA features

pca_models = {
    "Tuned SVM + PCA": SVC(
        kernel="rbf",
        C=svm_grid.best_params_["classifier__C"],
        gamma=svm_grid.best_params_["classifier__gamma"]
    ),

    "Tuned Gaussian NB + PCA": GaussianNB(
        var_smoothing=gnb_grid.best_params_["classifier__var_smoothing"]
    )
}

pca_results = []

pca_trained_models = {}

for name, model in pca_models.items():

    print(f"\nTraining {name}...")

    start_time = time.time()

    model.fit(X_train_pca, y_train)

    training_time = time.time() - start_time

    y_pred = model.predict(X_test_pca)

    pca_results.append({
        "Model": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred, average="macro"),
        "Recall": recall_score(y_test, y_pred, average="macro"),
        "F1-Score": f1_score(y_test, y_pred, average="macro"),
        "Training Time (seconds)": training_time
    })

    pca_trained_models[name] = model

    print(f"{name} completed!")

pca_results_df = pd.DataFrame(pca_results)

print("\nPCA model training completed!")
display(pca_results_df.round(4))


# In[25]:


# Step 13.1: Import K-Means evaluation libraries

from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

print("K-Means libraries imported successfully!")


# In[26]:


# Step 13.2: Apply K-Means clustering

kmeans = KMeans(
    n_clusters=6,
    random_state=42,
    n_init=10
)

cluster_labels = kmeans.fit_predict(X_train_scaled)

print("K-Means clustering completed!")
print("Number of clusters:", len(np.unique(cluster_labels)))

print("\nCluster distribution:")
print(pd.Series(cluster_labels).value_counts().sort_index())


# In[27]:


# Step 13.3: Calculate ARI and NMI

ari_score = adjusted_rand_score(y_train, cluster_labels)

nmi_score = normalized_mutual_info_score(y_train, cluster_labels)

print("Clustering Evaluation Results")
print("--------------------------------")
print("Adjusted Rand Index (ARI):", round(ari_score, 4))
print("Normalized Mutual Information (NMI):", round(nmi_score, 4))


# In[28]:


# Step 13.4: Create contingency table

contingency_table = pd.crosstab(
    pd.Series(y_train, name="Actual Defect"),
    pd.Series(cluster_labels, name="K-Means Cluster")
)

display(contingency_table)

contingency_table.to_csv(
    "../results/kmeans_contingency_table.csv"
)

print("Contingency table saved successfully!")


# In[29]:


# Step 14.1: PCA explained variance visualization

plt.figure(figsize=(10, 5))

cumulative_variance = np.cumsum(pca.explained_variance_ratio_)

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance
)

plt.axhline(
    y=0.95,
    linestyle="--",
    label="95% Variance"
)

plt.xlabel("Number of Principal Components")
plt.ylabel("Cumulative Explained Variance")
plt.title("PCA Cumulative Explained Variance")
plt.legend()
plt.grid(True)

plt.tight_layout()

plt.savefig(
    "../results/figures/pca_explained_variance.png",
    dpi=300
)

plt.show()


# In[30]:


# Step 14.2: K-Means cluster distribution visualization

cluster_counts = pd.Series(cluster_labels).value_counts().sort_index()

plt.figure(figsize=(9, 5))

sns.barplot(
    x=cluster_counts.index,
    y=cluster_counts.values
)

plt.title("K-Means Cluster Distribution")
plt.xlabel("Cluster Number")
plt.ylabel("Number of Images")

plt.tight_layout()

plt.savefig(
    "../results/figures/kmeans_cluster_distribution.png",
    dpi=300
)

plt.show()


# In[31]:


# Step 15: Save final experimental results

results_df.to_csv(
    "../results/model_comparison.csv",
    index=False
)

tuning_results_df.to_csv(
    "../results/hyperparameter_comparison.csv",
    index=False
)

pca_results_df.to_csv(
    "../results/pca_results.csv",
    index=False
)

print("All experimental result tables saved successfully!")


# In[ ]:




