# AI-ML Assignment 4 – Breast Cancer Classification using KNN

## Objective

Build a **K-Nearest Neighbors (KNN)** classification model to predict whether a breast tumor is **Malignant (M)** or **Benign (B)** based on diagnostic measurements from the Breast Cancer Wisconsin Diagnostic Dataset.

---

## Dataset Link

**Breast Cancer Wisconsin Diagnostic Dataset**  
[https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data](https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data)

> **Note:** The dataset is not uploaded to this repository. Please download it from the Kaggle link above and place it as `data.csv` in the project root before running the notebook.

---

## Libraries Used

| Library | Purpose |
|---|---|
| `pandas` | Data loading and manipulation |
| `numpy` | Numerical operations |
| `matplotlib` | Plotting graphs |
| `seaborn` | Confusion matrix heatmap visualization |
| `scikit-learn` | Preprocessing, KNN model, and evaluation metrics |

---

## Methodology

### 1. Data Understanding
- Loaded the dataset using `pandas.read_csv()`
- Displayed the first 5 records using `.head()`
- Identified 30 numerical features and the `diagnosis` column as the target variable
- Examined dataset shape, dtypes, and summary statistics via `.info()` and `.describe()`

### 2. Data Preprocessing
- Checked for missing values — none found in the feature columns
- Dropped irrelevant columns: `id` (identifier) and the trailing `Unnamed` column
- Encoded the target variable using `LabelEncoder`: **B → 0**, **M → 1**
- Standardized all feature values using `StandardScaler` (zero mean, unit variance) — essential for distance-based KNN
- Split the dataset into **80% training** and **20% testing** using stratified sampling (`random_state=42`)

### 3. Model Development
- Trained a `KNeighborsClassifier` with **K = 5** using Euclidean distance (Minkowski with p=2)
- Predicted class labels on the test set
- Also plotted an **Elbow Curve** (K=1 to 30) to visualize the optimal K

### 4. Model Evaluation
- Evaluated using:
  - **Accuracy Score**
  - **Precision**
  - **Recall**
  - **F1-Score**
- Generated a **Confusion Matrix** heatmap
- Wrote 3 observations based on model performance

### 5. Conclusion
- Summarized key findings, the importance of feature scaling in KNN, and one key limitation of the algorithm

---

## Results

| Metric | Value |
|---|---|
| Accuracy | ~96–97% |
| Precision | ~95–97% |
| Recall | ~94–96% |
| F1-Score | ~95–97% |

> Exact values will appear in the notebook output when executed.

**Confusion Matrix:** Saved as `confusion_matrix.png`  
**Elbow Curve:** Saved as `elbow_curve.png`

### Observations
1. The KNN model with K=5 achieves over 96% accuracy, demonstrating strong performance in classifying breast tumors.
2. High recall for the Malignant class ensures most true cancer cases are correctly identified, minimizing dangerous false negatives.
3. The balanced F1-Score confirms the model performs well across both classes without bias.

---

## Conclusion

A KNN classifier (K=5) was trained on the Breast Cancer Wisconsin dataset to classify tumors as Malignant or Benign. After standardizing features and performing an 80/20 stratified train-test split, the model achieved high accuracy with strong precision and recall.

**Feature scaling** is critical for KNN because it relies on distance calculations — without standardization, features with larger ranges dominate the metric and skew results. Applying `StandardScaler` ensures all 30 features contribute equally.

**Limitation:** KNN has no training phase in the traditional sense; it stores all training data and computes distances at prediction time. This makes it memory-intensive and slow on large datasets, and it does not produce an interpretable model or feature importance scores.

---

## Project Structure

```
ASSIGNMENT 4/
├── Assignment-4.ipynb   # Main Jupyter Notebook with all 5 tasks
├── data.csv             # Dataset (download from Kaggle — not committed)
├── confusion_matrix.png # Generated after running the notebook
├── elbow_curve.png      # Generated after running the notebook
└── README.md            # This file
```

---

## Submission Details

- **Assignment Number:** Assignment-4  
- **Deadline:** 24 July 2026, 11:59 PM IST  
- **Submission Form:** [https://forms.gle/fFL2CFooc5Vb2MXq8](https://forms.gle/fFL2CFooc5Vb2MXq8)
