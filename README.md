# 💳 Credit Card Fraud Detection Using Machine Learning

## 📌 Project Overview

The Credit Card Fraud Detection System is a Machine Learning project developed to identify fraudulent credit card transactions from genuine transactions. The system analyzes transaction data and predicts whether a transaction is legitimate or fraudulent using a Random Forest Classifier.

This project addresses the challenge of highly imbalanced financial transaction datasets by applying SMOTE (Synthetic Minority Over-sampling Technique) to improve fraud detection performance.

---

# 🎯 Objectives

* Detect fraudulent credit card transactions accurately.
* Reduce financial losses caused by credit card fraud.
* Handle imbalanced datasets effectively using SMOTE.
* Evaluate model performance using classification metrics.
* Visualize fraud patterns and feature importance.
* Build a deployable fraud detection model.

---

# 📂 Project Structure

```text
creditcard/
│
├── credit.py
├── creditcard.csv
│
├── images/
│   ├── class_distribution.png
│   ├── confusion_matrix.png
│   └── feature_importance.png
│
├── models/
│   └── fraud_detection_model.pkl
│
└── README.md
```

---

# 📊 Dataset Information

Dataset Source: Kaggle Credit Card Fraud Detection Dataset

### Dataset Characteristics

* Total Transactions: 284,807
* Genuine Transactions: 284,315
* Fraudulent Transactions: 492
* Features: 30
* Target Variable: Class

### Target Variable

| Class | Meaning                |
| ----- | ---------------------- |
| 0     | Genuine Transaction    |
| 1     | Fraudulent Transaction |

---

# 🛠 Technologies Used

### Programming Language

* Python

### Libraries

* Pandas
* NumPy
* Matplotlib
* Seaborn
* Scikit-Learn
* Imbalanced-Learn (SMOTE)
* Joblib

---

# 🔄 Project Workflow

## Step 1: Data Collection

* Download the dataset from Kaggle.
* Store the dataset as `creditcard.csv`.

## Step 2: Data Preprocessing

* Load dataset.
* Verify dataset structure.
* Check missing values.
* Analyze class distribution.

## Step 3: Feature Engineering

* Separate features and target variable.
* Scale Amount and Time columns using StandardScaler.

## Step 4: Train-Test Split

Dataset is divided into:

* Training Data: 80%
* Testing Data: 20%

## Step 5: Handling Imbalanced Data

SMOTE is applied only on the training dataset to balance fraud and non-fraud transactions.

## Step 6: Model Training

Random Forest Classifier is trained using:

* Number of Trees: 200
* Maximum Depth: 15

## Step 7: Model Evaluation

The following metrics are used:

* Accuracy
* Precision
* Recall
* F1-Score
* Confusion Matrix

## Step 8: Visualization

The project generates:

1. Class Distribution Graph
2. Confusion Matrix Heatmap
3. Feature Importance Chart

## Step 9: Model Saving

The trained model is saved as:

```text
models/fraud_detection_model.pkl
```

---

# 🤖 Machine Learning Model

### Algorithm Used

Random Forest Classifier

### Why Random Forest?

* High accuracy
* Handles large datasets efficiently
* Reduces overfitting
* Works well for classification problems
* Provides feature importance scores

---

# 📈 Model Performance

Example Results:

* Accuracy: 99.91%
* Fraud Recall: 87%
* Fraud Precision: 68%
* High fraud detection capability

Performance may vary slightly depending on system configuration and dataset split.

---

# 📷 Generated Outputs

### Class Distribution

Shows the number of genuine and fraudulent transactions.

### Confusion Matrix

Displays actual vs predicted classifications.

### Feature Importance

Highlights the most influential features contributing to fraud detection.

---

# 🚀 How to Run the Project

## Step 1: Clone Repository

```bash
git clone <repository-link>
```

## Step 2: Open Project Folder

```bash
cd creditcard
```

## Step 3: Install Dependencies

```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib
```

## Step 4: Run Project

```bash
python credit.py
```

---

# 📋 Output Files

After execution, the following files will be generated:

```text
models/fraud_detection_model.pkl

images/class_distribution.png

images/confusion_matrix.png

images/feature_importance.png
```

---

# 🔮 Future Enhancements

* XGBoost Implementation
* LightGBM Model
* Deep Learning Fraud Detection
* Real-Time Transaction Monitoring
* Streamlit Web Application
* Fraud Probability Scoring
* REST API Deployment
* Cloud Deployment

---

# 👨‍💻 Author

Naveen Kumar

Machine Learning Project

Credit Card Fraud Detection System

---

# 📄 License

This project is developed for educational and academic purposes.
