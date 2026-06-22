# ==========================================
# CREDIT CARD FRAUD DETECTION PROJECT
# ==========================================

import matplotlib
matplotlib.use("Agg")

import warnings
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

warnings.filterwarnings("ignore")

# ==========================================
# PROJECT PATHS
# ==========================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_PATH = BASE_DIR / "creditcard.csv"

MODELS_DIR = BASE_DIR / "models"
IMAGES_DIR = BASE_DIR / "images"

MODELS_DIR.mkdir(exist_ok=True)
IMAGES_DIR.mkdir(exist_ok=True)

# ==========================================
# LOAD DATASET
# ==========================================

print("=" * 50)
print("Loading Dataset...")
print("=" * 50)

if not DATASET_PATH.exists():
    raise FileNotFoundError(
        f"\nDataset not found:\n{DATASET_PATH}"
    )

print(f"\nDataset Found At:\n{DATASET_PATH}")

df = pd.read_csv(DATASET_PATH)

print("\nDataset Shape:", df.shape)

print("\nFirst 5 Rows:")
print(df.head())

# ==========================================
# DATASET INFORMATION
# ==========================================

print("\nDataset Information:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

# ==========================================
# CLASS DISTRIBUTION
# ==========================================

print("\nClass Distribution:")
print(df["Class"].value_counts())

plt.figure(figsize=(6, 4))
sns.countplot(x="Class", data=df)
plt.title("Fraud vs Non-Fraud Transactions")
plt.tight_layout()
plt.savefig(IMAGES_DIR / "class_distribution.png")
plt.close()

# ==========================================
# FEATURES & TARGET
# ==========================================

X = df.drop("Class", axis=1)
y = df["Class"]

print("\nFeatures Shape:", X.shape)
print("Target Shape:", y.shape)

# ==========================================
# TRAIN TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

# ==========================================
# SCALE FEATURES
# ==========================================

print("\nScaling Amount and Time...")

amount_scaler = StandardScaler()
time_scaler = StandardScaler()

X_train["Amount"] = amount_scaler.fit_transform(
    X_train[["Amount"]]
)

X_test["Amount"] = amount_scaler.transform(
    X_test[["Amount"]]
)

X_train["Time"] = time_scaler.fit_transform(
    X_train[["Time"]]
)

X_test["Time"] = time_scaler.transform(
    X_test[["Time"]]
)

# ==========================================
# APPLY SMOTE
# ==========================================

print("\nApplying SMOTE...")

smote = SMOTE(random_state=42)

X_train_resampled, y_train_resampled = smote.fit_resample(
    X_train,
    y_train
)

print("\nBalanced Class Distribution:")
print(y_train_resampled.value_counts())

print("\nResampled Training Shape:",
      X_train_resampled.shape)

# ==========================================
# MODEL TRAINING
# ==========================================

print("\nTraining Random Forest Model...")

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=15,
    random_state=42,
    n_jobs=-1
)

model.fit(
    X_train_resampled,
    y_train_resampled
)

print("Model Training Completed!")

# ==========================================
# PREDICTION
# ==========================================

y_pred = model.predict(X_test)

# ==========================================
# MODEL EVALUATION
# ==========================================

print("\n" + "=" * 50)
print("MODEL EVALUATION")
print("=" * 50)

accuracy = accuracy_score(y_test, y_pred)

print(f"\nAccuracy: {accuracy:.4f}")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# ==========================================
# CONFUSION MATRIX
# ==========================================

cm = confusion_matrix(y_test, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=["Normal", "Fraud"],
    yticklabels=["Normal", "Fraud"]
)

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.tight_layout()

plt.savefig(IMAGES_DIR / "confusion_matrix.png")
plt.close()

# ==========================================
# FEATURE IMPORTANCE
# ==========================================

feature_importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
})

feature_importance = feature_importance.sort_values(
    by="Importance",
    ascending=False
)

print("\nTop 10 Important Features:")
print(feature_importance.head(10))

plt.figure(figsize=(10, 6))

sns.barplot(
    data=feature_importance.head(10),
    x="Importance",
    y="Feature"
)

plt.title("Top 10 Important Features")
plt.tight_layout()

plt.savefig(IMAGES_DIR / "feature_importance.png")
plt.close()

# ==========================================
# SAVE MODEL
# ==========================================

MODEL_PATH = MODELS_DIR / "fraud_detection_model.pkl"

joblib.dump(model, MODEL_PATH)

print("\nModel Saved Successfully!")
print(f"Location: {MODEL_PATH}")

# ==========================================
# SAMPLE PREDICTION
# ==========================================

sample_transaction = X_test.iloc[[0]]

prediction = model.predict(sample_transaction)

print("\nSample Transaction Prediction:")

if prediction[0] == 1:
    print("⚠ Fraudulent Transaction")
else:
    print("✅ Legitimate Transaction")

# ==========================================
# PROJECT SUMMARY
# ==========================================

print("\n" + "=" * 50)
print("PROJECT COMPLETED SUCCESSFULLY")
print("=" * 50)

print("\nGenerated Files:")
print(f"✔ {MODEL_PATH}")
print(f"✔ {IMAGES_DIR / 'class_distribution.png'}")
print(f"✔ {IMAGES_DIR / 'confusion_matrix.png'}")
print(f"✔ {IMAGES_DIR / 'feature_importance.png'}")