import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns


# Load Dataset
df = pd.read_excel("Dataset for Data Analytics(1).xlsx.xlsx")

print("Dataset loaded successfully!")
print("Dataset Shape:", df.shape)


# Select Features and Target
features = [
    "Quantity",
    "UnitPrice",
    "ItemsInCart",
    "TotalPrice",
    "Product",
    "PaymentMethod",
    "ReferralSource"
]

X = df[features]
y = df["OrderStatus"]


# Define Feature Types
numerical_features = [
    "Quantity",
    "UnitPrice",
    "ItemsInCart",
    "TotalPrice"
]

categorical_features = [
    "Product",
    "PaymentMethod",
    "ReferralSource"
]


# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", "passthrough", numerical_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)
    ]
)


# Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# Create Random Forest Model
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", model)
    ]
)


# Train Model
pipeline.fit(X_train, y_train)

print("Model trained successfully!")


# Make Predictions
y_pred = pipeline.predict(X_test)


# Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", accuracy)
print("Accuracy Percentage:", round(accuracy * 100, 2), "%")


# Classification Report
print("\nClassification Report:")
print(classification_report(y_test, y_pred))


# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    xticklabels=pipeline.classes_,
    yticklabels=pipeline.classes_
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix - Order Status Classification")

plt.tight_layout()
plt.show()