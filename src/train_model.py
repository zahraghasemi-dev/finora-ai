import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score

# Load the dataset
data_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "synthetic_transactions.csv"
)

df = pd.read_csv(data_path)

# Define features and target
X = df[["merchant", "amount"]]
y = df["category"]

# Split the dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Preprocess features
preprocessor = ColumnTransformer(
    transformers=[
        (
            "merchant",
            OneHotEncoder(handle_unknown="ignore"),
            ["merchant"]
        ),
        ("amount", "passthrough", ["amount"])
    ]
)

# Create the machine learning pipeline
model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(
        n_estimators=100,
        random_state=42
    ))
])

# Train the model
model.fit(X_train, y_train)

# Make predictions
y_pred = model.predict(X_test)

# Evaluate the model
accuracy = accuracy_score(y_test, y_pred)

print("Model trained successfully!")
print(f"Accuracy: {accuracy:.2%}")
# Predict new transactions
new_transactions = pd.DataFrame({
    "merchant": ["REWE", "Netflix", "Shell", "Zara"],
    "amount": [52.30, 15.99, 75.00, 110.50]
})

predictions = model.predict(new_transactions)

new_transactions["predicted_category"] = predictions

print("\nNew transaction predictions:")
print(new_transactions)
# Save the trained model
import joblib

model_path = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "transaction_classifier.joblib"
)

joblib.dump(model, model_path)

print("\nModel saved successfully!")
print("Model path:", model_path)