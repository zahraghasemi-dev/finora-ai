import pandas as pd
import joblib
from pathlib import Path

# Load the trained model
model_path = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "transaction_classifier.joblib"
)

model = joblib.load(model_path)

# Get known merchants
encoder = (
    model.named_steps["preprocessor"]
    .named_transformers_["merchant"]
)

known_merchants = {
    name.casefold(): name
    for name in encoder.categories_[0]
}

# Get user input
print("Welcome to Finora AI!")

merchant = input("Enter merchant name: ").strip()

# Normalize merchant name
merchant = known_merchants.get(
    merchant.casefold(), merchant
)

amount = float(input("Enter transaction amount: "))

# Create input data
transaction = pd.DataFrame({
    "merchant": [merchant],
    "amount": [amount]
})

# Predict category
prediction = model.predict(transaction)[0]

print(f"\nNormalized merchant: {merchant}")
print(f"Predicted category: {prediction}")