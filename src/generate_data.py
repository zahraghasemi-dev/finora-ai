import random
import pandas as pd
from datetime import datetime, timedelta
from pathlib import Path

random.seed(42)

categories = {
    "Groceries": ["REWE", "EDEKA", "Lidl", "ALDI"],
    "Entertainment": ["Netflix", "Spotify", "Cinema"],
    "Transport": ["Shell", "Aral", "HVV"],
    "Shopping": ["Amazon", "Zara", "H&M"]
}

transactions = []

start_date = datetime(2026, 1, 1)

for category, merchants in categories.items():

    for _ in range(250):

        merchant = random.choice(merchants)

        amount = round(random.uniform(5, 200), 2)

        date = start_date + timedelta(
            days=random.randint(0, 364)
        )

        transactions.append({
            "date": date.strftime("%Y-%m-%d"),
            "merchant": merchant,
            "amount": amount,
            "category": category
        })

random.shuffle(transactions)

df = pd.DataFrame(transactions)

output_path = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "synthetic_transactions.csv"
)

df.to_csv(output_path, index=False)

print("Dataset generated successfully!")
print("Dataset shape:", df.shape)
print("\nCategory distribution:")
print(df["category"].value_counts())