# Finora AI

A machine learning project for intelligent financial transaction classification using Python and Scikit-learn.

## Project Overview

Finora AI automatically classifies financial transactions based on merchant names and transaction amounts.

The project demonstrates an end-to-end machine learning workflow, from synthetic data generation to model training, evaluation, persistence, and inference.

## Features

- Synthetic dataset generation with 1,000 transactions
- Exploratory Data Analysis (EDA)
- Feature engineering
- One-Hot Encoding
- Stratified train-test splitting
- Random Forest classification
- Scikit-learn preprocessing pipeline
- Model persistence using Joblib
- Interactive command-line predictions
- Merchant name normalization

## Technologies

- Python 3.12
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Joblib
- Git and GitHub

## Model Performance

| Metric            | Result        |
| ----------------- | ------------- |
| Dataset size      | 1,000         |
| Training samples  | 800           |
| Test samples      | 200           |
| Number of classes | 4             |
| Algorithm         | Random Forest |
| Number of trees   | 100           |
| Test accuracy     | 100%          |

**Limitation:** The model was evaluated on synthetic data with deterministic merchant-category relationships. The reported accuracy does not demonstrate real-world generalization.

## Installation

```bash
git clone https://github.com/zahraghasemi-dev/finora-ai.git
cd finora-ai

python3.12 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

Generate the synthetic dataset:

```bash
python src/generate_data.py
```

Create the model directory and train the model:

```bash
mkdir -p models
python src/train_model.py
```

Run the prediction application:

```bash
python src/predict.py
```

## Example Prediction

```text
Welcome to Finora AI!
Enter merchant name: REWE
Enter transaction amount: 65.70

Normalized merchant: REWE
Predicted category: Groceries
```

## Roadmap

- [x] Project setup
- [x] Data preprocessing
- [x] Synthetic data generation
- [x] Machine learning pipeline
- [x] Random Forest classifier
- [x] Model persistence
- [x] Command-line inference
- [ ] Input validation
- [ ] Unknown merchant detection
- [ ] Advanced model evaluation
- [ ] Model comparison
- [ ] Automated testing
- [ ] REST API with FastAPI
- [ ] Interactive dashboard
- [ ] Docker integration
- [ ] Cloud deployment

## Author

**Zahra Ghasemi**

Computer Science Student | Python Instructor | Aspiring AI & Machine Learning Engineer

## Project Status

Under active development.
