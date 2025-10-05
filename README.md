# IT Ticket HelpDesk Classifier

Concise project README for the ticket classification system in this repository.

## Summary

- Automatic classifier that routes IT helpdesk tickets into predefined topic groups to speed triage and improve response times.

## Contents

- `main.ipynb` — end-to-end notebook showing data loading, a TF-IDF + Logistic Regression baseline, and a Transformer (BERT) training path.
- `all_tickets_processed_improved_v3.csv` — dataset containing ticket text and `Topic_group` labels.
- `tfidf_vectorizer.pkl` — saved TF-IDF vectorizer artifact (baseline).
- `logreg_model.pkl` — saved Logistic Regression model (baseline).

## Quick Setup

1. Create a Python environment (recommended):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
```

2. Install dependencies:

```powershell
pip install -r requirements.txt
# or install core packages individually:
pip install pandas scikit-learn transformers accelerate torch
```

Notes: For GPU training install a CUDA-compatible `torch` build per PyTorch installation instructions.

## Usage

- Baseline (fast): run the TF-IDF + Logistic Regression cells in `main.ipynb` to train and save `tfidf_vectorizer.pkl` and `logreg_model.pkl`.
- Transformer (higher accuracy): run the BERT tokenizer, create `TicketDataset`, then use `Trainer` (from `transformers`) to fine-tune `BertForSequenceClassification`.

Key notebook steps:

- Load data and inspect columns
- Preprocess and encode labels
- Train TF-IDF baseline and evaluate (classification report + confusion matrix)
- Tokenize, build Dataset, and fine-tune BERT with `trainer.train()`

## Evaluation

- Use scikit-learn's `classification_report` and `confusion_matrix` on a holdout test set (e.g., 20% stratified split).

## Production & Next Steps

- Wrap model in a REST API (FastAPI/Flask) for inference.
- Add model versioning, monitoring, and a fallback to the TF-IDF baseline for degraded environments.
- Address class imbalance (class weights, oversampling) and consider multi-label support if needed.
