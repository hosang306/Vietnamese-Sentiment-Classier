# Vietnamese Sentiment Classifier (Simple)

This project implements a simple Vietnamese sentiment classification app using a Hugging Face Transformer pipeline, a small preprocessing step, and SQLite storage. It follows the requirements: use a pre-trained Transformer (PhoBERT or DistilBERT), no fine-tuning, map outputs to POSITIVE/NEUTRAL/NEGATIVE, sanitize DB inputs, and provide a simple UI.

## Files
- `app.py` - Streamlit app UI
- `sentiment.py` - wrapper around Hugging Face pipeline + label mapping
- `preprocess.py` - Vietnamese text normalization and optional tokenization
- `db.py` - SQLite storage helper (parameterized queries)
- `evaluate.py` - run 10 test cases and report accuracy
- `test_cases.json` - 10 sample Vietnamese sentences with expected labels
- `requirements.txt` - Python dependencies

## Setup (PowerShell)

Install dependencies in a virtual environment (recommended):

```pwsh
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Optional: if you want underthesea tokenization, install `underthesea` (may require extra packages).

## Run the app

```pwsh
streamlit run app.py
```

## Evaluate on the provided 10 test cases

```pwsh
python evaluate.py
```

Notes:
- The app will try to load PhoBERT first (common names), then fall back to a multilingual DistilBERT. Model download requires Internet.
- If model labels are not named `POSITIVE`/`NEGATIVE`/`NEUTRAL`, the wrapper maps labels heuristically. If confidence < 0.5, the label is set to `NEUTRAL`.
