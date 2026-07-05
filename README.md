# AI-Based Early Risk Assessment System for Learning Disabilities

**Deep Learning-Based Handwriting and Writing Pattern Analysis for Dyslexia Screening**

Final Year Project — B.Sc. (Hons) Computer Science (AI), Asia Pacific University of Technology & Innovation
Author: Muhammad Mudassir Abid (TP078816) · Supervisor: Assoc. Prof. Ts. Dr. Vinothini Kasinathan

> ⚠️ **Disclaimer:** This system is a preliminary *screening* tool, not a medical or clinical diagnostic instrument. Only a qualified professional can formally diagnose dyslexia.

## What it does

The system analyses two complementary signals and classifies each submission as **Dyslexic Risk** or **Non-Dyslexic**:

1. **Handwriting image analysis (CNN, PyTorch)** — detects visual indicators such as letter reversals (b/d, p/q), inconsistent spacing, irregular baseline alignment, and distorted letter formation.
2. **Writing pattern analysis (NLP / BERT, Transformers)** — detects phonological spelling errors, letter transpositions, and reversal-pair substitutions in written text, with interpretable linguistic features reported alongside the model output.

A **late-fusion** layer combines both branches into a single risk score, and a **FastAPI** backend with a simple web interface makes the tool usable by teachers, parents, and educational psychologists on ordinary devices.

## Project structure

```
app/            FastAPI backend + inference service
models/         CNN (handwriting), BERT (text), fusion classifier
preprocessing/  Image (resize→greyscale→normalise) and text pipelines
training/       Dataset loaders, training scripts, evaluation metrics
static/         Web interface (upload image / paste text)
data/           Dataset instructions + tiny sample text CSVs
tests/          API tests (pytest)
```

## Quick start

```bash
# 1. Create a virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the server (works immediately — untrained branches fall back gracefully)
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** for the web UI, or **http://127.0.0.1:8000/docs** for the interactive API documentation.

## Training the models

See `data/README.md` for dataset sources and layout (Kaggle dyslexia handwriting dataset, as per Isa et al., 2019).

```bash
# CNN handwriting model
python -m training.train_cnn --data-root data/handwriting --epochs 15

# BERT text model (use Google Colab GPU for speed, per the report's constraints)
python -m training.train_text --train-csv data/text/train.csv --test-csv data/text/test.csv
```

Both scripts report **accuracy, precision, recall, F1-score, and the confusion matrix**, and save the best checkpoint to `checkpoints/`. The API automatically loads checkpoints on startup.

## Evaluation metrics

`training/evaluate.py` computes accuracy, precision, recall, F1 (weighted), and the confusion matrix, matching the evaluation plan in the Investigation Report.

## Tech stack

Python 3.10+ · PyTorch · torchvision · Hugging Face Transformers (BERT) · FastAPI · Uvicorn · scikit-learn · Pillow · pyspellchecker

## Ethics

- Prominent non-diagnostic disclaimers in the UI and API responses.
- Student data is sensitive: `.gitignore` blocks dataset folders so real samples are never committed.
- Designed as a *supportive* tool that keeps professional judgement central.

## License

Academic project — all rights reserved by the author unless otherwise stated.
