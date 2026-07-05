# Datasets

## 1. Handwriting images (CNN branch)

Recommended public dataset (matches Isa et al., 2019 cited in the report):
**"Dyslexia Handwriting Dataset" on Kaggle** — letter images in three classes
(Normal / Reversal / Corrected), derived from NIST Special Database 19 plus
dyslexic student samples.

Arrange it like this:

```
data/handwriting/
    train/
        normal/     *.png
        reversal/   *.png
    test/
        normal/
        reversal/
```

Then train: `python -m training.train_cnn --data-root data/handwriting`

## 2. Text samples (BERT branch)

CSV files with columns `text,label` where `label` is
`0 = Non-Dyslexic`, `1 = Dyslexic Risk`.

`sample_train.csv` / `sample_test.csv` are tiny illustrative examples so the
pipeline runs end-to-end; replace them with your real collected data.

## Ethics reminder

Student handwriting/writing is sensitive educational data. Only use data
with proper consent (parents/school/IRB) and never commit real student
samples to GitHub — the .gitignore already blocks the data folders.
