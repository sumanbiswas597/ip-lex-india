# IP-Lex India

A Streamlit app for classifying and searching Indian Intellectual Property judgment text.

> Academic prototype trained entirely on synthetic data. Case names and judges are fictional. This is not legal advice.

## Features
- Predicts the IPR category (9 classes)
- Predicts the outcome: Allowed, Partly Allowed or Dismissed
- Extracts section numbers from the text
- Searches similar cases using cosine similarity
- TXT and PDF upload, report download and dashboard

## Model
TF-IDF (word 1-2 grams) with Logistic Regression. The outcome model reads only the last 30 words of a judgment.

## Data
2,000 synthetic records across 9 IPR categories and 8 courts.

## Results
On the synthetic test set (400 cases), both models scored 100%. This reflects the repetitive, template-like nature of the data, **not real-world performance**.

On 4 hand-written examples, only 1 category and 1 outcome were predicted correctly.

## Limitations
- Not tested on real judgments
- Does not generalise well to differently worded text

## Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```
