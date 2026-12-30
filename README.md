# FinPulse

FinPulse is a portfolio demo for transaction analytics. It generates intentionally messy sample transactions, cleans them, predicts spending categories, flags unusual records, and presents the results in a Streamlit dashboard.

**Data note:** all transactions are synthetic. This demo does not connect to a bank and is not a fraud detector.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The dashboard works without an API key. The optional insights panel uses a deterministic mock response by default; entering an OpenAI API key enables live LLM-generated text.

## What it demonstrates

- **Data quality:** handles mixed date and currency formats, noisy merchant strings, and invalid rows, then reports validation counts.
- **Merchant categorization:** uses character n-gram TF-IDF features and Logistic Regression to classify cleaned merchant names.
- **Anomaly detection:** compares Isolation Forest and Local Outlier Factor with a category-relative z-score baseline.
- **Evaluation:** injected synthetic anomalies provide labels for precision, recall, and F1 comparisons. Metrics apply only to this generated dataset.
- **Anomaly investigation:** each Isolation Forest flag includes category amount context and merchant frequency. Reviewers can mark it likely unusual, likely normal, or needing context. Decisions last for the current Streamlit session and do not retrain a model.
- **Presentation:** custom FinPulse favicon, responsive dashboard layout, and a light/dark appearance toggle.
- **Dashboard:** shows category totals, monthly trends, validation details, model metrics, and flagged transactions.
- **CSV upload:** users can select date, merchant/description, and signed amount columns from a bank export. Invalid rows are dropped and counted; uploaded data has no ground-truth labels, so synthetic evaluation metrics are hidden.

## Pipeline

1. `data_generator.py` creates records across 10 categories, varies their input formats, and injects labeled high-amount examples.
2. `preprocessing.py` normalizes dates, amounts, and merchant names, drops invalid rows, then trains the merchant categorizer.
3. `anomaly_detection.py` builds amount, category-relative amount, calendar, and merchant-frequency features. Isolation Forest is the primary detector; LOF and a z-score baseline provide comparisons.
4. `app.py` connects the pipeline to the dashboard and exposes the investigation workflow.
5. `llm_insights.py` can create structured natural-language summaries from category totals and flagged-record details, or return a mock response without a key.

## Limitations and next steps

The synthetic demo uses deliberately injected high amounts. That makes evaluation reproducible, but does not establish performance on real financial data. CSV uploads are normalized in memory and are not written to storage by the app. The app currently maps uploaded merchants using the categorizer trained on synthetic examples, so unfamiliar merchants can receive poor categories. Uploads have no ground-truth labels, so their anomaly flags cannot be scored as precision/recall/F1. Reviewer decisions are session-only and are not persisted or used for model training.

## Tests

The test modules are `test_preprocessing.py` and `test_anomaly_detection.py` at the repository root. Run them with:

```bash
python -m pytest test_preprocessing.py test_anomaly_detection.py -v
```

