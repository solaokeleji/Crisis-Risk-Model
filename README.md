# Crisis Risk Model

Predicts which community mental health patients are at higher risk of a crisis referral within 90 days, so that care teams can prioritise who to review first.

The project began as a notebook and is now an installable Python package with tests and a single command that runs everything from raw data to saved model.

## Results

About 25% of patients had a crisis referral, so accuracy alone is misleading. The models are compared on average precision (PR-AUC), where random guessing would score about 0.26. Scores are from a held-out test set of 400 patients.

| Model                   | Average precision | ROC-AUC   | Recall at 0.50 | Precision at 0.50 |
| ----------------------- | ----------------- | --------- | -------------- | ----------------- |
| **Logistic Regression** | **0.441**         | **0.694** | **0.612**      | **0.399**         |
| Random Forest           | 0.379             | 0.665     | 0.388          | 0.430             |

- **Logistic Regression outperformed Random Forest** on the metrics that matter most for this imbalanced problem: PR-AUC (0.441 vs 0.379) and ROC-AUC (0.694 vs 0.665). Random Forest overfitted the training data (training accuracy 0.99, test accuracy 0.71) and had a lower test recall (0.388 vs 0.612), so it missed more true crisis cases despite its higher raw accuracy.

**Choosing a threshold:** lowering the cut-off from 0.50 to 0.35 raises recall from 61% to 95%, but it flags about 83% of patients. The right balance depends on how many patients a team can review, so it should be set with clinicians.

## How it works

1. **Clean:** removes 40 duplicate patients (2,040 rows down to 2,000), standardises categories, and handles missing values and outliers.
2. **Build features:** creates GAD-7 and PHQ-9 severity bands, age and deprivation groups, and flags for crisis contact, missed appointments and open cases.
3. **Prevent leakage:** drops `Post_Index_Crisis_Flag`, which records information from after the prediction point.
4. **Train:** tunes both models with 5-fold stratified cross-validation.
5. **Evaluate and save:** scores the models on the test set and saves the trained model.

## Project structure

```text
Crisis-Risk-Model/
├── notebooks/            Exploration, charts and threshold analysis
├── src/crisis_risk/
│   ├── data.py           Load and clean the data
│   ├── features.py       Build the features
│   ├── train.py          Train and score the models
│   └── pipeline.py       Run every step in order
├── tests/                Tests on small made-up data
├── pyproject.toml        Package details and dependencies
└── README.md
```

## Getting started

These commands are for Windows PowerShell.

```powershell
git clone https://github.com/solaokeleji/Crisis-Risk-Model.git
cd Crisis-Risk-Model
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
```

Run the tests, which don't need the dataset:

```powershell
pytest
```

Run the full pipeline, which needs the dataset in `data/raw/`:

```powershell
crisis-risk
```

The trained model is saved in `models/`.

## Data

The dataset is not included in this repository. It has one row per patient, covering demographics, clinical scores, service use and the 90-day outcome.

## Limitations

- **Modest performance.** The model ranks patients better than chance, but it is not accurate enough to make decisions by itself.
- **Scores are not true probabilities.** Class weighting pushes them upwards, so they should be used to rank patients until they are calibrated.
- **Not clinically validated.** This is a portfolio project, not a tool for real patient care.

## Next steps

- Calibrate the predicted probabilities
- Choose the threshold on validation data instead of the test set
- Serve the model through an API

## Built with

Python, pandas, scikit-learn, pytest
