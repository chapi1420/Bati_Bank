# Bati Bank: Credit Scoring for Buy-Now-Pay-Later

A credit risk model for a bank that wants to offer buy-now-pay-later loans to the customers of an eCommerce platform. There is no "defaulted" column in the data, so the project builds a **proxy for credit risk** from customer behaviour, turns it into model-ready features with **Weight of Evidence (WoE)**, trains classifiers, and serves predictions through a **FastAPI** endpoint.

![Tests](https://github.com/chapi1420/Bati_Bank/actions/workflows/tests.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10-blue)

## The data

95,662 transactions from the Xente eCommerce platform, with 16 columns: customer and account IDs, product category, channel, amount, time and a fraud flag.

![Distribution of the categorical features](images/categorical_distribution.png)

What the exploration showed:
- **One market:** every transaction is in Ugandan shillings (UGX), with country code 256.
- **Two product categories dominate:** `financial_services` and `airtime` each have about 45,000 transactions. Everything else is small.
- **Two channels carry almost all traffic:** `ChannelId_3`, then `ChannelId_2`.
- **Fraud is rare:** only 0.2% of transactions are flagged. Any model that uses it has to handle heavy class imbalance.
- **Amounts are right-skewed,** with a long tail of very large transactions, so the pipeline log-transforms them.

## Approach

1. **Feature engineering:** per-customer aggregates (total, mean, count and spread of amounts), date features, and encoding of categorical columns.
2. **Proxy default label from RFM:** every customer gets a Recency, Frequency and Monetary score, each scaled to 0–1. Customers with a low combined score are labelled *bad* (high risk), and the rest *good*.
3. **WoE binning and Information Value:** numerical features are binned and replaced by their Weight of Evidence, the standard encoding in credit scorecards. Information Value ranks how predictive each feature is.
4. **Modelling:** Logistic Regression and Random Forest, tuned with `GridSearchCV` and evaluated on accuracy, precision, recall, F1 and ROC-AUC.
5. **Serving:** a FastAPI app with `/predict`, which returns a risk probability, a risk level from *Very Low* to *Very High*, and a recommendation. It also has `/model-info`.

## Project structure

| Path | What it does |
|---|---|
| [scripts/eda.py](scripts/eda.py) | Overview, summary statistics, distributions, correlations, outliers |
| [scripts/featureEngineering.py](scripts/featureEngineering.py) | Aggregate, date and categorical features |
| [scripts/default_estimator.py](scripts/default_estimator.py) | RFM scoring, proxy default labels, WoE/IV |
| [scripts/outlier_and_models.py](scripts/outlier_and_models.py) | Outlier handling and log transforms |
| [scripts/train_model.py](scripts/train_model.py) | Model training, tuning and evaluation |
| [scripts/API.py](scripts/API.py) | FastAPI prediction service |
| [notebooks/eda.ipynb](notebooks/eda.ipynb) | Exploratory analysis with written observations |
| [test/](test/) | Unit tests for RFM scoring, labelling and WoE |

## Run it

```bash
git clone https://github.com/chapi1420/Bati_Bank.git
cd Bati_Bank
pip install -r requirements.txt

# Put the transactions file at data/data.csv, then:
jupyter notebook notebooks/eda.ipynb
pytest test
```

## Why credit risk modelling matters

Under the **Basel Accords**, banks must measure the credit risk they take on and hold enough capital against it. Basel II lets banks use their own internal models to estimate the probability of default. That is why credit scoring models need to be explainable (hence WoE and Information Value) as well as accurate.

## Tech

Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · FastAPI · pydantic · pytest · DVC · GitHub Actions

## Author

Nahom Temesgen Nadew · [GitHub](https://github.com/chapi1420) · [LinkedIn](https://www.linkedin.com/in/nahom-temesgen-nadew-8b504534b)
