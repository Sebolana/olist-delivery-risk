# Olist Delivery Risk Prediction

### An End-to-End Machine Learning Pipeline for E-Commerce Delivery Risk

An end-to-end tabular machine learning pipeline that predicts late e-commerce deliveries at payment approval using the **Brazilian E-Commerce Public Dataset by Olist**.

The project combines DuckDB SQL-based data engineering, automated data quality testing, leakage-free feature engineering, chronological model validation, probability calibration, and segment-level error diagnostics.

**Technology Stack**

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![DuckDB](https://img.shields.io/badge/DuckDB-FFF000?style=flat-square&logo=duckdb&logoColor=black)
![Scikit-learn](https://img.shields.io/badge/Scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-02569B?style=flat-square)
![Pandas](https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white)
![Pytest](https://img.shields.io/badge/Pytest-0A9EDC?style=flat-square&logo=pytest&logoColor=white)

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Problem Framing and Anti-Leakage Design](#2-problem-framing-and-anti-leakage-design)
3. [Repository Structure](#3-repository-structure)
4. [Data Audit and Engineering Findings](#4-data-audit-and-engineering-findings)
5. [Feature Engineering](#5-feature-engineering)
6. [Model Development and Evaluation](#6-model-development-and-evaluation)
7. [Probability Calibration and Threshold Analysis](#7-probability-calibration-and-threshold-analysis)
8. [Segment-Level Diagnostics](#8-segment-level-diagnostics)
9. [Installation and Reproducibility](#9-installation-and-reproducibility)
10. [Key Findings and Limitations](#10-key-findings-and-limitations)

---

## 1. Project Overview

### Business Problem

Late deliveries negatively affect customer satisfaction, operational efficiency, and e-commerce platform reliability.

This project investigates whether historical order, payment, product, seller, and geographical information can be used to identify orders at elevated risk of late delivery before fulfilment progresses.

The objective is to develop a predictive classification pipeline that estimates delivery delay risk using information available at the payment approval stage.


## Project Visualisations

### Pipeline Architecture

![Pipeline Architecture](docs/images/pipeline_architecture.png)

### Model Performance

![ROC-AUC Comparison](docs/images/roc_auc_comparison.png)

### Probability Calibration

![Brier Score Calibration](docs/images/brier_calibration.png)

### Operational Threshold Drift

![Alert Rate Drift](docs/images/alert_rate_drift.png)

### Geographical Segment Diagnostics

![Route Segment Diagnostics](docs/images/route_segment_diagnostics.png)


### Project Objectives

- Develop a reproducible end-to-end machine learning pipeline.
- Establish a reliable one-row-per-order analytical dataset.
- Prevent temporal and target leakage during feature engineering.
- Compare baseline classification models using chronological validation.
- Improve probability estimates through calibration.
- Evaluate model performance under changing temporal conditions.
- Investigate prediction errors across geographical delivery segments.

### Dataset

**Brazilian E-Commerce Public Dataset by Olist**

The original dataset contains nine CSV files covering orders, customers, sellers, products, payments, reviews, geolocation, and order items.

The project focuses on constructing an order-level modelling dataset from these relational sources.

---

## 2. Problem Framing and Anti-Leakage Design

A critical design decision is establishing the prediction cutoff.

The model predicts delivery risk at:

`order_approved_at`

This means every feature must represent information available at or before payment approval.

### Target Definition

The binary target variable is `is_late`.

An order is classified as late when:

$$
\text{is\_late} =
\begin{cases}
1 & \text{if delivered date} > \text{estimated delivery date} \\
0 & \text{otherwise}
\end{cases}
$$

The modelling population includes delivered orders with complete approval, delivery, and estimated delivery timestamps.

| Dataset measure | Count |
|---|---:|
| Original orders | 99,441 |
| Eligible modelling orders | 96,456 |

### Prediction Design

| Component | Implementation |
|---|---|
| Prediction event | Payment approval |
| Prediction timestamp | `order_approved_at` |
| Target | `is_late` |
| Problem type | Binary classification |
| Validation strategy | Chronological splitting |
| Training proportion | 70% |
| Validation proportion | 15% |
| Test proportion | 15% |

### Leakage Prevention

The following columns are excluded from model features because they contain information unavailable at the prediction cutoff or information directly associated with post-delivery outcomes.

| Excluded column | Reason |
|---|---|
| `order_delivered_customer_date` | Actual delivery outcome |
| `order_delivered_carrier_date` | Post-approval fulfilment information |
| `order_status` | Potentially reflects subsequent order progression |
| `review_id` | Post-delivery review information |
| `review_score` | Customer feedback |
| `review_comment_message` | Post-delivery customer feedback |
| `review_comment_title` | Post-delivery customer feedback |

### Chronological Validation

Random splitting can introduce unrealistic temporal assumptions, particularly when delivery performance changes over time.

Instead, observations are sorted by `order_approved_at` and divided chronologically into training, validation, and test datasets.

This provides a more realistic assessment of how the model might perform on future orders.

---

## 3. Repository Structure

The repository separates data ingestion, SQL engineering, feature construction, model development, evaluation, and automated testing.

```text
olist-delivery-risk/
│
├── data/
│   ├── raw/                         # Original Kaggle CSV files
│   └── processed/                   # Generated Parquet datasets
│
├── src/
│   ├── audit.py                     # Data quality and temporal audits
│   ├── build_base_table.py           # DuckDB analytical dataset builder
│   ├── features.py                  # Feature engineering
│   ├── train_baselines.py           # Chronological model training
│   ├── evaluate_and_slice.py        # Calibration and diagnostics
│   └── predict.py                   # Batch prediction
│
├── tests/
│   └── test_data_contracts.py       # Automated data contract tests
│
├── .gitignore
├── requirements.txt
└── README.md
```

Raw and processed datasets are excluded from version control to keep the repository lightweight and avoid committing the original dataset.

---

## 4. Data Audit and Engineering Findings

Data auditing was performed before model development to identify relational inconsistencies, duplicate keys, missing timestamps, and potential join-related problems.

Running `src/audit.py` and constructing `orders_base.parquet` revealed several important issues.

### 4.1 Geolocation Fan-Out Risk

The original geolocation dataset contains:

| Metric | Result |
|---|---:|
| Total rows | 1,000,163 |
| Unique ZIP code prefixes | 19,015 |
| Duplicate prefix rows | 981,148 |

A direct join between the raw geolocation dataset and order-level records would create row multiplication.

**Engineering solution:** Median latitude and longitude are calculated per ZIP code prefix within a DuckDB common table expression (CTE) before joining to the analytical dataset.

### 4.2 One-to-Many Relationships

Two important child tables contain more records than the primary orders table.

| Dataset | Rows |
|---|---:|
| `olist_orders_dataset.csv` | 99,441 |
| `olist_order_items_dataset.csv` | 112,650 |
| `olist_order_payments_dataset.csv` | 103,886 |

Joining these tables directly would introduce one-to-many fan-out and potentially double-count order-level measures.

**Engineering solution:** Items and payments are independently aggregated to one row per `order_id` before joining them to the main orders table.

This preserves the intended analytical grain:

**One row = One order.**

### 4.3 Review Key Duplicates

| Metric | Result |
|---|---:|
| Review records | 99,224 |
| Distinct review IDs | 98,410 |
| Duplicate review IDs | 814 |

This finding reinforces the importance of validating primary-key uniqueness rather than assuming that identifiers are unique.

### 4.4 Missing Timestamps and Temporal Drift

Among the 96,478 delivered orders:

- 14 orders lack `order_approved_at`.
- 8 orders lack `order_delivered_customer_date`.

These missing timestamps affect the eligible modelling population.

The audit also identified substantial variation in monthly late delivery rates.

| Month | Late delivery rate |
|---|---:|
| November 2017 | 14.11% |
| February 2018 | 15.44% |
| March 2018 | 21.60% |
| June 2018 | 1.36% |

The observed fluctuations highlight the importance of temporal validation and monitoring changing delivery conditions.

---

## 5. Feature Engineering

Feature construction is designed around the payment approval prediction cutoff.

The engineering pipeline includes:

- Geographical distance calculations using the Haversine formula.
- Order complexity and item-level aggregation.
- Delivery SLA-related features.
- Causal and temporally valid predictors.
- Aggregation of relational data into an order-level analytical dataset.

The resulting feature dataset is designed to maintain one observation per order while excluding information unavailable at prediction time.

---

## 6. Model Development and Evaluation

Three baseline approaches were evaluated:

1. Dummy Classifier (Prior)
2. Logistic Regression
3. LightGBM

The models were assessed using Precision-Recall AUC, ROC-AUC, and Brier Score.

### 6.1 Baseline Model Comparison

**Validation and test performance**

| Model | Split | PR-AUC | ROC-AUC | Brier Score |
|---|---|---:|---:|---:|
| Dummy (Prior) | Validation | 0.053774 | 0.500000 | 0.052212 |
| Dummy (Prior) | Test | 0.066003 | 0.500000 | 0.062234 |
| Logistic Regression | Validation | 0.156050 | 0.743748 | 0.067485 |
| Logistic Regression | Test | 0.106599 | 0.666964 | 0.124232 |
| LightGBM | Validation | 0.158176 | 0.761513 | 0.048612 |
| LightGBM | Test | 0.089627 | 0.579960 | 0.071469 |

### 6.2 Model Interpretation

Both Logistic Regression and LightGBM outperform the prior baseline in ranking performance.

LightGBM achieves the strongest validation ROC-AUC of 0.761513, compared with 0.743748 for Logistic Regression.

However, its test ROC-AUC decreases to 0.579960.

| Model | Validation ROC-AUC | Test ROC-AUC | Change |
|---|---:|---:|---:|
| Logistic Regression | 0.743748 | 0.666964 | -0.076784 |
| LightGBM | 0.761513 | 0.579960 | -0.181553 |

**Key finding:** LightGBM exhibits a more pronounced deterioration in ranking performance between validation and test periods.

This suggests sensitivity to changing temporal conditions and motivates further investigation into temporal distribution shifts and model stability.

---

## 7. Probability Calibration and Threshold Analysis

Predictive ranking and probability reliability are different aspects of model performance.

A model may rank high-risk orders effectively while producing probabilities that are poorly aligned with observed event frequencies.

To address this, sigmoid probability calibration was applied using Logistic Regression.

### 7.1 Calibration Results

| Metric | Validation | Test |
|---|---:|---:|
| Original Brier Score | 0.06770 | 0.12362 |
| Calibrated Brier Score | 0.04825 | 0.06514 |

Additional calibrated test performance:

| Metric | Test Result |
|---|---:|
| PR-AUC | 0.10736 |
| ROC-AUC | 0.66609 |
| Brier Score | 0.06514 |

**Finding:** Calibration substantially reduces the Brier Score across both validation and test datasets, improving the reliability of predicted probabilities.

### 7.2 Threshold Drift

A validation-derived top-10% risk probability threshold of `0.1140` was selected and applied to both validation and test observations.

| Metric | Validation | Test |
|---|---:|---:|
| Probability threshold | 0.1140 | 0.1140 |
| Alert rate | 10.00% | 30.91% |
| Precision | 18.18% | 11.00% |
| Recall | 33.80% | 51.52% |

**Key finding:** A fixed probability threshold does not necessarily maintain a fixed operational alert rate across different periods.

Although the threshold generates a 10% alert rate on validation data, the alert rate increases to 30.91% on test data.

This demonstrates how changing score distributions can cause a fixed intervention threshold to exceed an intended operational capacity.

For practical deployment, threshold stability and intervention capacity would need to be monitored continuously.

---

## 8. Segment-Level Diagnostics

Model performance was further investigated across geographical delivery segments using `is_same_state`.

This analysis compares cross-state and in-state deliveries to understand whether prediction errors and risk estimates differ across geographical routes.

### 8.1 Test-Set Route Analysis

| Metric | Cross-state (`0`) | In-state (`1`) |
|---|---:|---:|
| Orders | 8,552 | 5,917 |
| Actual late rate | 3.66% | 10.85% |
| Mean predicted probability | 11.32% | 7.63% |
| MAE | 0.1357 | 0.1611 |
| Recall at validation top-10% cutoff | 62.62% | 46.11% |

### 8.2 Interpretation

The geographical analysis reveals differences between actual delivery outcomes and predicted risk estimates.

Notably:

- In-state deliveries exhibit a higher observed late delivery rate.
- Cross-state deliveries receive higher average predicted probabilities despite having a lower observed late delivery rate.
- Cross-state deliveries achieve higher recall at the selected validation threshold.
- In-state deliveries exhibit a higher mean absolute error.

**Key finding:** Aggregate model performance can conceal meaningful differences across delivery segments.

These findings motivate further investigation into geographical feature behaviour, probability calibration by segment, and potential distributional differences between route types.

---

## 9. Installation and Reproducibility

### Prerequisites

- Python 3.10 or later.
- Git.
- The Brazilian E-Commerce Public Dataset by Olist.

### 9.1 Clone the Repository

```bash
git clone https://github.com/Sebolana/olist-delivery-risk.git
cd olist-delivery-risk
```

### 9.2 Create a Virtual Environment

Windows (Git Bash):

```bash
python -m venv .venv
source .venv/Scripts/activate
```

### 9.3 Install Dependencies

```bash
pip install -r requirements.txt
```

### 9.4 Prepare the Dataset

Download and extract the nine Olist CSV files into:

```text
data/raw/
```

The raw and processed datasets are intentionally excluded from Git tracking.

### 9.5 Run the Pipeline

Execute the scripts from the repository root.

```bash
python -m src.audit
python -m src.build_base_table
python -m src.features
python -m src.train_baselines
python -m src.evaluate_and_slice
python -m src.predict
```

### 9.6 Run Automated Tests

```bash
pytest -v
```

The automated tests validate key data contracts, including:

- One-row-per-order grain.
- Primary-key uniqueness.
- Target construction.
- Date consistency.
- Leakage exclusion.

---

## 10. Key Findings and Limitations

### Key Findings

This project demonstrates several important considerations when developing predictive systems for operational decision-making.

**1. Relational data engineering matters.**

Incorrect joins across one-to-many relationships can distort analytical datasets and produce misleading model results.

**2. Temporal validation provides a more realistic assessment.**

Random splitting can conceal changes in delivery performance over time. Chronological validation exposes potential instability when models encounter future observations.

**3. Ranking performance and probability calibration are distinct.**

The calibrated Logistic Regression model achieves a substantially lower Brier Score, demonstrating improved probability reliability.

**4. Operational thresholds require monitoring.**

A threshold that generates a 10% alert rate during validation can produce a substantially higher alert rate in a later period.

**5. Aggregate metrics can conceal segment-level weaknesses.**

Geographical route diagnostics reveal differences in prediction errors, observed late delivery rates, and recall.

### Limitations and Future Improvements

Potential areas for further development include:

- Investigating temporal distribution and concept drift.
- Evaluating rolling-window and expanding-window validation.
- Improving probability calibration under temporal distribution shifts.
- Investigating geographical differences in model performance.
- Evaluating alternative threshold-selection strategies under fixed intervention budgets.
- Implementing automated model monitoring and performance reporting.
- Exploring retraining strategies for changing delivery conditions.

---

## Conclusion

This project goes beyond training a classification model. It demonstrates the importance of building a reliable analytical foundation, enforcing data integrity, respecting prediction-time constraints, evaluating models chronologically, and investigating the operational implications of predictive outputs.

The results highlight a central challenge in real-world machine learning:

**A model that performs well during validation is not necessarily reliable when applied to a changing operational environment.**

The ultimate objective is not simply to predict late deliveries, but to develop a reproducible and operationally meaningful framework for identifying delivery risk before fulfilment outcomes are known.

---

## Author

**Siphiwe Sebola**

MSc Data Science (University of the Witwatersrand) | Data Analytics | Machine Learning | Statistical Modelling

GitHub: [@Sebolana](https://github.com/Sebolana)
