\# Olist Delivery Risk Prediction



An end-to-end tabular machine learning pipeline that predicts late e-commerce deliveries at payment approval (`order\_approved\_at`) using the \*\*Brazilian E-Commerce Public Dataset by Olist\*\*. The project uses \*\*DuckDB\*\* SQL aggregation, \*\*`pytest`\*\* data contracts, leakage-free feature engineering, chronological validation, probability calibration, and segment-level error diagnostics.



\---



\## 1. Problem Framing \& Anti-Leakage Design



\* \*\*Target (`is\_late`):\*\* Binary indicator (`1` if `order\_delivered\_customer\_date > order\_estimated\_delivery\_date`, else `0`) evaluated on delivered orders with complete approval, delivery, and estimated delivery timestamps (`96,456` orders out of `99,441` total orders in `olist\_orders\_dataset.csv`).

\* \*\*Prediction Cutoff (`order\_approved\_at`):\*\* Every feature uses only information available at or before payment approval so the model reflects real fulfillment decision timing.

\* \*\*Excluded Leakage Columns:\*\* `order\_delivered\_customer\_date`, `order\_delivered\_carrier\_date`, `order\_status`, `review\_id`, `review\_score`, `review\_comment\_message`, and `review\_comment\_title` are never used as features.

\* \*\*Chronological Split:\*\* Because delivery delay rates shift substantially over time, data is split strictly in chronological order (`70%` train, `15%` validation, `15%` test ordered by `order\_approved\_at`) rather than randomly.



\---



\## 2. Repository Structure



```text

olist-delivery-risk/

├── data/

│   ├── raw/                     # Unmodified Kaggle CSV files (gitignored)

│   └── processed/               # orders\_base.parquet \& orders\_features.parquet (gitignored)

├── src/

│   ├── audit.py                 # Row counts, key checks, order status \& monthly drift audit

│   ├── build\_base\_table.py      # DuckDB CTE builder enforcing 1-row-per-order grain

│   ├── features.py              # Haversine distance, order/SLA complexity \& causal features

│   ├── train\_baselines.py       # Chronological split \& Dummy, Logistic Regression, LightGBM runs

│   ├── evaluate\_and\_slice.py    # Probability calibration, validation threshold \& slice diagnostics

│   └── predict.py               # Batch scoring script for highest-risk test orders

├── tests/

│   └── test\_data\_contracts.py   # Automated pytest checks for grain, target, dates \& leakage

├── .gitignore

├── requirements.txt

└── README.md



\---



\## 3. Data Audit \& Engineering Findings



Running `src/audit.py` and building `orders\_base.parquet` uncovered key relational and temporal issues:



\* \*\*Geolocation Fan-Out Risk:\*\* `olist\_geolocation\_dataset.csv` contains `1,000,163` rows across `19,015` unique `geolocation\_zip\_code\_prefix` values (`981,148` duplicate prefix rows). Joining raw geolocation directly duplicates order rows; `build\_base\_table.py` aggregates median latitude and longitude per zip prefix inside a CTE before joining.

\* \*\*One-to-Many Child Tables:\*\* `olist\_order\_items\_dataset.csv` (`112,650` rows) and `olist\_order\_payments\_dataset.csv` (`103,886` rows) have more rows than `olist\_orders\_dataset.csv` (`99,441` rows). Both tables are aggregated to `1 row = 1 order\_id` in CTEs before joining so item prices, freight values, and payment amounts are not double-counted.

\* \*\*Review Key Duplicates:\*\* `olist\_order\_reviews\_dataset.csv` contains `99,224` rows but `98,410` distinct `review\_id` values (`814` duplicates), confirming the value of checking primary key uniqueness rather than assuming it.

\* \*\*Missing Timestamps \& Seasonal Drift:\*\* Even among `delivered` orders (`96,478` rows), `14` lack `order\_approved\_at` and `8` lack `order\_delivered\_customer\_date`. Monthly late rates fluctuate strongly across time—spiking to `14.11%` in `2017-11`, `15.44%` in `2018-02`, and `21.60%` in `2018-03`, compared to `1.36%` in `2018-06`.



\---



\## 4. Modeling, Calibration \& Slice Analysis



\### Baseline Model Comparison (`src/train\_baselines.py`)



| Model | Split | PR-AUC | ROC-AUC | Brier Score |

| :--- | :---: | :---: | :---: | :---: |

| \*\*Dummy (Prior)\*\* | `val` | `0.053774` | `0.500000` | `0.052212` |

| \*\*Dummy (Prior)\*\* | `test` | `0.066003` | `0.500000` | `0.062234` |

| \*\*Logistic Regression\*\* | `val` | `0.156050` | `0.743748` | `0.067485` |

| \*\*Logistic Regression\*\* | `test` | `0.106599` | `0.666964` | `0.124232` |

| \*\*LightGBM\*\* | `val` | `0.158176` | `0.761513` | `0.048612` |

| \*\*LightGBM\*\* | `test` | `0.089627` | `0.579960` | `0.071469` |



\* \*\*Finding:\*\* Both Logistic Regression and LightGBM beat the prior baseline on ranking (`PR-AUC` and `ROC-AUC`), while LightGBM drops more sharply from `val` to `test` (`0.7615` to `0.5800` ROC-AUC), reflecting sensitivity to shifting temporal regimes across periods.



\### Calibration \& Threshold Drift (`src/evaluate\_and\_slice.py`)



\* \*\*Probability Calibration:\*\* Applying sigmoid calibration (`C=0.1` Logistic Regression calibrated on `val`) lowered \*\*Brier Score\*\* from `0.06770` to `0.04825` on `val` and from `0.12362` to `0.06514` on `test` (`Test PR-AUC: 0.10736`, `Test ROC-AUC: 0.66609`).

\* \*\*Threshold Drift:\*\* Freezing the validation top-10% risk probability threshold (`0.1140`) produced a `10.00%` alert rate (`18.18%` precision, `33.80%` recall) on `val`, but a `30.91%` alert rate (`11.00%` precision, `51.52%` recall) on `test`. When score distributions shift across time, a fixed probability cutoff can exceed an operational intervention budget.



\### Route Slice Diagnostics (`is\_same\_state` on `test`)



| Slice (`is\_same\_state`) | Orders (`n`) | Actual Late Rate | Mean Predicted Prob | MAE | Recall @ Val Top-10% Cutoff |

| :---: | :---: | :---: | :---: | :---: | :---: |

| \*\*`0` (Cross-state)\*\* | `8,552` | `3.66%` | `11.32%` | `0.1357` | `62.62%` |

| \*\*`1` (In-state)\*\* | `5,917` | `10.85%` | `7.63%` | `0.1611` | `46.11%` |



\* \*\*Finding:\*\* On the `test` period, in-state orders (`is\_same\_state = 1`) had a higher actual late rate (`10.85%`) than cross-state orders (`3.66%`), while predicted risk skewed higher for cross-state orders—showing segment-level calibration drift under changing logistics conditions.



\---



\## 5. Setup \& Execution



1\. \*\*Create and activate a virtual environment, then install dependencies:\*\*

&#x20;  \* `python -m pip install --upgrade pip`

&#x20;  \* `python -m pip install -r requirements.txt`

2\. \*\*Download the Olist dataset\*\* (`olistbr/brazilian-ecommerce` from Kaggle) and place the CSV files inside `data/raw/`.

3\. \*\*Run the pipeline and data contract tests:\*\*

&#x20;  \* `python -m src.audit`

&#x20;  \* `python -m src.build\_base\_table`

&#x20;  \* `python -m pytest tests/ -v`

&#x20;  \* `python -m src.features`

&#x20;  \* `python -m src.train\_baselines`

&#x20;  \* `python -m src.evaluate\_and\_slice`

&#x20;  \* `python -m src.predict`

