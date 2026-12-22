# Flight Delay Prediction — Full Project Report

**Target:** predict if a US domestic flight arrives more than 15 minutes late (`ARR_DEL15 = 1`).

**Data:** January, February and March 2019 and 2020 US on-time flight data from
Bureau of Transportation Statistics (BTS), collected from three Kaggle datasets by
`divyansh22` (January / February / March Flight Delay Prediction).

**Pipeline scripts:** `src/01_prepare.py` → `src/02_eda.py` → `src/03_models.py` → `src/04_interpret.py`
(shared helpers in `src/common.py`). All numbers below come from the saved JSON/CSV outputs in `reports/`.

---

## 1. Dataset understanding and validation

### 1.1 Columns and types (after cleaning)

| Column | Meaning | Type |
|---|---|---|
| `YEAR`, `MONTH` | 2019/2020 and 1/2/3 (from file name) | int32 |
| `DAY_OF_MONTH`, `DAY_OF_WEEK` | day 1–31, weekday 1=Mon … 7=Sun | int32 |
| `OP_UNIQUE_CARRIER`, `OP_CARRIER` | 2-letter carrier code (17 carriers) | category |
| `OP_CARRIER_AIRLINE_ID` | numeric carrier ID | int32 |
| `TAIL_NUM` | aircraft tail number (57,460 missing = cancelled flights) | text |
| `OP_CARRIER_FL_NUM` | flight number | int16 |
| `ORIGIN_AIRPORT_ID`, `ORIGIN_AIRPORT_SEQ_ID`, `ORIGIN` | origin airport (355 airports) | int32 / category |
| `DEST_AIRPORT_ID`, `DEST_AIRPORT_SEQ_ID`, `DEST` | destination airport (355 airports) | int32 / category |
| `DEP_TIME` | actual departure time, HHMM | Int16 (nullable) |
| `DEP_DEL15` | departed > 15 min late (0/1) | Int8 (nullable) |
| `DEP_TIME_BLK` | scheduled departure block (19 blocks) | category |
| `ARR_TIME` | actual arrival time, HHMM | Int16 (nullable) |
| `ARR_DEL15` | **target**: arrived > 15 min late (0/1) | Int8 (nullable) |
| `CANCELLED`, `DIVERTED` | flight cancelled / diverted (0/1) | Int8 |
| `DISTANCE` | route distance in miles (31–5,095) | int16 |
| *derived* `DEP_HOUR`, `ROUTE` | scheduled hour 0–23, `ORIGIN-DEST` | int8 / category |

The raw CSVs end with a trailing comma, which adds one empty column (`Unnamed: 21`). It was dropped.

### 1.2 Missing values, duplicates, consistency (`reports/validation.json`)

* **3,579,081 rows, 21 raw columns.** Rows by month: 2019 Jan 583,985 · Feb 533,175 · Mar 632,074; 2020 Jan 607,346 · Feb 574,268 · Mar 648,233.
* **Missing values:** all missing values are explained by cancelled/diverted flights:
  `DEP_TIME` 173,710, `ARR_TIME` 173,711, `DEP_DEL15`/`ARR_DEL15` 173,710/173,711, `TAIL_NUM` 57,460 (only cancelled flights lack a tail number).
* **Duplicates:** 0 exact duplicates once `YEAR` and `MONTH` are present. (25 rows look duplicated across months if the month is ignored, e.g. Feb 11 and Mar 11 — they are different flights.) No rows removed.
* **Invalid values:** 0 bad HHMM times (minutes ≤ 59, max 2400); 0 impossible calendar dates (no Feb 30, no Feb 29 2019); 0 `DAY_OF_WEEK` mismatches; 0 non-positive distances; 0 flights with `ORIGIN = DEST`; flags are strictly {0, 1}.
* **Inconsistent records fixed:** 1,740 cancelled rows carried a departure time and 5,442 diverted rows carried an arrival time. These, and the delay labels of all cancelled (166,799) and diverted (6,911) flights, were set to missing because the flight never completed its trip. One completed flight has no `ARR_DEL15`; it was dropped from the modeling set (3,405,370 rows used for modeling).
* **Outliers:** no impossible values. Long distances (>2,000 mi) and late-evening times are real and kept. `ARR_TIME = 1` etc. are valid HHMM values.

### 1.3 Is it suitable for binary classification?

Yes. `ARR_DEL15` is a clean 0/1 label on 3.4M completed flights with 16.2% positives.
Limit: the data has **no weather, no delay reasons, no scheduled-vs-actual delay minutes**, so the model can only use schedule, place, carrier and season.

---

## 2. Exploratory data analysis (`reports/eda_stats.json`, `reports/figures/`)

**Overall:** 3,405,371 completed flights, **551,597 delayed (16.2%)**, 2,853,773 on time (83.8%).
![target](reports/figures/fig01_target_distribution.png)

**By airline** (`fig02`, `fig10`): delay rate runs from **B6 20.8%** and **G4 20.3%**, **OH/MQ ~19.7%**, **AA 17.4%** down to **DL 12.3%**, **HA 11.7%**, **WN 13.3%**. Low-cost and regional carriers are generally worse; Delta and Hawaiian are best. The gap is ~9 points, so carrier matters.
![airline](reports/figures/fig02_delay_by_airline.png)

**By airport** (`fig03`): among the busiest origins, **EWR 22.4%, ORD 22.1%, SFO 19.9%, DFW 19.7%, LGA 19.7%** are worst; **ATL (12.9%) and SLC (12.8%)** are best of the top 20 despite huge volume. Congested New York and Chicago airports dominate the top. Small airports such as SJU, DSM, SYR appear in the worst list but have fewer flights.
![airport](reports/figures/fig03_delay_by_airport.png)

**By month** (`fig04`, `fig11`): 2019-Feb is the worst month (**23.1%**), 2019-Jan 18.6%, 2019-Mar 17.2%. 2020 is clearly lower: Jan 13.7%, Feb 14.9%, **Mar 2020 10.0%** — the start of the COVID-19 traffic collapse. Cancellations spike in **Mar 2020 to 17.0%** (`fig09`), against 1–3% in the other months.
![month](reports/figures/fig04_delay_by_month.png)
![cancel](reports/figures/fig09_cancelled_diverted_by_month.png)

**By day** (`fig05`): Thursday (18.9%) and Friday (18.7%) are worst, Tuesday best (13.7%). Day of month varies 9.7% (29th) to 23.1% (13th) — this mostly reflects holiday/storm days in the sample, not a day-of-month rule.
![day](reports/figures/fig05_delay_by_day.png)

**By time of day** (`fig06`): strong, steady rise from **9.95% at 06:00–06:59** to **20.85% at 18:00–18:59**, then fall to 13.9% at 23:00. Delays build up during the day (late aircraft and congestion). Time of day is one of the strongest signals.
![time](reports/figures/fig06_delay_by_timeblock.png)

**Departure vs arrival delay** (`fig07`): 15.5% of flights depart late; 16.2% arrive late. Cross-tab: 80.4% on time both; 12.2% late both; 4.0% leave on time and arrive late; 3.4% leave late and still arrive on time. Departure delay is a near-leakage variable (it is measured after departure and is not known when booking), so it is removed from the model features.
![deparr](reports/figures/fig07_dep_vs_arr_delay.png)

**Distance** (`fig08`): weak effect, from 15.4% (251–500 mi) to 17.0% (>2000 mi) — longer flights have slightly more chance to be late.
![dist](reports/figures/fig08_delay_by_distance.png)

**Weather:** no weather column exists in this dataset. Month, day and time-of-day act as proxies for season, storms and traffic; the Feb 2019 peak and the Mar 2020 drop are the strongest seasonal effects.

---

## 3. Data preprocessing and feature engineering (`src/03_models.py`, `src/common.py`)

* **Base set:** completed flights only (cancelled/diverted kept in `flights_combined.parquet` with flags, removed from the modeling set because they have no valid arrival-delay label).
* **Stratified split:** 80% train (2,724,296) / 20% test (681,074), same 16.2% delay rate in both.
* **Features kept (11):** `YEAR, MONTH, DAY_OF_MONTH, DAY_OF_WEEK, DAY_OF_YEAR, IS_WEEKEND, DEP_HOUR, DISTANCE, OP_UNIQUE_CARRIER, ORIGIN, DEST`.
* **Leakage / irrelevant columns removed:** `DEP_DEL15`, `ARR_TIME` (known only after arrival), `DEP_TIME` (actual departure, not known in advance), `ARR_DEL15` (target), `CANCELLED`, `DIVERTED` (constant in the modeling set), `TAIL_NUM`, `OP_CARRIER_FL_NUM`, and numeric IDs that duplicate carrier/airport codes.
* **Encoding:** integer category codes for the tree models (maps fitted on train only, unseen → missing); one-hot encoding (min frequency 0.2%) for logistic regression; categories in the trees are native LightGBM categorical features.
* **Scaling:** `StandardScaler` for numeric features of logistic regression; not needed for trees.
* **Outliers:** no clipping — values are physical and trees are robust.
* **Time features:** `DEP_HOUR`, `DAY_OF_YEAR`, `IS_WEEKEND`; sine/cosine hour for the linear model.

---

## 4. Imbalanced data analysis

Class balance: **16.2% delayed / 83.8% on time**, majority:minority ≈ **5.2 : 1**. This is a moderate imbalance: accuracy alone is misleading (predicting "on time" always gives 83.8%), so PR-AUC, recall and F1 are the keys.

Comparison on one fixed learner (LightGBM, same data and test set; resampling applied to the training set only):

| Handling | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| No handling | 0.8469 | 0.7782 | 0.0769 | 0.1400 | 0.7320 | **0.4081** |
| Class weight (balanced) | 0.6816 | 0.2861 | **0.6459** | **0.3966** | 0.7311 | 0.3922 |
| Random oversampling (minority → 50%) | 0.8277 | 0.4536 | 0.3115 | 0.3694 | 0.7312 | 0.3981 |
| SMOTE (minority → 50%) | 0.8460 | 0.7567 | 0.0725 | 0.1323 | 0.7278 | 0.3976 |

Observations: resampling and class weights barely move ROC-AUC/PR-AUC (±0.01). They mainly **move the operating point**: class weight raises recall from 7.7% to 64.6% at the cost of precision (78% → 29%). SMOTE on integer-coded categories gave no clear gain over plain oversampling. Conclusion: keep the natural distribution, train with the tuned model and **pick the threshold by business cost** (section 5.3). SMOTE/oversampling add time and memory for no ranking gain.

---

## 5. Machine learning and model comparison

### 5.1 Model comparison (test set, 681,074 flights, threshold 0.5)

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|
| Dummy (majority class) | 0.8380 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.1620 |
| Logistic Regression (one-hot, scaled) | 0.8380 | 0.3929 | 0.0002 | 0.0004 | 0.6351 | 0.2436 |
| Decision Tree (depth 14, balanced) | 0.6503 | 0.2608 | 0.6316 | 0.3691 | 0.6969 | 0.3393 |
| Random Forest (500k sample, balanced) | 0.7471 | 0.3206 | 0.5016 | 0.3912 | 0.7139 | 0.3524 |
| LightGBM (untuned) | 0.8480 | 0.7402 | 0.0950 | 0.1684 | 0.7470 | 0.4232 |
| **LightGBM (tuned, full train)** | **0.8526** | **0.7423** | **0.1383** | **0.2331** | **0.7628** | **0.4575** |

The linear model is weak: delays depend on interactions (airport × hour × season) that a linear boundary cannot capture at default threshold. Tree ensembles are clearly better; tuned LightGBM is best on every ranking metric (PR-AUC 0.4575 = **2.8× the 0.162 base rate**). Random Forest used a 500k subsample only because a full fit is too slow here.

### 5.2 Hyperparameter tuning

Random search, 8 configs on 80% of the training data, 20% validation: trees 400–800, learning rate 0.03–0.08, leaves 31–127, min child samples 20–100, colsample 0.7–0.9, L2 0–5. Best config: `n_estimators=600, learning_rate=0.08, num_leaves=127, min_child_samples=20, colsample_bytree=0.7, subsample=0.8, reg_lambda=0`, then retrained on the full training set. PR-AUC improved from 0.4232 (untuned) to 0.4575. Full results: `reports/model_results.json`, `reports/model_comparison.csv`, `reports/imbalance_results.csv`.

### 5.3 Threshold choice for the tuned model

| Threshold | Precision | Recall | F1 | Accuracy |
|---|---|---|---|---|
| 0.20 | 0.3594 | 0.5810 | 0.4441 | 0.7644 |
| **0.25** | **0.4272** | **0.4690** | **0.4471** | 0.8121 |
| 0.30 | 0.4964 | 0.3736 | 0.4263 | 0.8371 |
| 0.40 | 0.6297 | 0.2335 | 0.3407 | 0.8536 |
| 0.50 | 0.7423 | 0.1383 | 0.2331 | 0.8526 |

At the default 0.50 the model catches only 13.8% of delayed flights (confusion matrix in `fig12`). At **0.25** it catches 46.9% with 42.7% precision (F1 0.447). For practical use, choose the threshold from the cost of a missed delay vs a false alarm.
![confusion](reports/figures/fig12_confusion_matrix.png)
![rocpr](reports/figures/fig13_roc_pr_curves.png)
![thr](reports/figures/fig18_threshold_analysis.png)

---

## 6. Model interpretation

Three methods agree on the ranking (`reports/interpretation.json`, `reports/permutation_importance.csv`):

| Rank | Gain importance | Permutation (PR-AUC drop) | SHAP mean abs |
|---|---|---|---|
| 1 | ORIGIN | DAY_OF_YEAR (0.179) | YEAR (0.263) |
| 2 | DEST | YEAR (0.124) | DAY_OF_YEAR (0.245) |
| 3 | DAY_OF_YEAR | ORIGIN (0.119) | DEP_HOUR (0.236) |
| 4 | DAY_OF_MONTH | DEST (0.113) | OP_UNIQUE_CARRIER (0.191) |
| 5 | DEP_HOUR | DEP_HOUR (0.077) | ORIGIN (0.185) |
| 6 | OP_UNIQUE_CARRIER | DAY_OF_MONTH (0.074) | DEST (0.169) |
| 7 | DAY_OF_WEEK | DAY_OF_WEEK (0.065) | DAY_OF_WEEK (0.099) |
| 8 | YEAR | OP_UNIQUE_CARRIER (0.044) | DAY_OF_MONTH (0.090) |
| 9 | DISTANCE | DISTANCE (0.005) | DISTANCE (0.028) |
| 10 | MONTH | MONTH (0.005) | MONTH (0.011) |

* **When** the flight is (date/season, year, hour of day) is the strongest group of factors. The importance of `DAY_OF_YEAR` and `YEAR` is partly the 2020 anomaly (COVID-19 drop) and Feb 2019 storms — the model learned "2020 has fewer delays", which may not hold for future dates.
* **Where** (origin and destination airport) is next: airport congestion and local weather patterns.
* **Who** (carrier) matters moderately; **how far** (distance) matters least.
* SHAP summary (`fig16`, `fig17`) shows higher `DEP_HOUR` pushes delay probability up; it also shows the model puts high importance on large-volume airports (ATL) as "safe" and EWR/ORD as "risky".

![gain](reports/figures/fig14_feature_importance_gain.png)
![perm](reports/figures/fig15_permutation_importance.png)
![shap](reports/figures/fig16_shap_summary.png)

---

## 7. Final conclusions and recommendations

1. **What the model learned: delay risk is driven mainly by season/date, *year effects (2020) and time of day (evening peak ~21% vs early morning ~10%), then by airport (EWR, ORD, SFO, DFW, LGA worst; ATL, SLC best) and carrier (B6, G4, OH, MQ worst; HA, DL, WN best). Distance is a minor factor.**
2. **Reliability: PR-AUC 0.458 (vs 0.162 random), ROC-AUC 0.763, accuracy 85.3% at threshold 0.5, F1 0.447 at threshold 0.25. Useful as a risk-ranking / early-warning score, not as a hard "will be late" decision. Year and date features inflate performance for this fixed period; validation on a new month/year is needed before real deployment.**
3. **Why it is not higher: the dataset has no weather data, no delay-cause columns, no incoming-aircraft history and no airport congestion data. These are the main missing drivers (the departure delay DEP_DEL15 alone explains much more, but it is not known in advance).**
4. **For airlines/airports: add buffer time and crew slack for evening departures, and for morning departures from EWR, ORD, SFO, DFW, LGA; target carriers with persistently high delay rates (B6, G4, OH, MQ); plan extra ground staff at 16:00–20:00; use the predicted probability (not a single yes/no) to prioritise flights — set the threshold at ~0.25 when catching more delays is more valuable than avoiding false alarms.**
5. **Next steps: add weather (NOAA/BTS), scheduled vs actual delay minutes, inbound aircraft delay and airport traffic; test time-based splits (train on 2019, test on 2020); consider cost-sensitive thresholds per airline.**

---

## Project files

```
flight-delay-prediction/
├── README.md                              project overview and run instructions
├── REPORT.md                              this full report
├── requirements.txt                       Python packages and versions
├── run_all.py                             runs the 4 pipeline steps in order
├── src/
│   ├── common.py                          shared helpers: load, split, feature matrices
│   ├── 01_prepare.py                      combine 6 CSVs, clean, validate, save parquet
│   ├── 02_eda.py                          EDA statistics and fig01..fig11
│   ├── 03_models.py                       split, imbalance study, model comparison, tuning
│   └── 04_interpret.py                    confusion/ROC/PR, gain, permutation, SHAP
├── data/                                  NOT in git (download separately, see README)
│   ├── Jan_2019_ontime.csv ... Mar_2020_ontime.csv   raw Kaggle CSVs
│   └── clean/
│       ├── flights_combined.parquet       all 3,579,081 flights, cleaned + flags
│       └── flights_completed.parquet      3,405,371 flights that flew
├── models/
│   └── lightgbm_best.joblib               tuned LightGBM model
└── reports/
    ├── validation.json                    section 1 numbers
    ├── eda_stats.json                     section 2 numbers
    ├── figures/fig01..fig18.png           all plots
    ├── model_results.json                 split, features, tuning, threshold table
    ├── model_comparison.csv               model table
    ├── imbalance_results.csv              imbalance table
    ├── interpretation.json                SHAP / importance / report
    ├── permutation_importance.csv         permutation table
    └── step1_log.txt .. step4_log.txt     run logs
```

Run order from the project root: `python src/01_prepare.py`, then `python src/02_eda.py`,
`python src/03_models.py` (~20 min), `python src/04_interpret.py` (~4 min).
Or run all steps with `python run_all.py`.
