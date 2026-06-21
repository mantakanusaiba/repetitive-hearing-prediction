# Prediction of Repetitive Hearing Behavior in Court Cases

A complete data warehousing & mining pipeline built in **Java with Weka**, predicting whether a court case shows a *repetitive hearing pattern* (Non-Repetitive / Moderate Repetitive / High Repetitive) based on case metadata such as filing history, hearing frequency, and activity types.

**Authors:** Mantaka Nusaiba, Atandrila Pushpa, Mahia Rahman — Department of Computer Science and Engineering, Ahsanullah University of Science and Technology (AUST), Dhaka, Bangladesh

## Overview

The project takes raw court case hearing logs, engineers per-case features, and runs them through a full mining pipeline covering supervised classification, unsupervised clustering, and association rule mining — all implemented from scratch on top of the Weka library rather than using Weka's GUI Explorer.

Running the project executes seven sequential steps:

1. **Data Preparation** — loads the derived CSV with Weka's `CSVLoader` and saves it as ARFF
2. **Data Preprocessing** — drops non-predictive ID/date columns, converts String attributes to Nominal, imputes missing values (mean for numeric, mode for nominal), and sets the class attribute
3. **Exploratory Analysis** — class distribution, balance check, numeric attribute statistics (min/max/mean/stddev), nominal value counts
4. **Supervised Learning** — trains and 10-fold cross-validates three classifiers (**Random Forest**, **J48 Decision Tree**, **SMO/SVM**), auto-balances classes with `SpreadSubsample` if imbalance is detected, and selects the best model by accuracy
5. **Unsupervised Learning** — K-Means clustering at K = 2, 3, 4 on normalized features, with cluster-to-dominant-class mapping for interpretation
6. **Association Rule Mining** — Apriori algorithm over discretized (Low/Medium/High) attributes, producing both general feature associations and class-association rules targeting the `repetitive` label
7. **Model Persistence** — serializes the best model to disk, reloads it, and runs demo predictions to confirm round-trip correctness

## Dataset

| File | Description | Rows |
|---|---|---|
| `data/dwm_raw_data.csv` | Raw hearing-level records: `case_no`, `filing_date`, `case_type`, `hearing_date`, `activities`, `short_order`, `case_status` | ~1,892 |
| `data/dwm_derived_data.csv` | Engineered case-level features used for modeling (see below) | 300 |
| `data/court_cases.arff` | Weka ARFF version of the derived data, auto-generated at runtime by Step 1 | 300 |

**Derived features:** `case_type`, `case_status`, `case_age_years`, `total_hearings`, `avg_gap_days`, `max_activity_rep_ratio`, `hearing_density`, `unique_activity_count`, `dominant_activity`

**Target label (`repetitive`):** Non-Repetitive / Moderate Repetitive / High Repetitive — describes how cyclic or repetitive a case's hearing pattern is, based on how often the same activity (e.g. "Witness," "Further hearing") recurs relative to the total number of hearings.

### Dataset Building Process

The raw data was not from a pre-existing public dataset — it was collected from the **Cause List portal of the Bangladesh Judiciary** ([causelist.judiciary.gov.bd/caseinfo](https://causelist.judiciary.gov.bd/caseinfo)), which publishes case-level hearing records for courts across Bangladesh.

The pipeline from source to model-ready data went through two stages:

1. **Raw extraction** — case records (case number, filing date, case type, hearing dates, hearing activities, short orders, and case status) were pulled from the portal for a set of cases and compiled into `dwm_raw_data.csv`. Each row represents a single hearing event, so a single case with multiple hearings spans multiple rows.
2. **Feature derivation** — the raw hearing-level records were aggregated per case into `dwm_derived_data.csv`, computing case-level statistics such as case age, total hearing count, average gap between hearings, the dominant recurring activity, and a derived `repetitive` label based on how often the same activity type repeats relative to total hearings.

This derived file is what feeds into the Java/Weka pipeline (`DataPreparation.java` onward).


## Tech Stack

- **Java 20** (`javac.source` / `javac.target` = 20)
- **Weka 3.8.6** — machine learning and data mining library
- **Apache Ant** — build system (NetBeans-generated `build.xml`)
- **NetBeans IDE** project structure

## Project Structure

```
.
├── README.md
├── build.xml                  # Ant build script (NetBeans-generated)
├── manifest.mf
├── .gitignore
├── data/
│   ├── dwm_raw_data.csv
│   ├── dwm_derived_data.csv
│   └── court_cases.arff       # auto-generated when the program runs
├── models/
│   └── best_model.model       # serialized best classifier from the last run
├── nbproject/
│   ├── project.xml
│   ├── project.properties
│   ├── build-impl.xml
│   └── genfiles.properties
└── src/
    └── dwm/
        ├── Dwm.java                    # main entry point 
        ├── DataPreparation.java        # Step 1
        ├── DataPreprocessing.java      # Step 2 (+ shared helpers: normalize, discretize, etc.)
        ├── ExploratoryAnalysis.java    # Step 3
        ├── SupervisedLearning.java     # Step 4
        ├── UnsupervisedLearning.java   # Step 5
        ├── AssociationRuleMining.java  # Step 6
        └── ModelPersistence.java       # Step 7
```


## Prerequisites

- **JDK 20** or later
- **Weka 3.8.6** (`weka.jar`) — **not included in this repo** (the library alone is ~14 MB). Download it from the [official Weka downloads page](https://www.cs.waikato.ac.nz/ml/weka/downloading.html) and install/extract it locally.
- **NetBeans IDE** (recommended) or Apache Ant if running from the command line

### Important: fixing the Weka library path

This project currently references Weka via a hardcoded path in `nbproject/project.properties`:

```
file.reference.weka.jar=C:\\Program Files\\Weka-3-8-6\\weka.jar
```

If you (or anyone who clones this repo) installed Weka somewhere else, or you're on macOS/Linux, you'll need to update this path before the project will build. The easiest way:

1. Open the project in NetBeans.
2. Right-click the project → **Properties** → **Libraries**.
3. Find the `weka.jar` reference and click **Edit** to point it to wherever `weka.jar` actually lives on your machine.

## How to Run

1. Open NetBeans → **File → Open Project** → select the `dwm` folder.
2. Fix the Weka library reference as described above, if needed.
3. Right-click the project → **Run** (or press **F6**).
4. Output prints to the NetBeans console, walking through all 7 pipeline steps.

## Results

The numbers below come from an actual run of the compiled project against `data/dwm_derived_data.csv` (300 instances, random seed = 42, fully reproducible).

### Class Distribution

| Class | Count | % |
|---|---|---|
| Moderate Repetitive | 112 | 37.3% |
| Non-Repetitive | 103 | 34.3% |
| High Repetitive | 85 | 28.3% |

Balance ratio (min/max) = 0.76 — classes are reasonably balanced, so no resampling was triggered.

### Supervised Learning (10-fold stratified cross-validation)

| Classifier | Accuracy | Precision (wt.) | Recall (wt.) | F1 (wt.) | ROC AUC (wt.) |
|---|---|---|---|---|---|
| **Random Forest** | **98.00%** | **0.9813** | **0.9800** | **0.9801** | **0.9963** |
| J48 Decision Tree | 96.67% | 0.9702 | 0.9667 | 0.9668 | 0.9788 |
| SMO (SVM) | 89.67% | 0.9013 | 0.8967 | 0.8975 | 0.9433 |

**Random Forest** is selected as the best model and persisted to `models/best_model.model`. Its confusion matrix shows only 6 misclassifications out of 300 instances — all of them "Moderate Repetitive" cases mistaken for "High Repetitive," with the "Non-Repetitive" class classified perfectly.

### Unsupervised Learning (K-Means)

| K | Within-Cluster SSE | Cluster Sizes |
|---|---|---|
| 2 | 439.60 | [172, 128] |
| 3 | 390.96 | [93, 91, 116] |
| 4 | 351.63 | [74, 73, 95, 58] |

SSE decreases as K increases (expected), but no K cleanly separates all three classes into pure clusters — cluster assignments overlap with the true labels rather than matching them one-to-one, suggesting the three repetitive categories aren't fully separable on the numeric features alone without the categorical context Random Forest also uses.

### Association Rule Mining (Apriori)

Top rules from the class-association run (minSupport = 0.20, minConfidence = 0.70):

| Rule | Confidence | Lift |
|---|---|---|
| `total_hearings ≤ 4.5` → `repetitive = Non-Repetitive` | 1.00 | 2.91 |
| `repetitive = High Repetitive` → `total_hearings > 7.5` | 1.00 | 2.88 |
| `total_hearings (4.5–7.5]` → `repetitive = Moderate Repetitive` | 0.90 | 2.42 |

The strongest, most consistent signal across all rule sets is `total_hearings` itself — low hearing counts almost perfectly predict "Non-Repetitive," and high hearing counts almost perfectly predict "High Repetitive," which lines up with the supervised learning results above.

### Model Persistence Demo

After serializing and reloading the Random Forest model from disk, it correctly predicted **5 out of 5** demo instances, confirming the save/load round-trip works correctly.

## Limitations

- The dataset is relatively small (300 labeled cases after feature derivation), which limits how confidently the classifiers' performance generalizes.
- 98% accuracy on 300 instances should be read cautiously — with this few samples per class, a handful of additional hard cases could shift the numbers meaningfully. A larger holdout or external test set would strengthen the claim.
- Association rule thresholds (`minSupport`, `minConfidence`) are fixed rather than tuned, so some plausible rules may be filtered out and vice versa.
- The Weka library path is hardcoded for the original development machine and needs manual correction on a new setup (see above).
