# ICU Mortality Prediction (Structured EHR + Clinical Notes)

Early prediction of in-ICU mortality from the first 24 hours of an ICU stay, combining structured EHR data (demographics, vitals, labs) with clinical notes from MIMIC-III.

## Overview
Four models are compared on the same task:
- Random Forest
- XGBoost
- Wide & Deep neural network
- XGBoost with Sentence-BERT note embeddings (best performing)

## Data
MIMIC-III v1.4 (PATIENTS, ADMISSIONS, ICUSTAYS, CHARTEVENTS, LABEVENTS, NOTEEVENTS). **The data is not included in this repository**; access requires credentialed approval from PhysioNet.

Cohort: adults (18+), first ICU stay only, at least one ICU note, and at least 24 hours in the ICU. All inputs are restricted to the first 24 hours of the stay.

## Pipeline
1. Merge ICU stays, admissions, and patient tables; compute age and the mortality label
2. Extract first-24-hour vitals and labs (processed in chunks, averaged per ICU stay)
3. Clean and concatenate first-24-hour clinical notes (PHI markers removed)
4. Encode notes with TF-IDF + SVD, and with Sentence-BERT (`all-MiniLM-L6-v2`, 384 dimensions reduced to 64 with SVD)
5. Median imputation and standard scaling; 80/20 stratified split (seed 42)
6. Train and evaluate the four models

Identifiers, timestamps, and direct outcome fields (such as DEATHTIME) were removed to prevent leakage.

## Results (test set)
| Metric | Random Forest | Wide & Deep DNN | XGBoost | XGBoost + MiniLM |
|---|---|---|---|---|
| ROC-AUC | 0.871 | 0.877 | 0.862 | **0.900** |
| PR-AUC | 0.496 | 0.520 | 0.485 | **0.580** |
| Recall (mortality) | 0.10 | 0.25 | 0.70 | **0.71** |
| Precision (mortality) | 0.87 | 0.70 | 0.32 | 0.41 |
| F1 (mortality) | 0.18 | 0.37 | 0.44 | **0.52** |
| Accuracy | 0.91 | 0.91 | 0.82 | 0.86 |

Accuracy is misleading here because of class imbalance. Adding clinical-note embeddings gave the largest gains in ROC-AUC, PR-AUC, and F1.

## Limitations and future work
- XGBoost early stopping monitored test-set AUC; a separate validation set would give cleaner estimates.
- Metrics are reported at a 0.5 threshold; threshold tuning and calibration were not explored.
- Features are first-24-hour averages, so temporal trends are not modeled.
- No subgroup or fairness analysis was performed.

## Tech
Python, Pandas, NumPy, Scikit-learn, XGBoost, TensorFlow/Keras, Sentence-Transformers, Google Colab

## Run
Open the notebook in Google Colab and run
