# Predictive Maintenance for Rotating Industrial Equipment

Binary classification of industrial machine failure from process telemetry, built for the
Vortex Tech AI & ML Internship (Week 2 — Classification Model).

## Objective

Predict `Machine_failure` (0/1) from process sensor readings (temperature, torque, rotational
speed, tool wear) so maintenance can be scheduled proactively instead of reactively.

## Dataset

Schema and failure physics mirror the **AI4I 2020 Predictive Maintenance Dataset** (UCI Machine
Learning Repository, 10,000 rows):
https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

This repo generates an offline synthetic dataset with the same columns and failure-rate imbalance
so the notebook runs without internet access. Swap the generation cell for
`pd.read_csv("predictive_maintenance.csv")` once you've downloaded the real file — no other cell
changes.

## Machine Learning Models

- Logistic Regression (baseline, `class_weight='balanced'`)
- Decision Tree Classifier (`max_depth=6`, `class_weight='balanced'`)
- Random Forest (bonus ensemble) + `GridSearchCV` hyperparameter tuning

## Technologies Used

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Jupyter Notebook

## Folder Structure

```
.
├── predictive_maintenance_classification.ipynb   # main notebook
├── predictive_maintenance.csv                     # generated/downloaded dataset
├── README.md
└── requirements.txt
```

## Installation

```bash
pip install pandas numpy matplotlib seaborn scikit-learn jupyter
```

## How to Run

```bash
jupyter notebook predictive_maintenance_classification.ipynb
```
Run all cells top to bottom. The dataset is generated in-notebook; no external download required
to reproduce results, though swapping in the real UCI CSV is a one-line change (see Dataset
section above).

## Results

| Metric | Logistic Regression | Decision Tree | Random Forest (tuned) |
|---|---|---|---|
| Accuracy | ~0.76 | ~0.76 | ~0.80 |
| Precision | ~0.42 | ~0.42 | ~0.47 |
| Recall | ~0.83 | ~0.76 | ~0.73 |
| F1 | ~0.56 | ~0.54 | ~0.57 |
| ROC AUC | ~0.88 | ~0.83 | ~0.86 |

Logistic Regression gave the strongest recall/AUC trade-off on this run — most relevant for a
predictive-maintenance context where missing a real failure is costlier than a false alarm.

## Future Work

- Use the real AI4I 2020 CSV / live IIoT stream instead of the synthetic generator
- Handle class imbalance with SMOTE or `scale_pos_weight`-style boosting (XGBoost/LightGBM)
- Tune the decision threshold against the real cost ratio of false negatives vs. false positives
- Extend to time-series / sliding-window features for degradation trend detection
- Deploy as a scoring API feeding a maintenance dashboard

## Author

Mechatronics Engineering Intern — Vortex Tech AI & ML Internship Program 2026
