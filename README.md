# Obesity Level Prediction & Risk Assessment

Data science and machine learning web application that classifies obesity risk levels from dietary habits and physical condition features. Developed by a 4-member team at TAR UMT, comparing four tree-based classification models and serving predictions through a Streamlit app.

<div align="center">
  <img src="app/logo.png" alt="Lumina Health Analytics Logo" width="140" />
</div>

## Overview

The project trains and compares four supervised models on the **Estimation of Obesity Levels Based on Eating Habits and Physical Condition** dataset (2,111 records across 7 target classes):

- Decision Tree
- Random Forest
- XGBoost
- LightGBM

The Streamlit interface collects 13 lifestyle and demographic inputs (such as age, family history, water intake, physical activity frequency, and transport mode) and outputs the predicted obesity risk category with model confidence scores.

![Model accuracy comparison](assets/accuracy_comparison.png)

## Project structure

```text
obesity-level-prediction/
├── README.md
├── app/
│   ├── app.py                         Main Streamlit web application
│   ├── logo.png                       Application logo
│   └── *.pkl / *.json                 Serialized models, encoders, and metadata
├── assets/                            Evaluation plots (accuracy, F1, AUC, confusion matrices)
├── data/
│   └── ObesityDataSet.csv             Dataset (2,111 records)
├── docs/
│   └── Obesity_Level_Prediction.pdf   Project report
├── notebooks/
│   └── obesity_level_prediction.ipynb EDA, feature engineering, and training notebook
└── scripts/                           Model training and chart generation scripts
```

## Setup and usage

Requires Python 3.8 or newer.

```bash
git clone https://github.com/chunjie0213-ai/obesity-level-prediction.git
cd obesity-level-prediction
pip install streamlit pandas numpy joblib scikit-learn xgboost lightgbm
streamlit run app/app.py
```

Open `http://localhost:8501` in your browser.

## Target classes

`Insufficient Weight`, `Normal Weight`, `Overweight Level I`, `Overweight Level II`, `Obesity Type I`, `Obesity Type II`, and `Obesity Type III`.

## Disclaimer

This application is an educational prototype and is not a substitute for professional medical advice, diagnosis, or treatment.
