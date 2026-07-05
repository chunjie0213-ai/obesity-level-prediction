# 🌿 Lumina Health Analytics - Obesity Risk Assessment

<div align="center">
  <img src="app/logo.png" alt="Lumina Health Analytics Logo" width="150" />
</div>
<br>

**Obesity Level Prediction & Risk Assessment** is a data science project that aims to predict obesity risk levels based on an individual's lifestyle and dietary habits. It utilizes four different machine learning models and presents the results through a modern, user-friendly interactive web application.

---

## 👥 Team
This project was successfully completed as a collaborative effort by our team of **4 members**. Together, we performed data analysis, trained machine learning models, and developed the frontend prototype.
- **Chunjietan** (and 3 other amazing collaborators)

---

## ✨ Features
- **Multi-Model Predictions**: The application evaluates inputs using four state-of-the-art machine learning models:
  - 🌳 Decision Tree
  - 🌲 Random Forest
  - ⚡ XGBoost
  - 🚀 LightGBM
- **Interactive UI**: A highly professional, clean, and responsive web interface built with Streamlit, incorporating modern design aesthetics.
- **Comprehensive Risk Analysis**: Takes 13 lifestyle features (such as daily water intake, frequency of physical activity, and family history) to calculate a confidence score and risk level (from Insufficient Weight to Obesity Type III).
- **Personalized Recommendations**: Provides actionable feedback based on the predicted health status.

---

## 📂 Project Structure

```text
ObesityLevels_DS Assignment/
├── README.md                           <- Project documentation (You are here!)
├── app/                                <- Application source code and trained models
│   ├── app.py                          <- Main Streamlit application
│   ├── logo.png                        <- Lumina brand logo
│   └── *.pkl / *.json                  <- Serialized models and metadata
├── assets/                             <- Data visualization charts (PNGs)
├── data/                               <- Dataset directory
│   └── ObesityDataSet.csv              <- Raw and synthetic obesity dataset
├── docs/                               <- Project documentation
│   └── DS_Assignment.pdf               <- Assignment brief/report
├── notebooks/                          <- Jupyter notebooks for EDA and training
│   └── obesity_level_prediction.ipynb
└── scripts/                            <- Python scripts for model comparison charts
    ├── accuracy_comparison.py
    ├── auc_bar_chart.py
    ├── f1_score_comparison.py
    ├── leaf_wise_gradient_boosting.py
    └── xg_boost.py
```

---

## 🚀 Getting Started

### Prerequisites
Make sure you have Python installed. We recommend using Python 3.8 or newer.

### Installation
1. **Clone the repository** (if hosted on GitHub):
   ```bash
   git clone https://github.com/your-username/obesity-level-prediction.git
   cd obesity-level-prediction
   ```

2. **Install required packages**:
   You can install the required dependencies directly using pip:
   ```bash
   pip install streamlit pandas numpy scikit-learn xgboost lightgbm
   ```

### Running the Application
To run the Streamlit frontend locally, execute the following command from the root directory:
```bash
streamlit run app/app.py
```

The application will launch in your default web browser at `http://localhost:8501`.

---

## 📊 Dataset Information
The models were trained on the **Estimation of Obesity Levels Based on Eating Habits and Physical Condition** dataset, which includes data from individuals in Mexico, Peru, and Colombia. It features 17 attributes and 2111 records.

**Target Variable (Risk Levels):**
- Insufficient Weight
- Normal Weight
- Overweight Level I, II
- Obesity Type I, II, III

---

## 🛡️ Disclaimer
*This tool is a prototype developed for educational and research purposes only. It is not a substitute for professional medical advice, diagnosis, or treatment. Always seek the advice of your physician or other qualified health provider with any questions you may have regarding a medical condition.*
