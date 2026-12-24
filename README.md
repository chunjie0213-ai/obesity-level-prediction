# Obesity Level Prediction

A Streamlit app that estimates one of seven obesity levels from lifestyle answers, and compares four tree-based models side by side. Team coursework at TAR UMT.

> For learning only. It is not a medical device and does not give medical advice, a diagnosis or treatment. If you are worried about your health, speak to a doctor.

## My part

I built the Decision Tree model. Teammates built the other models and the rest of the project.

## Results

Test accuracy on 423 held-out records:

| Model | Reported in the app | Saved model in this repository |
|---|---:|---:|
| Random Forest | 87.23% | 87.23% |
| LightGBM | 86.52% | 85.34% |
| Gradient Boosting (shown as "XGBoost") | 84.16% | 81.80% |
| Decision Tree | 73.52% | 73.52% |

Two things to know:

- The model labelled "XGBoost" in the app and charts is scikit-learn's `GradientBoostingClassifier`, not the XGBoost library.
- For two models, the saved file is from a different training run than the reported score, so the numbers differ slightly.

Height and weight are left out on purpose. Obesity level is normally calculated from them, so including them would give the answer away. The models use 13 answers instead, such as age, family history, eating habits, water intake, exercise and transport.

All four score much higher on the training data (94% to 100%), so they overfit to some degree.

![Accuracy of the four models](assets/accuracy_comparison.png)

## Run it

Needs Python 3.11 to 3.13. On macOS, LightGBM also needs OpenMP: `brew install libomp`.

```bash
git clone https://github.com/chunjie0213-ai/obesity-level-prediction.git
cd obesity-level-prediction
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install streamlit pandas numpy joblib scikit-learn==1.8.0 lightgbm
streamlit run app/app.py
```

Open http://localhost:8501. The trained models are included, so no training is needed. Keep scikit-learn at 1.8.0: with other versions some models may fail to load, and the app then leaves them out without a warning.

The model files are Python pickles, which can run code when loaded. Only use the ones from this repository or ones you trained yourself.

## What is here

| Path | Contents |
|---|---|
| `app/` | The Streamlit app, trained models and their metadata |
| `data/ObesityDataSet.csv` | The dataset, 2,111 records |
| `notebooks/` | Data exploration, preparation and training |
| `scripts/` | Scripts that train two of the models and draw the charts |
| `docs/` | Project report |
| `assets/` | Charts |

## Data

*Estimation of Obesity Levels Based On Eating Habits and Physical Condition*, UCI Machine Learning Repository, [doi.org/10.24432/C5H31Z](https://doi.org/10.24432/C5H31Z). It covers people in Mexico, Peru and Colombia, and most records were generated synthetically, so results may not hold for other groups.
