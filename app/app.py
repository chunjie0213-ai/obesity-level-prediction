# ============================================================
# app.py - Lumina Health Analytics
# Obesity Level Prediction & Risk Assessment Prototype
# Model: Decision Tree Classifier
# Brand: Green Leaf + Charcoal + White
# ============================================================

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import os
import base64

# ----------------------------------------------------------
# Page Configuration
# ----------------------------------------------------------
st.set_page_config(
    page_title="Lumina Health Analytics",
    page_icon="�",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ----------------------------------------------------------
# Load Logo as Base64
# ----------------------------------------------------------
BASE_DIR = os.path.dirname(__file__)
LOGO_PATH = os.path.join(BASE_DIR, "logo.png")

def get_logo_base64():
    if os.path.exists(LOGO_PATH):
        with open(LOGO_PATH, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return None

logo_b64 = get_logo_base64()

# ----------------------------------------------------------
# Lumina Brand Color Palette (from logo)
# ----------------------------------------------------------
# Primary Green (leaf):     #6db33f / #7ab648
# Secondary Green (glow):   #a4d65e / #8cc63f
# Dark Charcoal (text):     #3d3d3d / #333333
# Medium Gray:              #6c757d
# Light Gray (bg):          #f4f5f0 / #f0f1ec
# White:                    #ffffff
# Accent Green Light:       #e8f5e1
# Accent Green Hover:       #5a9e32

# ----------------------------------------------------------
# Custom CSS - Lumina Brand Identity
# ----------------------------------------------------------
st.markdown("""
<style>
    /* Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;500;600;700&display=swap');
    
    html, body, [class*="st-"] {
        font-family: 'Inter', sans-serif;
    }
    
    /* ---- Page Background ---- */
    .stApp {
        background: linear-gradient(170deg, #f4f5f0 0%, #eef0ea 40%, #f8f9f5 100%);
    }
    
    /* ---- Main Header ---- */
    .lumina-header {
        background: linear-gradient(135deg, #ffffff 0%, #f4f5f0 100%);
        padding: 1.8rem 2.5rem;
        border-radius: 18px;
        margin-bottom: 1.8rem;
        border: 1px solid #e0e3da;
        box-shadow: 0 4px 24px rgba(109, 179, 63, 0.08), 0 1px 4px rgba(0,0,0,0.04);
        display: flex;
        align-items: center;
        gap: 1.5rem;
    }
    .lumina-header .logo-img {
        width: 80px;
        height: 80px;
        border-radius: 14px;
        object-fit: contain;
    }
    .lumina-header .header-text h1 {
        font-family: 'Outfit', sans-serif;
        color: #3d3d3d;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .lumina-header .header-text h1 span {
        color: #6db33f;
    }
    .lumina-header .header-text p {
        color: #6c757d;
        font-size: 0.95rem;
        margin: 0.3rem 0 0 0;
        font-weight: 400;
    }
    
    /* ---- Section Headers ---- */
    .section-header {
        background: linear-gradient(135deg, #ffffff 0%, #f4f5f0 100%);
        padding: 0.75rem 1.2rem;
        border-radius: 10px;
        border-left: 4px solid #6db33f;
        margin-bottom: 1rem;
        font-weight: 600;
        font-size: 1.05rem;
        color: #3d3d3d;
        box-shadow: 0 1px 6px rgba(0,0,0,0.03);
    }
    
    /* ---- Result Cards ---- */
    .result-card {
        padding: 1.8rem 2rem;
        border-radius: 16px;
        margin: 1rem 0;
        text-align: center;
        box-shadow: 0 6px 24px rgba(0,0,0,0.06);
        backdrop-filter: blur(4px);
    }
    .result-healthy {
        background: linear-gradient(135deg, #e8f5e1 0%, #d4edcc 100%);
        border: 2px solid #6db33f;
    }
    .result-healthy h2 { color: #2d6a14; margin: 0; font-family: 'Outfit', sans-serif; }
    .result-healthy p { color: #3d8b1e; font-size: 1rem; }
    
    .result-moderate {
        background: linear-gradient(135deg, #fef9e7 0%, #fdf3cd 100%);
        border: 2px solid #d4a017;
    }
    .result-moderate h2 { color: #7d6008; margin: 0; font-family: 'Outfit', sans-serif; }
    .result-moderate p { color: #9a7a0a; font-size: 1rem; }
    
    .result-high {
        background: linear-gradient(135deg, #fde8e8 0%, #f8d0d0 100%);
        border: 2px solid #c0392b;
    }
    .result-high h2 { color: #721c24; margin: 0; font-family: 'Outfit', sans-serif; }
    .result-high p { color: #a71d2a; font-size: 1rem; }
    
    /* ---- Metric Card ---- */
    .metric-card {
        background: #ffffff;
        padding: 1.3rem;
        border-radius: 14px;
        box-shadow: 0 2px 12px rgba(109, 179, 63, 0.08);
        text-align: center;
        border: 1px solid #e0e3da;
    }
    .metric-card h3 {
        color: #6db33f;
        font-size: 1.6rem;
        margin: 0;
        font-weight: 700;
        font-family: 'Outfit', sans-serif;
    }
    .metric-card p {
        color: #6c757d;
        font-size: 0.82rem;
        margin: 0.3rem 0 0 0;
    }
    
    /* ---- Sidebar ---- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #3d3d3d 0%, #2b2b2b 50%, #333333 100%);
    }
    [data-testid="stSidebar"] [data-testid="stMarkdown"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdown"] li,
    [data-testid="stSidebar"] [data-testid="stMarkdown"] span {
        color: #d4d4d4 !important;
    }
    [data-testid="stSidebar"] [data-testid="stMarkdown"] h3,
    [data-testid="stSidebar"] [data-testid="stMarkdown"] strong {
        color: #a4d65e !important;
    }
    [data-testid="stSidebar"] hr {
        border-color: rgba(164, 214, 94, 0.2) !important;
    }
    
    /* ---- Sidebar Metrics ---- */
    [data-testid="stSidebar"] [data-testid="stMetricValue"] {
        color: #a4d65e !important;
        font-family: 'Outfit', sans-serif;
    }
    [data-testid="stSidebar"] [data-testid="stMetricLabel"] p {
        color: #b0b0b0 !important;
    }
    
    /* ---- Buttons ---- */
    .stButton > button {
        background: linear-gradient(135deg, #6db33f 0%, #5a9e32 50%, #4a8c28 100%);
        color: white !important;
        font-weight: 600;
        font-size: 1.05rem;
        padding: 0.75rem 2.5rem;
        border-radius: 12px;
        border: none;
        box-shadow: 0 4px 18px rgba(109, 179, 63, 0.35);
        transition: all 0.3s ease;
        width: 100%;
        letter-spacing: 0.3px;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #5a9e32 0%, #4a8c28 50%, #3d7d20 100%);
        transform: translateY(-2px);
        box-shadow: 0 6px 24px rgba(109, 179, 63, 0.5);
        color: white !important;
    }
    .stButton > button:active {
        transform: translateY(0px);
    }
    
    /* ---- Radio / Slider overrides ---- */
    .stRadio > div > label > div:first-child {
        color: #3d3d3d;
    }
    
    /* ---- Data table styling ---- */
    .stDataFrame {
        border-radius: 10px;
        overflow: hidden;
    }
    
    /* ---- Custom Divider ---- */
    .custom-divider {
        height: 2px;
        background: linear-gradient(90deg, transparent, #6db33f, transparent);
        margin: 1.5rem 0;
        border: none;
        opacity: 0.4;
    }
    
    /* ---- Streamlit default overrides ---- */
    .stSelectbox label, .stSlider label, .stRadio label, .stNumberInput label {
        color: #3d3d3d !important;
        font-weight: 500;
    }
    
    /* Success / Warning / Error boxes */
    .stSuccess { border-left-color: #6db33f !important; }
    
    /* ---- Hide branding ---- */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    
    /* ---- Leaf accent decoration ---- */
    .leaf-accent {
        display: inline-block;
        color: #6db33f;
        font-size: 1.2rem;
    }
</style>
""", unsafe_allow_html=True)

# ----------------------------------------------------------
# Load Models & Metadata
# ----------------------------------------------------------
@st.cache_resource
def load_all_models():
    models = {}
    
    # Decision Tree
    try:
        models["Decision Tree"] = (
            joblib.load(os.path.join(BASE_DIR, "best_model.pkl")),
            joblib.load(os.path.join(BASE_DIR, "label_encoder.pkl")),
            json.load(open(os.path.join(BASE_DIR, "model_metadata.json"), "r"))
        )
    except: pass
        
    # Random Forest
    try:
        models["Random Forest"] = (
            joblib.load(os.path.join(BASE_DIR, "rf_model.pkl")),
            joblib.load(os.path.join(BASE_DIR, "rf_label_encoder.pkl")),
            json.load(open(os.path.join(BASE_DIR, "rf_model_metadata.json"), "r"))
        )
    except: pass
        
    # LightGBM
    try:
        models["LightGBM"] = (
            joblib.load(os.path.join(BASE_DIR, "lgbm_model.pkl")),
            joblib.load(os.path.join(BASE_DIR, "lgbm_label_encoder.pkl")),
            json.load(open(os.path.join(BASE_DIR, "lgbm_model_metadata.json"), "r"))
        )
    except Exception as e:
        models["LightGBM_Error"] = str(e)
        pass
        
    # XGBoost (Gradient Boosting)
    try:
        models["XGBoost"] = (
            joblib.load(os.path.join(BASE_DIR, "gb_model.pkl")),
            joblib.load(os.path.join(BASE_DIR, "gb_label_encoder.pkl")),
            json.load(open(os.path.join(BASE_DIR, "gb_model_metadata.json"), "r"))
        )
    except: pass
        
    return models

MODELS = load_all_models()

if "LightGBM_Error" in MODELS:
    st.error(f"⚠️ Failed to load LightGBM Model: {MODELS['LightGBM_Error']}")
    st.info("You may need to run `!pip install lightgbm` in your Jupyter Notebook and restart.")
    
# Remove the error key so it doesn't break other dictionary operations
error_msg = MODELS.pop("LightGBM_Error", None)

if not MODELS:
    st.error("No models found!")
    st.stop()
    
# For encode_input fallback (using first available model's metadata)
_, _, default_metadata = list(MODELS.values())[0]

# Auto-assign primary model (Decision Tree preferred, otherwise first available)
primary_model_name = "Decision Tree" if "Decision Tree" in MODELS else list(MODELS.keys())[0]
model, label_encoder, metadata = MODELS[primary_model_name]

# ----------------------------------------------------------
# Ordinal Encoding Mappings (must match training)
# ----------------------------------------------------------
ORDINAL_MAPS = default_metadata["ordinal_mappings"]

def encode_input(input_dict):
    """Encode user input to match training format.
    
    All categorical variables (FAVC, CAEC, CALC, Gender, etc.) are
    passed as string values and ordinally encoded here using ORDINAL_MAPS.
    Numerical variables (Age, FCVC, NCP, CH2O, FAF, TUE) are passed
    directly since the UI ranges match the dataset ranges.
    """
    encoded = {}
    for col in default_metadata["feature_columns"]:
        val = input_dict[col]
        if col in ORDINAL_MAPS:
            if isinstance(val, str):
                categories = ORDINAL_MAPS[col]
                encoded[col] = categories.index(val) if val in categories else -1
            else:
                encoded[col] = val
        else:
            encoded[col] = val
    return encoded

# ----------------------------------------------------------
# Risk Classification
# ----------------------------------------------------------
RISK_LEVELS = {
    "Insufficient_Weight": ("low", "Underweight", 
        "Your results suggest you are underweight. Consider consulting a nutritionist to develop a balanced meal plan that supports healthy weight gain."),
    "Normal_Weight": ("low", "Normal / Healthy", 
        "Great news! Your lifestyle indicators suggest a healthy weight status. Continue maintaining your balanced diet and regular physical activity."),
    "Overweight_Level_I": ("moderate", "Overweight (Level I)", 
        "You are slightly above normal weight range. Small adjustments to your diet and increasing physical activity can help you return to a healthy range."),
    "Overweight_Level_II": ("moderate", "Overweight (Level II)", 
        "Your indicators suggest a moderate overweight status. Consider reducing high-calorie food intake and increasing your weekly exercise frequency."),
    "Obesity_Type_I": ("high", "Obesity (Type I)", 
        "Clinical attention is recommended. A structured weight management program combining dietary changes and supervised exercise should be considered."),
    "Obesity_Type_II": ("high", "Obesity (Type II)", 
        "Significant health risk detected. Urgent lifestyle intervention is needed. Consult a healthcare professional for a personalized weight management plan."),
    "Obesity_Type_III": ("high", "Obesity (Type III - Morbid)", 
        "Critical health risk. Immediate clinical intervention, dietary restructuring, and potentially supervised medical treatment are strongly recommended."),
}

# ----------------------------------------------------------
# Benchmark Metrics (from model evaluation reports)
# These are pre-computed during model training/evaluation
# ----------------------------------------------------------
BENCHMARK_METRICS = {
    "Decision Tree": {
        "Accuracy (%)": 73.52,
        "F1 Score (%)": 73.33,
        "Precision (%)": None,   # not provided
        "Recall (%)": None,      # not provided
        "Specificity (%)": 95.59,
        "AUC (%)": 85.20,
    },
    "Random Forest": {
        "Accuracy (%)": 87.23,
        "F1 Score (%)": 87.44,
        "Precision (%)": None,
        "Recall (%)": None,
        "Specificity (%)": 99.52,
        "AUC (%)": 98.03,
    },
    "XGBoost": {
        "Accuracy (%)": 84.16,
        "F1 Score (%)": 83.86,
        "Precision (%)": None,
        "Recall (%)": None,
        "Specificity (%)": 92.86,
        "AUC (%)": 95.01,
    },
    "LightGBM": {
        "Accuracy (%)": 86.52,
        "F1 Score (%)": 86.58,
        "Precision (%)": None,
        "Recall (%)": None,
        "Specificity (%)": 96.44,
        "AUC (%)": 97.97,
    },
}

# ----------------------------------------------------------
# Sidebar
# ----------------------------------------------------------
with st.sidebar:
    # Logo in sidebar
    if logo_b64:
        st.markdown(f"""
        <div style="text-align: center; padding: 1rem 0 0.5rem 0;">
            <img src="data:image/png;base64,{logo_b64}" 
                 style="width: 140px; border-radius: 12px; filter: drop-shadow(0 2px 8px rgba(109,179,63,0.3));" />
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### Lumina Health Analytics")
    
    st.markdown("""
    **About This Tool**
    
    This prototype compares four machine learning models trained on 
    lifestyle and dietary data to predict obesity risk levels.
    
    ✅ Decision Tree  
    ✅ Random Forest  
    ✅ LightGBM  
    ✅ XGBoost
    
    **Classification Targets**
    """)
    for cls in metadata["target_classes"]:
        risk, label, _ = RISK_LEVELS[cls]
        if risk == "low":
            dot = "�"
        elif risk == "moderate":
            dot = "🟡"
        else:
            dot = "🔴"
        st.markdown(f"{dot} {label}")
    
    st.markdown("---")
    st.caption("Developed by Lumina Health Analytics Team (2023)")

# ----------------------------------------------------------
# Main Header with Logo
# ----------------------------------------------------------
if logo_b64:
    st.markdown(f"""
    <div class="lumina-header">
        <img src="data:image/png;base64,{logo_b64}" class="logo-img" />
        <div class="header-text">
            <h1><span>Lumina</span> Health Analytics</h1>
            <p>Obesity Risk Assessment & Multi-Model Comparison</p>
        </div>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div class="lumina-header">
        <div class="header-text">
            <h1>🌿 <span>Lumina</span> Health Analytics</h1>
            <p>Obesity Risk Assessment & Multi-Model Comparison</p>
        </div>
    </div>
    """, unsafe_allow_html=True)

# ----------------------------------------------------------
# Input Form
# ----------------------------------------------------------
col1, col2 = st.columns(2, gap="large")

with col1:
    st.markdown('<div class="section-header">🧬 Personal & Biological Info</div>', unsafe_allow_html=True)
    
    gender = st.radio("Gender", ["Female", "Male"], horizontal=True,
                       help="Select your biological gender")
    
    age = st.slider("Age", min_value=14, max_value=61, value=25, step=1,
                     help="Your current age (14-61)")
    
    family_history = st.radio("Family History of Overweight?", ["yes", "no"], horizontal=True,
                               help="Does any immediate family member have a history of being overweight?")
    
    scc = st.radio("Do you monitor daily calorie consumption?", ["yes", "no"], horizontal=True,
                    help="SCC - Self-monitoring of calorie consumption")

with col2:
    st.markdown('<div class="section-header">🥗 Dietary Habits</div>', unsafe_allow_html=True)
    
    favc = st.radio("Frequent High Caloric Food Consumption", ["yes", "no"], horizontal=True,
                     help="FAVC - Do you frequently consume high-calorie foods?")
    
    fcvc = st.slider("Vegetable Consumption Frequency", 
                      min_value=1.0, max_value=3.0, value=2.0, step=0.01,
                      format="%.2f",
                      help="FCVC - How often do you eat vegetables? (1=Never, 3=Always)")
    
    caec = st.selectbox("Food Consumption Between Meals",
                         ["no", "Sometimes", "Frequently", "Always"], index=1,
                         help="CAEC - How often do you eat between main meals?")
    
    ncp = st.slider("Number of Main Meals Daily", 
                     min_value=1, max_value=4, value=3, step=1,
                     help="NCP - How many main meals do you eat per day? (1-4)")
    
    ch2o = st.number_input("Daily Water Intake (Liters)", 
                            min_value=1.0, max_value=3.0, value=2.0, step=0.01,
                            format="%.2f",
                            help="CH2O - How many liters of water do you drink daily? (1-3L)")

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

col3, col4 = st.columns(2, gap="large")

with col3:
    st.markdown('<div class="section-header">🏃 Lifestyle & Activity</div>', unsafe_allow_html=True)
    
    faf = st.slider("Physical Activity Frequency", 
                     min_value=0, max_value=3, value=2, step=1,
                     help="FAF - How often do you engage in physical activity? (0=None, 3=Very Active)")
    
    tue = st.number_input("Time Using Technology Devices (Hours/Day)", 
                           min_value=0.0, max_value=24.0, value=1.0, step=0.01,
                           format="%.2f",
                           help="TUE - How many hours daily do you spend on phones, games, TV, etc.? (0-24 hours)")
    
    calc = st.selectbox("Alcohol Consumption",
                         ["no", "Sometimes", "Frequently", "Always"], index=0,
                         help="CALC - How often do you consume alcohol?")

with col4:
    st.markdown('<div class="section-header">🚌 Transportation</div>', unsafe_allow_html=True)
    
    mtrans = st.selectbox("Primary Mode of Transport", 
                           ["Public_Transportation", "Walking", "Automobile", "Motorbike", "Bike"],
                           index=0,
                           help="MTRANS - Your most frequently used mode of transportation")
    
    # Visual summary of inputs
    st.markdown('<div class="section-header">📋 Input Summary</div>', unsafe_allow_html=True)
    
    summary_data = {
        "Variable": ["Gender", "Age", "Family History", 
                      "High Caloric Food (FAVC)", "Vegetable Freq (FCVC)", 
                      "Meals/Day (NCP)", "Snacking (CAEC)", 
                      "Water (L)", "Calorie Monitor (SCC)", 
                      "Exercise (Days/Wk)", "Tech Use (Hrs/Day)", 
                      "Alcohol (CALC)", "Transport"],
        "Value": [gender, str(age), family_history, 
                  favc, str(fcvc), str(ncp), caec,
                  f"{ch2o}L", scc, str(faf), f"{tue}h", 
                  calc, mtrans]
    }
    st.dataframe(pd.DataFrame(summary_data), width='stretch', hide_index=True)

st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)

# ----------------------------------------------------------
# Prediction
# ----------------------------------------------------------
st.markdown('<div class="section-header">📊 Health Risk Analysis</div>', unsafe_allow_html=True)

# Center the button
col_btn_left, col_btn_center, col_btn_right = st.columns([1, 2, 1])
with col_btn_center:
    analyze_clicked = st.button("🍃  Analyze Health Risk", use_container_width=True)

if analyze_clicked:
    # All UI ranges now directly match the dataset ranges, no scaling needed
    input_data = {
        "Gender": gender,
        "Age": float(age),
        "family_history_with_overweight": family_history,
        "FAVC": favc,
        "FCVC": float(fcvc),
        "NCP": float(ncp),
        "CAEC": caec,
        "CH2O": float(ch2o),
        "SCC": scc,
        "FAF": float(faf),
        "TUE": float(tue),
        "CALC": calc,
        "MTRANS": mtrans,
    }
    
    # Encode the input
    encoded = encode_input(input_data)
    
    # Create DataFrame with correct column order
    input_df = pd.DataFrame([encoded], columns=metadata["feature_columns"])
    
    # Make prediction
    prediction_encoded = model.predict(input_df)[0]
    prediction_proba = model.predict_proba(input_df)[0]
    
    # Decode prediction
    predicted_class = label_encoder.inverse_transform([prediction_encoded])[0]
    risk_level, risk_label, recommendation = RISK_LEVELS[predicted_class]
    confidence = prediction_proba[prediction_encoded] * 100
    
    st.markdown("---")
    
    # Display result card based on risk level
    if risk_level == "low":
        st.markdown(f"""
        <div class="result-card result-healthy">
            <h2>🍃 {primary_model_name} Predicted Status: {risk_label}</h2>
            <p>Confidence: {confidence:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
        st.success(f"**Recommendation:** {recommendation}")
        
    elif risk_level == "moderate":
        st.markdown(f"""
        <div class="result-card result-moderate">
            <h2>⚠️ {primary_model_name} Predicted Status: {risk_label}</h2>
            <p>Confidence: {confidence:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
        st.warning(f"**Recommendation:** {recommendation}")
        
    else:  # high risk
        st.markdown(f"""
        <div class="result-card result-high">
            <h2>🚨 {primary_model_name} Predicted Status: {risk_label}</h2>
            <p>Confidence: {confidence:.1f}%</p>
        </div>
        """, unsafe_allow_html=True)
        st.error(f"**Recommendation:** {recommendation}")
    
    st.markdown("---")
    st.markdown('<div class="section-header">🤖 All-Model Comparison</div>', unsafe_allow_html=True)
    st.markdown("Showing predictions from **all 4 models** on the inputs you provided.")

    # ── Collect predictions from every loaded model ──────────────────────────
    all_preds = []
    model_names_in_order = ["Decision Tree", "Random Forest", "LightGBM", "XGBoost"]

    for m_name in model_names_in_order:
        if m_name not in MODELS:
            all_preds.append({
                "Model": m_name,
                "Prediction": "N/A (model not loaded)",
                "Confidence (%)": 0.0,
                "Train Acc (%)": 0.0,
                "Test Acc (%)": 0.0,
                "_proba": None,
                "_classes": None,
            })
            continue
        m_model, m_le, m_meta = MODELS[m_name]
        try:
            m_enc = m_model.predict(input_df)[0]
            m_proba = m_model.predict_proba(input_df)[0]
            m_class = m_le.inverse_transform([m_enc])[0]
            all_preds.append({
                "Model": m_name,
                "Prediction": m_class.replace("_", " "),
                "Confidence (%)": round(m_proba[m_enc] * 100, 1),
                "Train Acc (%)": round(m_meta.get("train_accuracy", 0) * 100, 1),
                "Test Acc (%)": round(m_meta.get("test_accuracy", 0) * 100, 1),
                "_proba": m_proba,
                "_classes": m_le.classes_,
            })
        except Exception as e:
            all_preds.append({
                "Model": m_name, "Prediction": f"Error: {e}",
                "Confidence (%)": 0.0, "Train Acc (%)": 0.0, "Test Acc (%)": 0.0,
                "_proba": None, "_classes": None,
            })

    # ── 1.  Probability Distribution  — 2×2 grid ─────────────────────────────
    st.markdown("### 📊 Probability Distribution per Model")
    grid = st.columns(2)
    for i, row in enumerate(all_preds):
        with grid[i % 2]:
            if row["_proba"] is not None:
                proba_df = pd.DataFrame({
                    "Category": [c.replace("_", " ") for c in row["_classes"]],
                    "Probability (%)": [round(p * 100, 2) for p in row["_proba"]]
                }).sort_values("Probability (%)", ascending=False).reset_index(drop=True)

                icon = "🏆" if row["Model"] == primary_model_name else "📈"
                st.markdown(f"**{icon} {row['Model']}** &nbsp; <span style='color:#6c757d;font-size:.88em'>Predicted: *{row['Prediction']}* ({row['Confidence (%)']:.1f}%)</span>", unsafe_allow_html=True)
                st.bar_chart(proba_df.set_index("Category"), color="#6db33f")
            else:
                st.markdown(f"**{row['Model']}**")
                st.warning("Model not available yet.")

    # ── 2.  Side-by-side Model Accuracy Comparison ───────────────────────────
    st.markdown("### 🎯 Model Accuracy Comparison (Train vs Test)")
    acc_data = {
        row["Model"]: {"Training Acc (%)": row["Train Acc (%)"], "Test Acc (%)": row["Test Acc (%)"]}
        for row in all_preds
    }
    acc_df = pd.DataFrame(acc_data).T
    st.bar_chart(acc_df, color=["#6db33f", "#3498db"])

    # ── 3.  Summary table ────────────────────────────────────────────────────
    st.markdown("### 📋 Prediction Summary")
    summary_df = pd.DataFrame([{
        "Model": r["Model"],
        "Prediction": r["Prediction"],
        "Confidence (%)": r["Confidence (%)"],
        "Test Acc (%)": r["Test Acc (%)"]
    } for r in all_preds])
    st.dataframe(summary_df, use_container_width=True, hide_index=True)



# ----------------------------------------------------------
# Always-visible Model Benchmarks Section
# ----------------------------------------------------------
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
st.markdown('<div class="section-header">📊 Model Performance Benchmarks</div>', unsafe_allow_html=True)
st.markdown("Evaluation metrics computed on the held-out **test set** across all four models.")

bench_rows_always = []
for m_name in ["Decision Tree", "Random Forest", "XGBoost", "LightGBM"]:
    bm = BENCHMARK_METRICS.get(m_name, {})
    bench_rows_always.append({
        "Model": m_name,
        "Accuracy (%)": bm.get("Accuracy (%)", "-"),
        "F1 Score (%)": bm.get("F1 Score (%)", "-"),
        "Specificity (%)": bm.get("Specificity (%)", "-"),
        "AUC (%)": bm.get("AUC (%)", "-"),
    })
bench_df_always = pd.DataFrame(bench_rows_always)
st.dataframe(bench_df_always, use_container_width=True, hide_index=True)

# ----------------------------------------------------------
# Footer
# ----------------------------------------------------------
st.markdown('<div class="custom-divider"></div>', unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; color: #6c757d; font-size: 0.85rem; padding: 1rem;">
    <strong style="color: #3d3d3d;">Lumina Health Analytics</strong> 
    <span style="color: #6db33f;">|</span> Obesity Risk Assessment Prototype<br>
    Models: Decision Tree · Random Forest · XGBoost · LightGBM
    <span style="color: #6db33f;">|</span> Dataset: 2,111 records 
    <span style="color: #6db33f;">|</span> 13 lifestyle features<br>
    <em>Disclaimer: This tool is for educational and research purposes only. 
    It is not a substitute for professional medical advice.</em>
</div>
""", unsafe_allow_html=True)
