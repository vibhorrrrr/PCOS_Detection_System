import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
import torch
import torch.nn as nn
from torchvision import transforms, models
from torchvision.transforms.functional import InterpolationMode
from PIL import Image
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import os
import sqlite3
import datetime
import json
import shap
from sklearn.model_selection import cross_val_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.image import show_cam_on_image
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import SimpleImputer, KNNImputer, IterativeImputer
from sklearn.calibration import calibration_curve
from sklearn.model_selection import cross_val_predict

# ── API Key ──────────────────────────────────────────────────────────────────
try:
    GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
except Exception:
    GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    st.error("API Key not found! Please set it in .streamlit/secrets.toml")
    st.stop()

st.set_page_config(page_title="PCOS Clinical Report System", page_icon="🔬", layout="wide")

# ── Global CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Source+Serif+4:wght@400;600&display=swap');
html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

.report-card {
    background: #0f1117; border: 1px solid #2a2d3e; border-radius: 12px;
    overflow: hidden; margin-bottom: 24px; box-shadow: 0 4px 24px rgba(0,0,0,0.4);
}
.report-card-header {
    background: linear-gradient(135deg,#1a2744 0%,#0d1b35 100%);
    border-bottom: 2px solid #2563eb; padding: 14px 20px;
    display: flex; align-items: center; gap: 10px;
}
.report-card-header h3 {
    margin: 0; font-family: 'Source Serif 4',serif; font-size: 15px;
    font-weight: 600; color: #e2e8f0; letter-spacing: 0.5px;
}
.report-card-header .badge {
    font-size: 11px; background: #2563eb22; color: #60a5fa;
    border: 1px solid #2563eb55; border-radius: 4px; padding: 2px 8px;
    font-weight: 500; letter-spacing: 0.5px; text-transform: uppercase;
}
.med-table { width: 100%; border-collapse: collapse; font-size: 13.5px; }
.med-table th {
    background: #1a2744; color: #94a3b8; font-weight: 600; font-size: 11px;
    letter-spacing: 1px; text-transform: uppercase; padding: 10px 16px;
    border-bottom: 1px solid #2a2d3e; text-align: left;
}
.med-table td { padding: 10px 16px; border-bottom: 1px solid #1e2130; color: #cbd5e1; vertical-align: top; }
.med-table td.label { color: #94a3b8; font-weight: 500; font-size: 12px; letter-spacing: 0.3px; width: 42%; }
.med-table tr:last-child td { border-bottom: none; }
.med-table tr:hover td { background: #ffffff08; }

.risk-badge-container { display: flex; align-items: center; justify-content: center; padding: 20px 16px; flex-direction: column; gap: 6px; }
.risk-percent { font-size: 48px; font-weight: 700; line-height: 1; font-family: 'Source Serif 4',serif; }
.risk-label { font-size: 12px; letter-spacing: 1.5px; text-transform: uppercase; font-weight: 600; }

.tier-banner {
    border-radius: 10px; padding: 14px 20px; margin-bottom: 20px;
    display: flex; align-items: center; gap: 12px; font-size: 14px;
    font-weight: 500; border: 1px solid;
}
.section-label {
    font-size: 10px; font-weight: 700; letter-spacing: 2px; text-transform: uppercase;
    color: #475569; padding: 8px 16px; background: #0d1120; border-bottom: 1px solid #1e2130;
}
.chip-yes { background:#16422a; color:#4ade80; border:1px solid #166534; border-radius:6px; padding:2px 10px; font-size:12px; font-weight:600; }
.chip-no  { background:#3b1f1f; color:#f87171; border:1px solid #7f1d1d; border-radius:6px; padding:2px 10px; font-size:12px; font-weight:600; }
.chip-na  { background:#1e2130; color:#475569; border:1px solid #2a2d3e; border-radius:6px; padding:2px 10px; font-size:12px; }
.feature-pill { display:inline-block; background:#1e3a5f; color:#93c5fd; border:1px solid #2563eb44; border-radius:20px; padding:3px 12px; font-size:11px; font-weight:500; margin:2px; }
.page-header { background:linear-gradient(135deg,#0d1b35 0%,#111827 100%); border-bottom:2px solid #2563eb; padding:24px 28px 20px; margin-bottom:28px; border-radius:12px; }
</style>
""", unsafe_allow_html=True)

# ── Database ──────────────────────────────────────────────────────────────────
DB_PATH = "data/pcos_history.db"
os.makedirs("data", exist_ok=True)

def init_db():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS history (
        id INTEGER PRIMARY KEY AUTOINCREMENT, username TEXT, timestamp DATETIME,
        age REAL, bmi REAL, cycle_length REAL, cycle_regularity INTEGER,
        weight_gain INTEGER, hirsutism INTEGER, skin_darkening INTEGER,
        pimples INTEGER, fast_food INTEGER, exercise INTEGER,
        risk_lifestyle REAL, risk_image REAL, final_risk REAL, actual_diagnosis TEXT
    )''')
    conn.commit(); conn.close()

init_db()

# ── ML helpers ────────────────────────────────────────────────────────────────
@st.cache_data
def load_training_data():
    feature_map = {
        ' Age (yrs)': 'Age', 'BMI': 'BMI', 'Cycle length(days)': 'Cycle_Length',
        'Cycle(R/I)': 'Cycle_Regularity', 'Weight gain(Y/N)': 'Weight_Gain',
        'hair growth(Y/N)': 'Hirsutism', 'Skin darkening (Y/N)': 'Skin_Darkening',
        'Pimples(Y/N)': 'Pimples', 'Fast food (Y/N)': 'Fast_Food',
        'Reg.Exercise(Y/N)': 'Exercise'
    }
    target_col = 'PCOS (Y/N)'
    try:
        df = pd.read_csv('data/csv/PCOS_data_without_infertility.csv')
        df_sel = df[list(feature_map.keys()) + [target_col]].copy()
        df_sel.rename(columns=feature_map, inplace=True)
        for col in df_sel.columns:
            df_sel[col] = pd.to_numeric(df_sel[col], errors='coerce')
        df_sel['Cycle_Regularity'] = df_sel['Cycle_Regularity'].apply(lambda x: 1 if x == 4 else 0)
        df_sel = df_sel.fillna(df_sel.median())
        return df_sel.drop(columns=[target_col]), df_sel[target_col]
    except Exception:
        return None, None

@st.cache_data
def train_on_features(feature_tuple):
    """Train XGBoost ONLY on the user-provided features. Cached per unique feature set."""
    X_full, y = load_training_data()
    if X_full is None:
        return None
    X = X_full[list(feature_tuple)]
    model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                               eval_metric='logloss', verbosity=0)
    model.fit(X, y)
    return model

# ── Champion / Challenger Registry ───────────────────────────────────────────
MODEL_REGISTRY_PATH = "models/model_registry.json"
_ALL_FEATURES = ("Age", "BMI", "Cycle_Length", "Cycle_Regularity",
                 "Weight_Gain", "Hirsutism", "Skin_Darkening",
                 "Pimples", "Fast_Food", "Exercise")

def load_registry():
    if os.path.exists(MODEL_REGISTRY_PATH):
        with open(MODEL_REGISTRY_PATH) as f:
            return json.load(f)
    return {"active_model": "base", "promoted_at": None,
            "challenger_record_count": 0,
            "challenger_accuracy": None, "champion_accuracy": None}

def save_registry(reg):
    os.makedirs("models", exist_ok=True)
    with open(MODEL_REGISTRY_PATH, "w") as f:
        json.dump(reg, f, indent=2, default=str)

def get_verified_count():
    try:
        conn  = sqlite3.connect(DB_PATH)
        count = pd.read_sql_query(
            "SELECT COUNT(*) as cnt FROM history WHERE actual_diagnosis != 'Pending'", conn
        ).iloc[0]["cnt"]
        conn.close()
        return int(count)
    except Exception:
        return 0

def get_current_phase(verified_count):
    if verified_count < 50:  return 1
    if verified_count < 200: return 2
    return 3

@st.cache_data
def load_db_training_data(verified_count_key=0):
    """Load verified SQLite records with proper schema conversion for training."""
    try:
        conn = sqlite3.connect(DB_PATH)
        df   = pd.read_sql_query(
            "SELECT * FROM history WHERE actual_diagnosis != 'Pending'", conn
        )
        conn.close()
    except Exception:
        return None, None
    if df.empty:
        return None, None
    df["label"] = df["actual_diagnosis"].map({"PCOS": 1, "Healthy": 0})
    rename_map  = {
        "age": "Age", "bmi": "BMI", "cycle_length": "Cycle_Length",
        "cycle_regularity": "Cycle_Regularity", "weight_gain": "Weight_Gain",
        "hirsutism": "Hirsutism", "skin_darkening": "Skin_Darkening",
        "pimples": "Pimples", "fast_food": "Fast_Food", "exercise": "Exercise"
    }
    df      = df.rename(columns=rename_map)
    feat_cols = list(rename_map.values())
    df_feat = df[feat_cols + ["label"]].copy()
    df_feat = df_feat.dropna(subset=["Age", "BMI", "Cycle_Length"])
    for col in feat_cols:
        df_feat[col] = pd.to_numeric(df_feat[col], errors="coerce")
        if df_feat[col].isna().any():
            df_feat[col] = df_feat[col].fillna(df_feat[col].median())
    return df_feat[feat_cols], df_feat["label"]

@st.cache_data
def train_challenger_on_features(feature_tuple, verified_count_key=0):
    """Train challenger XGBoost exclusively on verified DB records."""
    X_full, y = load_db_training_data(verified_count_key)
    if X_full is None or len(y) < 10 or y.nunique() < 2:
        return None
    avail = [f for f in feature_tuple if f in X_full.columns]
    if not avail:
        return None
    model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05,
                               eval_metric="logloss", verbosity=0)
    model.fit(X_full[avail], y)
    return model

def evaluate_model_accuracy(model, X, y):
    """Return mean cross-validated accuracy, or None if insufficient data."""
    if len(y) < 10 or y.nunique() < 2:
        return None
    cv     = min(5, len(y) // 2)
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
    return float(scores.mean())

def get_model_for_prediction(feature_tuple, verified_count):
    """Return (model, source_label) based on the active registry entry."""
    registry = load_registry()
    if registry["active_model"] == "challenger":
        m = train_challenger_on_features(feature_tuple, verified_count)
        if m is not None:
            return m, "Challenger (DB-Trained)"
    m = train_on_features(feature_tuple)
    return m, "Champion (Base 541-row)"

def maybe_auto_promote(verified_count):
    """Phase 3: auto-promote challenger when it outperforms champion on DB data."""
    registry = load_registry()
    if registry["active_model"] == "challenger":
        return
    if get_current_phase(verified_count) < 3:
        return
    X_db, y_db = load_db_training_data(verified_count)
    if X_db is None or y_db.nunique() < 2:
        return
    challenger = train_challenger_on_features(_ALL_FEATURES, verified_count)
    champion   = train_on_features(_ALL_FEATURES)
    if challenger is None or champion is None:
        return
    avail  = [f for f in _ALL_FEATURES if f in X_db.columns]
    X_eval = X_db[avail]
    c_acc  = evaluate_model_accuracy(challenger, X_eval, y_db)
    b_acc  = evaluate_model_accuracy(champion,   X_eval, y_db)
    if c_acc is not None and b_acc is not None and c_acc > b_acc:
        registry["active_model"]            = "challenger"
        registry["promoted_at"]             = datetime.datetime.now().isoformat()
        registry["challenger_record_count"] = verified_count
        registry["challenger_accuracy"]     = round(c_acc, 4)
        registry["champion_accuracy"]       = round(b_acc, 4)
        save_registry(registry)

# ── Uncertainty Estimation Helpers ──────────────────────────────────────────
def compute_xgb_uncertainty(model, X, n_iterations=50, noise_scale=0.02):
    """Bootstrap-noise uncertainty for XGBoost → 95 % CI."""
    col_names  = list(X.columns)
    X_np       = X.values.astype(float)
    predictions = []
    for _ in range(n_iterations):
        X_noisy = X_np + np.random.normal(0, noise_scale, X_np.shape)
        prob = model.predict_proba(pd.DataFrame(X_noisy, columns=col_names))[:, 1]
        predictions.append(float(prob[0]))
    preds = np.array(predictions)
    return {"mean": float(preds.mean()), "std": float(preds.std()),
            "ci_lower": float(np.percentile(preds, 2.5)),
            "ci_upper": float(np.percentile(preds, 97.5))}

def compute_cnn_uncertainty(model, img_tensor, n_passes=50):
    """MC-Dropout uncertainty for ResNet18 → 95 % CI."""
    # enable dropout at inference
    model.train()
    for m in model.modules():
        if not isinstance(m, nn.Dropout):
            m.eval()
    predictions = []
    with torch.no_grad():
        for _ in range(n_passes):
            out  = model(img_tensor)
            prob = torch.nn.functional.softmax(out, dim=1)[:, 0].item()
            predictions.append(prob)
    model.eval()  # restore
    preds = np.array(predictions)
    return {"mean": float(preds.mean()), "std": float(preds.std()),
            "ci_lower": float(np.percentile(preds, 2.5)),
            "ci_upper": float(np.percentile(preds, 97.5))}

def uncertainty_weighted_fusion(risk_tab, unc_tab, risk_img, unc_img):
    """Inverse-variance weighted fusion. Returns (fused, ci_lower, ci_upper, w_tab_pct, w_img_pct)."""
    w_tab  = 1.0 / (unc_tab["std"] + 1e-6)
    w_img  = 1.0 / (unc_img["std"] + 1e-6)
    total  = w_tab + w_img
    fused  = (w_tab * risk_tab + w_img * risk_img) / total
    ci_lo  = (w_tab * unc_tab["ci_lower"] + w_img * unc_img["ci_lower"]) / total
    ci_hi  = (w_tab * unc_tab["ci_upper"] + w_img * unc_img["ci_upper"]) / total
    return float(fused), float(ci_lo), float(ci_hi), int(round(w_tab/total*100)), int(round(w_img/total*100))

@st.cache_resource
def load_image_model():
    try:
        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        model.load_state_dict(torch.load("models/resnet18_pcos.pth",
                                          map_location=torch.device('cpu'),
                                          weights_only=True))
        model.eval()
        return model
    except Exception as e:
        st.error(f"Error loading ResNet: {e}")
        return None

@st.cache_resource
def load_rag_chain():
    if GOOGLE_API_KEY and "PASTE" in GOOGLE_API_KEY:
        return None
    try:
        embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
        vectorstore = FAISS.load_local("models/faiss_pcos_index", embeddings,
                                        allow_dangerous_deserialization=True)
        llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=GOOGLE_API_KEY,
                                      temperature=0.3)
        template = """You are a compassionate, highly experienced PCOS specialist physician speaking directly to your patient.
Use the following verified Medical Guidelines to ground your recommendations.

MEDICAL CONTEXT:
{context}

PATIENT CLINICAL PROFILE:
{question}

STRICT INSTRUCTIONS — follow EXACTLY based on the patient's Risk Tier:

TIER 1 (0-25%, LOW RISK / HEALTHY):
  - Open with warm reassurance. Emphasize this is a positive result.
  - Recommend 2-3 preventive lifestyle habits (sleep, nutrition, moderate exercise).
  - Suggest an annual check-up as precaution.
  - Tone: calming, celebratory, encouraging.

TIER 2 (25-50%, MODERATE RISK / NEEDS MONITORING):
  - Acknowledge early warning signs without causing alarm.
  - Recommend 3-4 specific lifestyle interventions (diet changes, exercise type/frequency, stress management).
  - Suggest a follow-up in 3-6 months with a gynecologist or endocrinologist.
  - Tone: attentive, motivating, practical.

TIER 3 (50-75%, HIGH RISK / ACTION REQUIRED):
  - Communicate the seriousness clearly but without panic.
  - Recommend 4 targeted medical + lifestyle steps (e.g. low-GI diet, metformin consideration, hormone panel tests).
  - Strongly advise a specialist consultation within 4-6 weeks.
  - Tone: direct, supportive, medically authoritative.

TIER 4 (75-100%, SEVERE RISK / URGENT INTERVENTION):
  - Be empathetic but unambiguous about the urgency.
  - Recommend immediate specialist referral (endocrinologist / reproductive endocrinologist).
  - List 3-4 urgent diagnostic tests to request (e.g. LH/FSH ratio, testosterone, pelvic ultrasound, insulin resistance panel).
  - Tone: urgent, empathetic, action-oriented.

FORMAT using clean markdown. Use **bold** for key actions. Do NOT repeat patient data verbatim.

YOUR CLINICAL CONSULTATION:"""
        prompt = PromptTemplate(template=template, input_variables=["context", "question"])
        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)
        chain = (
            {"context": vectorstore.as_retriever(search_kwargs={"k": 3}) | format_docs,
             "question": RunnablePassthrough()}
            | prompt | llm | StrOutputParser()
        )
        return chain
    except Exception as e:
        st.error(f"Error loading RAG: {e}")
        return None

_ = load_training_data()
cnn_model = load_image_model()
rag_chain = load_rag_chain()

def preprocess_image(image):
    t = transforms.Compose([
        transforms.Resize((224, 224), interpolation=InterpolationMode.BILINEAR),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    return t(image).unsqueeze(0)

def generate_gradcam(image, model):
    try:
        cam = GradCAM(model=model, target_layers=[model.layer4[-1]])
        img_tensor = preprocess_image(image)
        grayscale_cam = cam(input_tensor=img_tensor, targets=[ClassifierOutputTarget(0)])[0]
        img_np = np.array(image.resize((224, 224))) / 255.0
        return show_cam_on_image(img_np, grayscale_cam, use_rgb=True)
    except Exception as e:
        st.error(f"Grad-CAM Error: {e}")
        return None

# ── HTML helpers ──────────────────────────────────────────────────────────────
def chip(val):
    if val == "Yes":   return "<span class='chip-yes'>&#10003; Yes</span>"
    elif val == "No":  return "<span class='chip-no'>&#10007; No</span>"
    else:              return "<span class='chip-na'>&mdash;</span>"

def risk_tier_info(pct):
    if pct < 25:
        return 1, "Low Risk",      "#22c55e", "&#x1F7E2;", "background:#052e16;border-color:#166534;color:#4ade80;"
    elif pct < 50:
        return 2, "Moderate Risk", "#eab308", "&#x1F7E1;", "background:#1c1400;border-color:#854d0e;color:#facc15;"
    elif pct < 75:
        return 3, "High Risk",     "#f97316", "&#x1F7E0;", "background:#1c0a00;border-color:#9a3412;color:#fb923c;"
    else:
        return 4, "Severe Risk",   "#ef4444", "&#x1F534;", "background:#1c0000;border-color:#991b1b;color:#f87171;"

# ── Page header ───────────────────────────────────────────────────────────────
st.markdown("""
<div class='page-header'>
  <div style='display:flex;align-items:center;gap:14px;'>
    <div style='font-size:36px;'>&#x1F52C;</div>
    <div>
      <h1 style='margin:0;font-family:"Source Serif 4",serif;font-size:24px;color:#e2e8f0;font-weight:600;'>
        PCOS Clinical Diagnostic Report
      </h1>
      <p style='margin:4px 0 0;color:#64748b;font-size:13px;letter-spacing:0.3px;'>
        AI-Assisted Multimodal Analysis &nbsp;&middot;&nbsp; Explainability Dashboard &nbsp;&middot;&nbsp; RAG Clinical Consultation
      </p>
    </div>
  </div>
</div>
""", unsafe_allow_html=True)

# ── Sidebar ───────────────────────────────────────────────────────────────────
st.sidebar.markdown("## &#x1F9FE; Patient Input Form")
st.sidebar.markdown(
    "<p style='color:#64748b;font-size:12px;'>Leave symptom fields as <b>Not Provided</b> "
    "if unknown. The model will use ONLY the features you enter.</p>",
    unsafe_allow_html=True
)
st.sidebar.markdown("---")
st.sidebar.markdown("**Patient Identification**")
username = st.sidebar.text_input("Patient ID / Name", "Patient_001")
st.sidebar.markdown("---")
st.sidebar.markdown("**Clinical Measurements**")
age       = st.sidebar.number_input("Age (years)", 10, 60, 25)
bmi       = st.sidebar.number_input("BMI", 10.0, 50.0, 24.0)
cycle_len = st.sidebar.number_input("Cycle Length (Days)", 20, 90, 28)
cycle_reg = st.sidebar.selectbox("Cycle Regularity", ["Not Provided", "Regular", "Irregular"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Symptoms & Lifestyle**")
weight_gain = st.sidebar.selectbox("Weight Gain?",                    ["Not Provided", "Yes", "No"])
hirsutism   = st.sidebar.selectbox("Excess Hair Growth (Hirsutism)?", ["Not Provided", "Yes", "No"])
skin_dark   = st.sidebar.selectbox("Skin Darkening?",                 ["Not Provided", "Yes", "No"])
pimples     = st.sidebar.selectbox("Acne / Pimples?",                 ["Not Provided", "Yes", "No"])
fast_food   = st.sidebar.selectbox("Frequent Fast Food?",             ["Not Provided", "Yes", "No"])
exercise    = st.sidebar.selectbox("Regular Exercise?",               ["Not Provided", "Yes", "No"])
st.sidebar.markdown("---")
st.sidebar.markdown("**Imaging**")
uploaded_file = st.sidebar.file_uploader("Upload Ultrasound Scan", type=["jpg", "png", "jpeg"])

tab_diag, tab_hist, tab_admin = st.tabs([
    "&#x1F4CB; Diagnosis & Report",
    "&#x1F4C8; Patient History",
    "&#x2699;&#xFE0F; Admin / Retraining",
])

# ═════════════════════════════════════════════════════════════════════════════
with tab_diag:
    if st.button("&#x1F50D; Generate Clinical Report", type="primary", use_container_width=True):

        # ── Build feature set from ONLY provided inputs ───────────────────
        provided_symptom_features = []

        def parse_symptom(col_name, val):
            if val == "Not Provided":
                return None
            provided_symptom_features.append(col_name)
            return 1 if val == "Yes" else 0

        wg_val  = parse_symptom("Weight_Gain",   weight_gain)
        hir_val = parse_symptom("Hirsutism",      hirsutism)
        sd_val  = parse_symptom("Skin_Darkening", skin_dark)
        pi_val  = parse_symptom("Pimples",        pimples)
        ff_val  = parse_symptom("Fast_Food",      fast_food)
        ex_val  = parse_symptom("Exercise",       exercise)

        always_provided = ["Age", "BMI", "Cycle_Length"]
        if cycle_reg != "Not Provided":
            always_provided.append("Cycle_Regularity")
        all_provided_features = always_provided + provided_symptom_features

        row = {"Age": age, "BMI": bmi, "Cycle_Length": cycle_len}
        if cycle_reg != "Not Provided":
            row["Cycle_Regularity"] = 1 if cycle_reg == "Irregular" else 0
        if wg_val  is not None: row["Weight_Gain"]    = wg_val
        if hir_val is not None: row["Hirsutism"]      = hir_val
        if sd_val  is not None: row["Skin_Darkening"] = sd_val
        if pi_val  is not None: row["Pimples"]        = pi_val
        if ff_val  is not None: row["Fast_Food"]      = ff_val
        if ex_val  is not None: row["Exercise"]       = ex_val

        input_subset = pd.DataFrame([row])[all_provided_features]

        # ── Model selection via Champion / Challenger pipeline ──────────────
        feature_tuple  = tuple(all_provided_features)
        verified_count = get_verified_count()
        current_phase  = get_current_phase(verified_count)

        # Phase 3: evaluate auto-promotion before generating the report
        if current_phase == 3:
            maybe_auto_promote(verified_count)

        with st.spinner("Loading model for " + str(len(all_provided_features)) +
                        " features: " + ", ".join(all_provided_features) + " ..."):
            dynamic_model, model_source = get_model_for_prediction(feature_tuple, verified_count)

        if dynamic_model is None:
            st.error("Could not load model — training data not found at data/csv/PCOS_data_without_infertility.csv")
            st.stop()

        # Guard against cache mismatch
        internal_names = dynamic_model.get_booster().feature_names
        if internal_names and list(internal_names) != all_provided_features:
            train_on_features.clear()
            train_challenger_on_features.clear()
            dynamic_model, model_source = get_model_for_prediction(feature_tuple, verified_count)

        risk_lifestyle = float(dynamic_model.predict_proba(input_subset)[:, 1][0])

        # ── Image model ───────────────────────────────────────────────────
        risk_image = None
        cam_image  = None
        img        = None
        img_t      = None  # kept for MC-Dropout uncertainty
        if uploaded_file and cnn_model is not None:
            try:
                img       = Image.open(uploaded_file).convert("RGB")
                img_t     = preprocess_image(img)
                with torch.no_grad():
                    out  = cnn_model(img_t)
                    prob = torch.nn.functional.softmax(out, dim=1)
                risk_image = float(prob[:, 0].item())
                cam_image  = generate_gradcam(img, cnn_model)
            except Exception as e:
                st.error(f"Image processing error: {e}")

        # ── Uncertainty Estimation ────────────────────────────────────────
        unc_tab = compute_xgb_uncertainty(dynamic_model, input_subset)

        # ── Fusion (uncertainty-weighted) ─────────────────────────────────
        if risk_image is not None and img_t is not None:
            unc_img = compute_cnn_uncertainty(cnn_model, img_t)
            final_risk, _ci_lo, _ci_hi, _w_tab, _w_img = uncertainty_weighted_fusion(
                risk_lifestyle, unc_tab, risk_image, unc_img
            )
            fusion_wt_html = f"{_w_tab}% Tabular / {_w_img}% Image (adaptive)"
            method = f"Uncertainty-Weighted Fusion \u00b7 {model_source}"
            ci_lower_pct = _ci_lo * 100
            ci_upper_pct = _ci_hi * 100
        else:
            final_risk     = risk_lifestyle
            fusion_wt_html = "100% Tabular"
            method         = f"Tabular Data Only \u00b7 {model_source}"
            ci_lower_pct   = unc_tab["ci_lower"] * 100
            ci_upper_pct   = unc_tab["ci_upper"] * 100

        risk_percent = final_risk * 100
        tier_num, tier_label, tier_color, tier_emoji, tier_style = risk_tier_info(risk_percent)

        # ── Save to DB ────────────────────────────────────────────────────
        conn = sqlite3.connect(DB_PATH)
        conn.cursor().execute(
            '''INSERT INTO history
               (username,timestamp,age,bmi,cycle_length,cycle_regularity,weight_gain,
                hirsutism,skin_darkening,pimples,fast_food,exercise,
                risk_lifestyle,risk_image,final_risk,actual_diagnosis)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
            (username, datetime.datetime.now(), age, bmi, cycle_len,
             None if cycle_reg   == "Not Provided" else (1 if cycle_reg   == "Irregular" else 0),
             None if weight_gain == "Not Provided" else (1 if weight_gain == "Yes" else 0),
             None if hirsutism   == "Not Provided" else (1 if hirsutism   == "Yes" else 0),
             None if skin_dark   == "Not Provided" else (1 if skin_dark   == "Yes" else 0),
             None if pimples     == "Not Provided" else (1 if pimples     == "Yes" else 0),
             None if fast_food   == "Not Provided" else (1 if fast_food   == "Yes" else 0),
             None if exercise    == "Not Provided" else (1 if exercise    == "Yes" else 0),
             risk_lifestyle, risk_image if risk_image is not None else -1.0,
             final_risk, "Pending")
        )
        conn.commit(); conn.close()

        # ════════════════════════════════════════════════════════════════
        # SECTION 1 — PATIENT OVERVIEW
        # ════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class='report-card'>
          <div class='report-card-header'>
            <span>&#x1F464;</span>
            <h3>Patient Overview &amp; Clinical Findings</h3>
            <span class='badge'>Section 1 of 3</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        col_left, col_right = st.columns([3, 2])

        # ── Pre-compute every dynamic HTML fragment ────────────────────
        def sym_row(label, val):
            return "<tr><td class='label'>" + label + "</td><td>" + chip(val) + "</td></tr>"

        if cycle_reg == "Not Provided":
            cycle_chip_html = "<span class='chip-na'>&mdash;</span>"
        elif cycle_reg == "Irregular":
            cycle_chip_html = "<span class='chip-no'>Irregular</span>"
        else:
            cycle_chip_html = "<span class='chip-yes'>Regular</span>"

        feature_pills_html = "".join(
            "<span class='feature-pill'>" + f + "</span>" for f in all_provided_features
        )
        sym_rows_html = (
            sym_row("Weight Gain", weight_gain)
            + sym_row("Hirsutism (Excess Hair Growth)", hirsutism)
            + sym_row("Skin Darkening (Acanthosis)", skin_dark)
            + sym_row("Acne / Pimples", pimples)
            + sym_row("Frequent Fast Food", fast_food)
            + sym_row("Regular Exercise", exercise)
        )
        report_date    = datetime.datetime.now().strftime("%d %B %Y, %H:%M")
        n_feat         = len(all_provided_features)
        bmi_str        = f"{bmi:.1f}"

        with col_left:
            st.markdown(f"""
            <div class='report-card'>
                <div class='section-label'>Identification &amp; Biometrics</div>
                <table class='med-table'>
                    <tr><td class='label'>Patient ID / Name</td>
                        <td><b style='color:#e2e8f0'>{username}</b></td></tr>
                    <tr><td class='label'>Date of Report</td><td>{report_date}</td></tr>
                    <tr><td class='label'>Age</td><td>{age} years</td></tr>
                    <tr><td class='label'>BMI</td><td>{bmi_str} kg/m&sup2;</td></tr>
                    <tr><td class='label'>Cycle Length</td><td>{cycle_len} days</td></tr>
                    <tr><td class='label'>Cycle Regularity</td><td>{cycle_chip_html}</td></tr>
                </table>
                <div class='section-label'>Reported Symptoms &amp; Lifestyle</div>
                <table class='med-table'>
                    {sym_rows_html}
                </table>
                <div class='section-label'>Analysis Method</div>
                <table class='med-table'>
                    <tr><td class='label'>Diagnostic Pipeline</td><td>{method}</td></tr>
                    <tr><td class='label'>Model Input Features ({n_feat})</td>
                        <td>{feature_pills_html}</td></tr>
                </table>
            </div>
            """, unsafe_allow_html=True)

        # Pre-compute col_right values
        img_risk_html  = (f"{risk_image*100:.1f}%" if risk_image is not None
                          else "<span class='chip-na'>Not provided</span>")
        ci_range_html  = f"{ci_lower_pct:.1f}% – {ci_upper_pct:.1f}%"
        tier_rec_html  = (
            "Routine monitoring" if tier_num == 1
            else "Lifestyle intervention" if tier_num == 2
            else "Specialist consult advised" if tier_num == 3
            else "Urgent specialist referral"
        )
        risk_pct_str  = f"{risk_percent:.1f}%"
        tab_risk_str  = f"{risk_lifestyle*100:.1f}%"

        with col_right:
            st.markdown(f"""
            <div class='report-card'>
                <div class='section-label'>Risk Assessment</div>
                <div class='risk-badge-container'>
                    <div class='risk-percent' style='color:{tier_color};'>{risk_pct_str}</div>
                    <div class='risk-label' style='color:{tier_color};'>{tier_emoji} {tier_label}</div>
                    <div style='font-size:11px;color:#475569;margin-top:6px;'>PCOS Risk Score</div>
                </div>
                <div class='section-label'>Score Breakdown</div>
                <table class='med-table'>
                    <tr><td class='label'>Tabular Model Risk</td><td>{tab_risk_str}</td></tr>
                    <tr><td class='label'>Ultrasound Model Risk</td><td>{img_risk_html}</td></tr>
                    <tr><td class='label'>Fusion Strategy</td><td>{fusion_wt_html}</td></tr>
                    <tr><td class='label'>95% Confidence Interval</td><td style='color:#60a5fa;font-weight:600;'>{ci_range_html}</td></tr>
                </table>
                <div class='section-label'>Clinical Interpretation</div>
                <table class='med-table'>
                    <tr><td class='label'>Risk Tier</td>
                        <td><b style='color:{tier_color};'>Tier {tier_num} &mdash; {tier_label}</b></td></tr>
                    <tr><td class='label'>Recommendation</td><td>{tier_rec_html}</td></tr>
                </table>
            </div>
            """, unsafe_allow_html=True)
            if uploaded_file and img is not None:
                st.image(img, caption="Uploaded Ultrasound Scan", use_container_width=True)

        # ════════════════════════════════════════════════════════════════
        # SECTION 2 — DIAGNOSTIC EVIDENCE (XAI)
        # ════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class='report-card'>
          <div class='report-card-header'>
            <span>&#x1F9E0;</span>
            <h3>Diagnostic Evidence &amp; Explainability</h3>
            <span class='badge'>Section 2 of 3</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        xai_col1, xai_col2 = st.columns(2)

        with xai_col1:
            st.markdown(
                "<div class='report-card'>"
                "<div class='section-label'>Tabular Feature Importance (SHAP) &mdash; "
                + str(n_feat) + " features used</div>"
                "</div>",
                unsafe_allow_html=True
            )
            try:
                explainer   = shap.TreeExplainer(dynamic_model)
                shap_values = explainer.shap_values(input_subset)
                sv = shap_values[1] if isinstance(shap_values, list) else shap_values
                feature_names = list(input_subset.columns)

                if sv.shape[1] != len(feature_names):
                    st.warning("SHAP shape mismatch — feature count doesn't match. Skipping plot.")
                else:
                    fig, ax = plt.subplots(figsize=(6, max(3, n_feat * 0.55 + 1)))
                    fig.patch.set_facecolor('#0f1117')
                    ax.set_facecolor('#0f1117')
                    shap.summary_plot(sv, input_subset, feature_names=feature_names,
                                      plot_type="bar", show=False, color="#2563eb")
                    ax.tick_params(colors='#94a3b8')
                    ax.xaxis.label.set_color('#94a3b8')
                    for spine in ax.spines.values():
                        spine.set_edgecolor('#2a2d3e')
                    plt.tight_layout()
                    st.pyplot(fig)
                    plt.close(fig)
                    st.markdown(
                        "<p style='font-size:11px;color:#475569;margin-top:4px;'>"
                        "Only features explicitly entered by the patient appear here.</p>",
                        unsafe_allow_html=True
                    )
            except Exception as e:
                st.warning(f"Could not generate SHAP chart: {e}")

        with xai_col2:
            st.markdown(
                "<div class='report-card'>"
                "<div class='section-label'>Ultrasound Evidence (Grad-CAM)</div>"
                "</div>",
                unsafe_allow_html=True
            )
            if cam_image is not None:
                st.image(cam_image, caption="Grad-CAM Activation Heatmap", use_container_width=True)
                st.markdown(
                    "<p style='font-size:11px;color:#475569;margin-top:4px;'>"
                    "Warm regions = areas the CNN focused on. Cool regions = low relevance.</p>",
                    unsafe_allow_html=True
                )
            elif uploaded_file:
                st.info("Grad-CAM heatmap could not be generated for this image.")
            else:
                st.markdown(
                    "<div style='padding:40px 20px;text-align:center;color:#475569;'>"
                    "<div style='font-size:32px;margin-bottom:8px;'>&#x1FA7B;</div>"
                    "<p style='font-size:13px;'>Upload an ultrasound scan to see image-level explainability.</p>"
                    "</div>",
                    unsafe_allow_html=True
                )

        # ════════════════════════════════════════════════════════════════
        # SECTION 3 — RAG CLINICAL CONSULTATION
        # ════════════════════════════════════════════════════════════════
        st.markdown("""
        <div class='report-card'>
          <div class='report-card-header'>
            <span>&#x1FA7A;</span>
            <h3>AI Clinical Consultation &amp; Personalised Recommendations</h3>
            <span class='badge'>Section 3 of 3</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        tier_descs = {
            1: "Your risk score is in the <b>healthy/low range</b>. Continue monitoring and maintaining a healthy lifestyle.",
            2: "Your score indicates <b>early warning signs</b>. Targeted lifestyle changes can significantly reduce your risk.",
            3: "Your score is in the <b>elevated risk zone</b>. Proactive medical consultation is strongly recommended.",
            4: "Your score indicates <b>severe risk</b>. Urgent specialist evaluation and diagnostic workup is advised.",
        }
        st.markdown(
            "<div class='tier-banner' style='" + tier_style + "'>"
            "<span style='font-size:22px;'>" + tier_emoji + "</span>"
            "<div>"
            "<div style='font-weight:700;font-size:15px;margin-bottom:3px;'>"
            "Tier " + str(tier_num) + ": " + tier_label + " &nbsp;&middot;&nbsp; " + risk_pct_str + " PCOS Risk"
            "</div>"
            "<div style='font-size:13px;opacity:0.85;'>" + tier_descs[tier_num] + "</div>"
            "</div>"
            "</div>",
            unsafe_allow_html=True
        )

        with st.spinner("AI physician is reviewing your case against clinical guidelines..."):
            lines = [
                "RISK TIER: Tier " + str(tier_num) + " - " + tier_label + " (" + risk_pct_str + ")",
                "Age: " + str(age) + " years",
                "BMI: " + bmi_str,
                "Cycle Length: " + str(cycle_len) + " days",
            ]
            if cycle_reg    != "Not Provided": lines.append("Cycle Regularity: " + cycle_reg)
            if weight_gain  != "Not Provided": lines.append("Weight Gain: " + weight_gain)
            if hirsutism    != "Not Provided": lines.append("Hirsutism: " + hirsutism)
            if skin_dark    != "Not Provided": lines.append("Skin Darkening: " + skin_dark)
            if pimples      != "Not Provided": lines.append("Acne/Pimples: " + pimples)
            if fast_food    != "Not Provided": lines.append("Fast Food Consumption: " + fast_food)
            if exercise     != "Not Provided": lines.append("Regular Exercise: " + exercise)
            if risk_image is not None:
                lines.append("Ultrasound Analysis Risk: " + f"{risk_image*100:.1f}%")

            patient_desc = "\n".join(lines)

            if rag_chain:
                try:
                    response = rag_chain.invoke(patient_desc)
                    st.markdown(
                        "<div class='report-card'>"
                        "<div class='section-label'>Physician's Consultation Note</div>"
                        "</div>",
                        unsafe_allow_html=True
                    )
                    st.markdown(response)
                except Exception as e:
                    if "503" in str(e) or "high demand" in str(e).lower():
                        st.warning("The AI model is under high demand. Please try again in a moment.")
                    else:
                        st.error(f"Error generating recommendations: {e}")
            else:
                st.warning("RAG System not active. Check your Google API Key.")

# ═════════════════════════════════════════════════════════════════════════════
with tab_hist:
    st.markdown("""
    <div class='report-card'>
      <div class='report-card-header'>
        <span>&#x1F4C8;</span>
        <h3>Longitudinal Patient History</h3>
      </div>
    </div>
    """, unsafe_allow_html=True)

    conn = sqlite3.connect(DB_PATH)
    history_df = pd.read_sql_query(
        "SELECT * FROM history WHERE username = ? ORDER BY timestamp DESC",
        conn, params=(username,)
    )
    conn.close()

    if not history_df.empty:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Records", len(history_df))
        m2.metric("Latest Risk",   f"{history_df['final_risk'].iloc[0]*100:.1f}%")
        m3.metric("Average Risk",  f"{history_df['final_risk'].mean()*100:.1f}%")
        m4.metric("Peak Risk",     f"{history_df['final_risk'].max()*100:.1f}%")

        st.markdown("#### Risk Trend Over Time")
        chart_df = history_df[['timestamp', 'final_risk']].copy()
        chart_df['Risk (%)'] = chart_df['final_risk'] * 100
        st.line_chart(chart_df.rename(columns={'timestamp': 'Date'}).set_index('Date')['Risk (%)'])

        st.markdown("#### Full Record History")
        display_df = history_df[['timestamp', 'age', 'bmi', 'cycle_length',
                                  'risk_lifestyle', 'risk_image', 'final_risk', 'actual_diagnosis']].copy()
        display_df['final_risk']     = (display_df['final_risk']     * 100).round(1).astype(str) + '%'
        display_df['risk_lifestyle'] = (display_df['risk_lifestyle'] * 100).round(1).astype(str) + '%'
        display_df.columns = ['Timestamp', 'Age', 'BMI', 'Cycle Len', 'Tabular Risk', 'Image Risk', 'Final Risk', 'Diagnosis']
        st.dataframe(display_df, use_container_width=True)
    else:
        st.info("No past records found for **" + username + "**. Run a diagnosis first.")

# ═════════════════════════════════════════════════════════════════════════════
with tab_admin:
    _vc       = get_verified_count()
    _phase    = get_current_phase(_vc)
    _registry = load_registry()

    PHASE_META = {
        1: ("\U0001f535", "Phase 1 \u2014 Base Model Active",         "#2563eb", "#0c1829", "#2563eb55"),
        2: ("\U0001f7e1", "Phase 2 \u2014 Shadow Comparison Active",   "#eab308", "#1c1400", "#854d0e55"),
        3: ("\U0001f7e2", "Phase 3 \u2014 Promotion Eligible",          "#22c55e", "#052e16", "#16653455"),
    }
    _icon, _ph_label, _ph_color, _ph_bg, _ph_border = PHASE_META[_phase]

    st.markdown("""
    <div class='report-card'>
      <div class='report-card-header'>
        <span>&#x2699;&#xFE0F;</span>
        <h3>Admin Panel &amp; Continuous Learning Pipeline</h3>
        <span class='badge'>Champion / Challenger</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Model Registry Status Card ───────────────────────────────────────
    _active_label = ("\U0001f3c6 Champion (Base 541-row)"
                     if _registry["active_model"] == "base"
                     else "\U0001f680 Challenger (DB-Trained)")
    _next_target  = 50 if _phase == 1 else (200 if _phase == 2 else 200)
    _needed       = max(0, _next_target - _vc) if _phase < 3 else 0
    _pct          = min(100, int(_vc / _next_target * 100)) if _phase < 3 else 100
    _promoted_row = (
        "<tr><td class='label'>Promoted At</td><td>"
        + (_registry.get("promoted_at") or "")[:19].replace("T", " ")
        + "</td></tr>"
        if _registry.get("promoted_at") else ""
    )
    _phase_max_str    = "\u221e"   # ∞ symbol
    _max_reached_str  = "\u2705 Maximum phase reached"
    _needed_str       = _max_reached_str if _phase == 3 else str(_needed) + " more needed"
    _progress_target  = str(_next_target) if _phase < 3 else _phase_max_str

    st.markdown(f"""
    <div class='report-card'>
      <div class='section-label'>Model Registry</div>
      <table class='med-table'>
        <tr><td class='label'>Current Phase</td>
            <td><b style='color:{_ph_color};'>{_icon} {_ph_label}</b></td></tr>
        <tr><td class='label'>Active Model</td>
            <td><b style='color:#e2e8f0;'>{_active_label}</b></td></tr>
        <tr><td class='label'>Verified DB Records</td>
            <td>{_vc} records</td></tr>
        <tr><td class='label'>Records to Next Phase</td>
            <td>{_needed_str}</td></tr>
        {_promoted_row}
      </table>
      <div style='padding:12px 16px;'>
        <div style='font-size:11px;color:#475569;margin-bottom:6px;letter-spacing:0.5px;'>
          PHASE PROGRESS &mdash; {_vc} / {_progress_target} verified records
        </div>
        <div style='background:#1e2130;border-radius:9999px;height:8px;overflow:hidden;'>
          <div style='background:{_ph_color};height:8px;width:{_pct}%;border-radius:9999px;'></div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Phase-Specific Panel ─────────────────────────────────────────────
    if _phase == 1:
        st.markdown(f"""
        <div class='tier-banner' style='background:{_ph_bg};border-color:{_ph_border};color:#93c5fd;'>
          <span style='font-size:22px;'>{_icon}</span>
          <div>
            <div style='font-weight:700;margin-bottom:4px;'>Phase 1 &mdash; Base Model Active</div>
            <div style='font-size:13px;opacity:0.85;'>
              All predictions use the <b>Champion model</b> (trained on 541-row CSV).
              Verify <b>{50 - _vc} more records</b> below to enter Phase 2 comparison mode.
              At 10+ verified records the Challenger will begin shadow training.
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

    elif _phase == 2:
        st.markdown(f"""
        <div class='tier-banner' style='background:{_ph_bg};border-color:{_ph_border};color:#facc15;'>
          <span style='font-size:22px;'>{_icon}</span>
          <div>
            <div style='font-weight:700;margin-bottom:4px;'>Phase 2 &mdash; Shadow Comparison Active</div>
            <div style='font-size:13px;opacity:0.85;'>
              Predictions still use the <b>Champion</b>. The Challenger trains on your verified DB records.
              Verify <b>{200 - _vc} more records</b> to enter Phase 3 (auto-promotion eligible).
            </div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### \U0001f19a Champion vs Challenger \u2014 Model Comparison")
        with st.spinner("Training & evaluating both models on DB data..."):
            _X_db, _y_db = load_db_training_data(_vc)
            _chall = train_challenger_on_features(_ALL_FEATURES, _vc)
            _champ = train_on_features(_ALL_FEATURES)

        if (_X_db is not None and _chall is not None
                and _champ is not None and _y_db.nunique() >= 2):
            _avail  = [f for f in _ALL_FEATURES if f in _X_db.columns]
            _X_eval = _X_db[_avail]
            _c_acc  = evaluate_model_accuracy(_chall, _X_eval, _y_db)
            _b_acc  = evaluate_model_accuracy(_champ, _X_eval, _y_db)
            _winner = "\U0001f3c6 Champion" if (_b_acc or 0) >= (_c_acc or 0) else "\U0001f680 Challenger"
            st.markdown(f"""
            <table class='med-table'>
              <tr><th>Model</th><th>Trained On</th><th>Records</th>
                  <th>CV Accuracy (on DB)</th><th>Status</th></tr>
              <tr>
                <td><b style='color:#93c5fd;'>\U0001f3c6 Champion</b></td>
                <td>Original CSV</td><td>541</td>
                <td><b style='color:#e2e8f0;'>{_b_acc:.1%}</b></td>
                <td><span class='chip-yes'>Active</span></td>
              </tr>
              <tr>
                <td><b style='color:#4ade80;'>\U0001f680 Challenger</b></td>
                <td>Verified DB</td><td>{_vc}</td>
                <td><b style='color:#e2e8f0;'>{_c_acc:.1%}</b></td>
                <td><span class='chip-na'>Shadow</span></td>
              </tr>
            </table>
            <p style='font-size:12px;color:#475569;margin-top:8px;'>
              Current leader: <b style='color:#e2e8f0;'>{_winner}</b> &nbsp;&middot;&nbsp;
              Auto-promotion triggers at 200 verified records if Challenger wins.
            </p>
            """, unsafe_allow_html=True)
        else:
            st.info("Need \u2265 10 verified records with both PCOS and Healthy outcomes to compare models.")

    elif _phase == 3:
        _promo_note = (
            "\u2705 Challenger promoted on "
            + ((_registry.get("promoted_at") or "")[:10])
            + " \u2014 now the active prediction model."
            if _registry["active_model"] == "challenger"
            else "The Challenger is being evaluated. Auto-promotion occurs on the next diagnosis if Challenger wins."
        )
        st.markdown(f"""
        <div class='tier-banner' style='background:{_ph_bg};border-color:{_ph_border};color:#4ade80;'>
          <span style='font-size:22px;'>{_icon}</span>
          <div>
            <div style='font-weight:700;margin-bottom:4px;'>Phase 3 &mdash; Promotion Eligible</div>
            <div style='font-size:13px;opacity:0.85;'>{_promo_note}</div>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### \U0001f3c1 Promotion Evaluation")
        with st.spinner("Evaluating promotion eligibility..."):
            _X_db, _y_db = load_db_training_data(_vc)
            _chall = train_challenger_on_features(_ALL_FEATURES, _vc)
            _champ = train_on_features(_ALL_FEATURES)

        if (_X_db is not None and _chall is not None
                and _champ is not None and _y_db.nunique() >= 2):
            _avail  = [f for f in _ALL_FEATURES if f in _X_db.columns]
            _X_eval = _X_db[_avail]
            _c_acc  = evaluate_model_accuracy(_chall, _X_eval, _y_db)
            _b_acc  = evaluate_model_accuracy(_champ, _X_eval, _y_db)

            _chall_status = ("<span class='chip-yes'>Active</span>"
                             if _registry["active_model"] == "challenger"
                             else "<span class='chip-na'>Shadow</span>")
            _champ_status = ("<span class='chip-na'>Archived</span>"
                             if _registry["active_model"] == "challenger"
                             else "<span class='chip-yes'>Active</span>")

            st.markdown(f"""
            <table class='med-table'>
              <tr><th>Model</th><th>Trained On</th><th>Records</th>
                  <th>CV Accuracy</th><th>Status</th></tr>
              <tr>
                <td><b style='color:#93c5fd;'>\U0001f3c6 Champion</b></td>
                <td>Original CSV</td><td>541</td>
                <td><b style='color:#e2e8f0;'>{_b_acc:.1%}</b></td>
                <td>{_champ_status}</td>
              </tr>
              <tr>
                <td><b style='color:#4ade80;'>\U0001f680 Challenger</b></td>
                <td>Verified DB</td><td>{_vc}</td>
                <td><b style='color:#e2e8f0;'>{_c_acc:.1%}</b></td>
                <td>{_chall_status}</td>
              </tr>
            </table>
            """, unsafe_allow_html=True)

            if _registry["active_model"] != "challenger":
                if _c_acc is not None and _b_acc is not None and _c_acc > _b_acc:
                    st.success(
                        f"\u2705 Challenger leads ({_c_acc:.1%} vs {_b_acc:.1%}). "
                        "Auto-promotion will trigger on the next diagnosis, or promote now:"
                    )
                    if st.button("\u26a1 Promote Challenger Now", type="primary"):
                        _reg2 = load_registry()
                        _reg2.update({
                            "active_model": "challenger",
                            "promoted_at": datetime.datetime.now().isoformat(),
                            "challenger_record_count": _vc,
                            "challenger_accuracy": round(_c_acc, 4),
                            "champion_accuracy":   round(_b_acc, 4)
                        })
                        save_registry(_reg2)
                        st.success("\U0001f389 Challenger promoted to Champion!")
                        st.rerun()
                else:
                    st.warning(
                        f"\u26a0\ufe0f Champion still leads ({_b_acc:.1%} vs {_c_acc:.1%}). "
                        "Continue verifying records to let the Challenger improve."
                    )
            else:
                if st.button("\u21a9\ufe0f Rollback to Base Model"):
                    _reg2 = load_registry()
                    _reg2["active_model"] = "base"
                    save_registry(_reg2)
                    st.success("Rolled back to Champion (base model).")
                    st.rerun()
        else:
            st.info("Not enough diverse data. Ensure both PCOS and Healthy records exist in the verified DB.")

    st.divider()

    # ── Label Pending Records ────────────────────────────────────────────
    st.markdown("""
    <div class='report-card'>
      <div class='report-card-header'>
        <span>&#x1F3F7;&#xFE0F;</span>
        <h3>Label Pending Diagnoses</h3>
        <span class='badge'>Ground Truth</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    conn       = sqlite3.connect(DB_PATH)
    pending_df = pd.read_sql_query(
        "SELECT * FROM history WHERE actual_diagnosis = 'Pending'", conn
    )

    if not pending_df.empty:
        st.write(f"Found **{len(pending_df)}** unverified records.")
        record_id     = st.selectbox("Select Record ID to Update", pending_df["id"].tolist())
        actual_result = st.radio("Actual Diagnosis", ["PCOS", "Healthy"])
        if st.button("Update Record"):
            conn.cursor().execute(
                "UPDATE history SET actual_diagnosis = ? WHERE id = ?",
                (actual_result, record_id)
            )
            conn.commit()
            load_db_training_data.clear()
            train_challenger_on_features.clear()
            st.success("\u2705 Record updated. Challenger cache cleared for fresh retraining.")
            st.rerun()
    else:
        st.success("\u2705 No pending records \u2014 all diagnoses have been verified.")
    conn.close()

    st.divider()
    st.markdown("### \U0001f4e5 Export Verified Data")
    conn        = sqlite3.connect(DB_PATH)
    verified_df = pd.read_sql_query(
        "SELECT * FROM history WHERE actual_diagnosis != 'Pending'", conn
    )
    conn.close()
    if not verified_df.empty:
        st.download_button(
            label="Download Verified History as CSV",
            data=verified_df.to_csv(index=False).encode("utf-8"),
            file_name="verified_pcos_data_" + datetime.datetime.now().strftime("%Y%m%d") + ".csv",
            mime="text/csv"
        )
    else:
        st.info("No verified data available for export yet.")
