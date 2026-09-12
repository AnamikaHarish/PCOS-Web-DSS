import streamlit as st
import joblib
import numpy as np
import shap
import matplotlib
matplotlib.use("Agg") # Required for stable SHAP plotting in Streamlit
import matplotlib.pyplot as plt
import pandas as pd
import datetime
import json
from streamlit_lottie import st_lottie
import google.generativeai as genai

# ==========================================
#         PAGE SETUP & CSS STYLING
# ==========================================
st.set_page_config(page_title="PCOS Risk DSS", page_icon="🩺", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@300;400;500;600&display=swap');
html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
.metric-card { background: #fff; border: 1px solid #e2e8f0; border-radius: 12px; padding: 1.2rem 1.4rem; box-shadow: 0 1px 4px rgba(0,0,0,.05); }
.metric-label { font-size: .72rem; font-weight: 600; color: #64748b; letter-spacing: .06em; text-transform: uppercase; margin-bottom: .3rem; }
.metric-value { font-size: 2rem; font-weight: 600; color: #0f1923; line-height: 1; }
.metric-sub   { font-size: .78rem; color: #94a3b8; margin-top: .3rem; }
.risk-high   { background: #fef2f2; border-left: 4px solid #ef4444; border-radius: 8px; padding: .8rem 1rem; color: #991b1b; font-weight: 600; }
.risk-low    { background: #f0fdf4; border-left: 4px solid #22c55e; border-radius: 8px; padding: .8rem 1rem; color: #166534; font-weight: 600; }
.llm-box { background: #f0f9ff; border: 1px solid #bae6fd; border-radius: 10px; padding: 1.2rem 1.4rem; font-size: .95rem; line-height: 1.7; color: #0c4a6e; }
</style>
""", unsafe_allow_html=True)

# ==========================================
#         API & AUTO-HEALING MODEL
# ==========================================
# 🚨 ENSURE YOUR REAL API KEY IS IN .streamlit/secrets.toml OR PASTED BELOW 🚨
try:
    if "GEMINI_API_KEY" in st.secrets:
        genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    else:
        genai.configure(api_key="PASTE_YOUR_ACTUAL_KEY_HERE")
except Exception:
    pass

@st.cache_resource
def get_working_gemini_model():
    """Auto-detects which model version your API key is allowed to use."""
    try:
        available = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
        for m in available:
            if 'flash' in m or 'pro' in m: return m
        return available[0] if available else 'gemini-pro'
    except:
        return 'gemini-pro'

WORKING_MODEL = get_working_gemini_model()

# ==========================================
#         CACHING & META DATA
# ==========================================
@st.cache_resource
def load_model():
    try:
        return joblib.load('xgboost_pcos_model.pkl')
    except FileNotFoundError:
        return None

model = load_model()

# Dictionary containing Help Tooltips (Normal Ranges)
FEATURE_META = {
    "antral_follicles": ("Total Antral Follicle Count", 0, 40, 8, "Normal: 6-10 per ovary. >12 indicates PCOM."),
    "amh": ("AMH Level (ng/mL)", 0.1, 15.0, 3.5, "Normal: 1.5 - 4.0. High levels indicate PCOM."),
    "fsh": ("FSH Level (mIU/mL)", 0.1, 30.0, 5.5, "Follicular phase normal: 3.5 - 12.5"),
    "cycle_length": ("Average Cycle Length (Days)", 21, 90, 28, "Normal range: 21 - 35 days"),
    "bmi": ("BMI (kg/m²)", 14.0, 55.0, 24.5, "Normal range: 18.5 - 24.9"),
    "age": ("Age (Years)", 15, 55, 25, "Reproductive age bracket"),
    "lh": ("LH Level (mIU/mL)", 0.1, 50.0, 8.0, "Follicular phase normal: 2.4 - 12.6"),
    "waist_hip": ("Waist-to-Hip Ratio", 0.6, 1.2, 0.82, "Normal: < 0.85 (indicates central adiposity)"),
    "exercise_hrs": ("Weekly Exercise (Hours)", 0.0, 20.0, 3.0, "Recommended: > 2.5 hrs/week"),
    "lh_fsh_ratio": ("LH/FSH Ratio", 0.1, 10.0, 1.5, "Normal: ~1.0. PCOS indicated often > 2.0"),
    "fasting_glucose": ("Fasting Glucose (mg/dl)", 60.0, 300.0, 92.0, "Normal: 70 - 99 mg/dL"),
    "insulin": ("Fasting Insulin (µIU/mL)", 2.0, 80.0, 10.0, "Normal: 2.6 - 24.9 μIU/mL (Ideally < 10)"),
    "sleep_hrs": ("Average Sleep (Hours/Night)", 3.0, 12.0, 7.0, "Recommended: 7 - 9 hours"),
    "testosterone": ("Total Testosterone (ng/dL)", 10.0, 200.0, 55.0, "Normal female range: 15 - 70 ng/dL")
}

# ==========================================
#         SESSION STATE & AUTH
# ==========================================
if 'logged_in' not in st.session_state:
    st.session_state.update({'logged_in': False, 'role': None, 'username': ""})

def login(username, password, role):
    if username and password:
        st.session_state.update({'logged_in': True, 'role': role, 'username': username})
        st.rerun()
    else:
        st.error("Please enter credentials.")

if not st.session_state['logged_in']:
    st.markdown("<br><br><br>", unsafe_allow_html=True)
    col1, col2, col3 = st.columns([1, 1.5, 1])
    with col2:
        st.markdown("<h2 style='text-align: center;'>⚕️ PCOS DSS Secure Portal</h2>", unsafe_allow_html=True)
        with st.form("login_form"):
            username = st.text_input("Username / Patient ID")
            password = st.text_input("Password", type="password")
            role = st.selectbox("Select Access Role", ["Doctor (Clinical Dashboard)", "Patient (Therapeutics)"])
            if st.form_submit_button("Secure Login", use_container_width=True, type="primary"):
                login(username, password, role)
    st.stop()

# ==========================================
#         SIDEBAR MENU
# ==========================================
st.sidebar.title("⚕️ Integrated DSS")
st.sidebar.markdown(f"**Logged in as:** {st.session_state['username']}")
st.sidebar.caption(f"Access Level: {st.session_state['role'].split(' ')[0]}")
st.sidebar.markdown("---")
if st.sidebar.button("Logout", type="secondary"):
    st.session_state.update({'logged_in': False, 'role': None, 'username': ""})
    st.rerun()

# ==========================================
#         DOCTOR / CLINICAL VIEW
# ==========================================
if st.session_state['role'] == "Doctor (Clinical Dashboard)":
    st.markdown("<h1 style='font-size:1.6rem;font-weight:700;margin-bottom:0'>PCOS Risk Stratification Dashboard</h1>", unsafe_allow_html=True)
    st.markdown("<p style='font-size:.88rem;margin-top:.2rem;opacity:0.7'>XGBoost · SHAP Explainability · LLM Narrative Layer</p>", unsafe_allow_html=True)
    st.markdown("---")
    
    with st.sidebar:
        st.markdown("### 🩺 Patient Telemetry")
        inputs = {}
        for key, (lbl, mn, mx, df, hlp) in FEATURE_META.items():
            inputs[key] = st.number_input(lbl, min_value=float(mn), max_value=float(mx), value=float(df), help=hlp)
        
        st.markdown("### 🚩 Symptom Flags")
        inputs['hirsutism'] = 1 if st.selectbox("Hirsutism", ["No", "Yes"]) == "Yes" else 0
        inputs['acne'] = 1 if st.selectbox("Severe Acne", ["No", "Yes"]) == "Yes" else 0
        inputs['irregular_periods'] = 1 if st.selectbox("Irregular Menstruation", ["No", "Yes"]) == "Yes" else 0
        inputs['hair_loss'] = 1 if st.selectbox("Alopecia (Hair Loss)", ["No", "Yes"]) == "Yes" else 0
        inputs['family_history'] = 1 if st.selectbox("Family History of PCOS", ["No", "Yes"]) == "Yes" else 0
        inputs['stress_score'] = st.slider("Perceived Stress (1-10)", 1, 10, 5)
        
        run_analysis = st.button("▶ Run Analysis", type="primary", use_container_width=True)

    if run_analysis and model:
        # Array must strictly match the 20-feature XGBoost training order
        feature_names = ["Antral Follicles", "AMH Level", "Hirsutism", "Acne", "FSH Level", "Irregular Menstruation", "Cycle Length", "BMI", "Age", "LH Level", "Waist-to-Hip Ratio", "Weekly Exercise", "LH/FSH Ratio", "Fasting Glucose", "Alopecia", "Family History", "Fasting Insulin", "Average Sleep", "Stress Score", "Testosterone"]
        
        patient_data = np.array([[
            inputs['antral_follicles'], inputs['amh'], inputs['hirsutism'], inputs['acne'], inputs['fsh'], 
            inputs['irregular_periods'], inputs['cycle_length'], inputs['bmi'], inputs['age'], inputs['lh'], 
            inputs['waist_hip'], inputs['exercise_hrs'], inputs['lh_fsh_ratio'], inputs['fasting_glucose'], 
            inputs['hair_loss'], inputs['family_history'], inputs['insulin'], inputs['sleep_hrs'], 
            inputs['stress_score'], inputs['testosterone']
        ]])
        
        prediction = model.predict(patient_data)[0]
        probability = model.predict_proba(patient_data)[0][1] * 100
        risk_label = "HIGH RISK" if prediction == 1 else "LOW RISK"
        risk_cls = "risk-high" if prediction == 1 else "risk-low"
        
        # ROW 1: Metric Cards
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metric-card"><div class="metric-label">PCOS Risk Score</div><div class="metric-value">{probability:.1f}%</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-card"><div class="metric-label">Risk Category</div><div class="metric-value" style="font-size:1.4rem">{risk_label}</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-card"><div class="metric-label">BMI</div><div class="metric-value">{inputs["bmi"]:.1f}</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metric-card"><div class="metric-label">LH/FSH Ratio</div><div class="metric-value">{inputs["lh_fsh_ratio"]:.2f}</div></div>', unsafe_allow_html=True)
        
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown(f'<div class="{risk_cls}">PCOS Risk Stratification Target: {risk_label}</div>', unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)

        # ROW 2: SHAP & Gemini
        col_shap, col_llm = st.columns([1.2, 1])
        
        with col_shap:
            st.markdown("**🔬 Instance-Level SHAP Feature Attribution**")
            explainer = shap.TreeExplainer(model)
            shap_values = explainer(patient_data)
            
            fig, ax = plt.subplots(figsize=(7, 4.5))
            shap.plots.waterfall(shap_values[0], max_display=10, show=False)
            plt.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
            
        with col_llm:
            st.markdown("**🤖 GenAI Narrative Translation Layer**")
            
            # Extract top SHAP values mathematically for the prompt
            base_shap_values = shap_values.values[0]
            shap_contributions = sorted([{"feature": name, "shap": float(base_shap_values[idx]), "val": float(patient_data[0][idx])} 
                                       for idx, name in enumerate(feature_names)], key=lambda x: abs(x["shap"]), reverse=True)[:5]
            
            shap_summary_text = "\\n".join([f"- {f['feature']}: Value = {f['val']}, SHAP Impact = {f['shap']:+.3f}" for f in shap_contributions])
            
            prompt = f"""You are a clinical AI within a PCOS Decision Support System.
RISK SCORE: {probability:.1f}% ({risk_label})
TOP SHAP CONTRIBUTORS (positive = increases PCOS risk):
{shap_summary_text}

TASK: In a concise, professional paragraph, explain to a doctor exactly why these specific feature values mathematically drove the model to this risk percentage. 
RULES: Do NOT diagnose. End with: "Educational and Non-Diagnostic." """

            try:
                ai_model = genai.GenerativeModel(WORKING_MODEL, generation_config=genai.GenerationConfig(temperature=0.1))
                response = ai_model.generate_content(prompt)
                st.caption(f"Connected to: `{WORKING_MODEL}`")
                st.markdown(f'<div class="llm-box">{response.text}</div>', unsafe_allow_html=True)
            except Exception as e:
                st.error(f"API Error: Ensure correct API key in secrets. Details: {e}")

# ==========================================
#         PATIENT / LIFESTYLE VIEW
# ==========================================
elif st.session_state['role'] == "Patient (Therapeutics)":
    st.title(f"🌸 Welcome back, {st.session_state['username']}!")
    tab1, tab2, tab3, tab4, tab5 = st.tabs(["📋 Logging", "📈 Progress", "🏃‍♀️ Exercise", "🥗 Dietician", "🧠 Wellness Chat"])
    
    with tab1:
        st.write("Track symptoms today.")
        st.checkbox("New acne breakouts")
        st.checkbox("Abnormal hair growth")
        st.button("Save Today's Log", type="primary")

    with tab2:
        st.subheader("Your Progress Analytics")
        if 'history' not in st.session_state:
            st.session_state.history = pd.DataFrame({'Date': pd.date_range(end=datetime.date.today(), periods=30), 'Weight (kg)': np.linspace(75.0, 72.5, 30), 'Stress Score': np.linspace(8, 4, 30)}).set_index('Date')
        col1, col2 = st.columns(2)
        col1.metric("Current Weight", "72.5 kg", "-2.5 kg")
        col2.metric("Avg Stress", "4.2 / 10", "-3.8")
        st.line_chart(st.session_state.history['Weight (kg)'], color="#FF4B4B")

    with tab3:
        st.subheader("Lottie Animated Exercises")
        colA, colB = st.columns(2)
        with colA:
            st.markdown("**Restorative Yoga (Low Cortisol)**")
            try:
                with open("yoga.json", "r") as f: st_lottie(json.load(f), height=250)
            except: st.info("Missing yoga.json")
        with colB:
            st.markdown("**Metabolic Cardio (Insulin Sensitivity)**")
            try:
                with open("cardio.json", "r") as f: st_lottie(json.load(f), height=250)
            except: st.info("Missing cardio.json")

    with tab4:
        st.subheader("🥗 AI Dietician (Guideline-Based)")
        diet_focus = st.selectbox("Current Goal:", ["Reduce Insulin Resistance", "Manage Androgens", "Weight Management"])
        if st.button("Generate Diet Plan"):
            try:
                ai_model = genai.GenerativeModel(WORKING_MODEL, generation_config=genai.GenerationConfig(temperature=0.2))
                diet_prompt = f"Act as a clinical dietician. Create a short, 1-day sample meal plan for a PCOS patient focusing on: {diet_focus}. Base this strictly on the 2025 Ghafari et al. clinical guidelines (e.g., emphasize Mediterranean/Ketogenic diets, and mention oxidative stress adjuncts like Inositol or Omega-3s). Do NOT prescribe medication. Do not diagnose."
                with st.spinner("Analyzing clinical guidelines..."):
                    st.markdown(ai_model.generate_content(diet_prompt).text)
            except:
                st.error("API error.")

    with tab5:
        st.subheader("🧠 Cognitive Support Chatbot")
        if "messages" not in st.session_state: st.session_state.messages = []
        for msg in st.session_state.messages:
            with st.chat_message(msg["role"]): st.markdown(msg["content"])
        
        if prompt := st.chat_input("How are you feeling today?"):
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"): st.markdown(prompt)
            try:
                ai_model = genai.GenerativeModel(WORKING_MODEL)
                behavior = "You are a warm, concise mental health companion for a PCOS patient. Keep answers short (2-3 sentences) and supportive."
                bot_response = ai_model.generate_content(behavior + " User says: " + prompt).text
                with st.chat_message("assistant"): st.markdown(bot_response)
                st.session_state.messages.append({"role": "assistant", "content": bot_response})
            except:
                st.error("API error.")