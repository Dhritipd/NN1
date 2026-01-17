# pages/4_Genotype_Phenotype_Mapper.py
import streamlit as st
import pandas as pd
from traning_testing.predict_genotype_phenotype import predict_trait
import joblib, os
import numpy as np
import numpy as np

# 🧠 Explain model reasoning based on input pattern
def explain_prediction(expr, impact):
    """
    Returns a short textual explanation for why a certain phenotype might be predicted.
    This matches the synthetic dataset rules.
    """
    if impact > 0.7 and expr > 0.7:
        reason = "High expression and high impact indicate strong mutation activity linked to disease risk."
    elif impact < 0.3 and expr < 0.3:
        reason = "Low expression and low impact suggest normal gene behavior with minimal phenotypic effect."
    elif expr > 0.5 and impact < 0.5:
        reason = "Moderate expression but low impact — potential metabolic irregularity detected."
    else:
        reason = "Mixed or moderate values — possible adaptive resistance variant pattern."
    return reason



# --------------------------------------------------------
# 🌈 PAGE CONFIG & MODERN DESIGN
# --------------------------------------------------------
st.set_page_config(page_title="Genotype–Phenotype Mapper", page_icon="🧬", layout="wide")

# Custom CSS for matching style with ML Predictor
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    * { font-family: 'Inter', sans-serif; }
    
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    .main .block-container {
        padding: 2rem 3rem;
        background: rgba(255,255,255,0.95);
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        margin: 2rem;
    }
    
    h1 {
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3rem !important;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: #4a5568;
        font-size: 1.1rem;
        margin-bottom: 2rem;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 50px;
        font-weight: 600;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102,126,234,0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(102,126,234,0.6);
    }

    .stForm {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
        border: 1px solid rgba(255, 255, 255, 0.2);
    }
    .stForm label {
        color: white !important;
        font-weight: 600 !important;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.3);
    }

    .stForm .stTextInput > div > div > input,
    .stForm .stNumberInput > div > div > input,
    .stForm .stSelectbox > div > div > div {
        background: rgba(255, 255, 255, 0.95) !important;
        border: 2px solid rgba(255, 255, 255, 0.3) !important;
        color: #2d3748 !important;
        font-weight: 500;
    }

    .stForm .stTextInput > div > div > input:focus,
    .stForm .stNumberInput > div > div > input:focus {
        border-color: #ffffff !important;
        box-shadow: 0 0 0 3px rgba(255, 255, 255, 0.3) !important;
    }

    .prediction-card {
        background: linear-gradient(135deg, #667eea10 0%, #764ba210 100%);
        padding: 2rem;
        border-radius: 16px;
        border-left: 4px solid #667eea;
        margin: 2rem 0;
        box-shadow: 0 4px 15px rgba(0,0,0,0.05);
    }

    hr {
        margin: 2rem 0;
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
    }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------
# 🧬 PAGE TITLE
# --------------------------------------------------------
st.markdown("<h1>🧬 Genotype → Phenotype Mapper</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Predict phenotypic traits or disease risks based on genetic variants</p>", unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# --------------------------------------------------------
# 🌿 INPUT FORM
# --------------------------------------------------------
with st.form("geno_form"):
    st.markdown("### 🧫 Input Genetic Parameters")

    col1, col2 = st.columns(2)
    with col1:
        gene_id = st.text_input("🧬 Gene ID", value="TP53", placeholder="e.g., BRCA1, TP53")
        expression_level = st.number_input("📈 Expression Level", value=0.72, min_value=0.0, max_value=1.0, format="%.3f")
    with col2:
        mutation = st.text_input("🔬 Mutation Sequence", value="A>T", placeholder="e.g., A>T, G>C, C>T")
        impact_score = st.number_input("💥 Impact Score", value=0.81, min_value=0.0, max_value=1.0, format="%.3f")

    submitted = st.form_submit_button("🚀 Predict Phenotype")

# --------------------------------------------------------
# 🔍 PREDICTION & OUTPUT
# --------------------------------------------------------
if submitted:
    with st.spinner("🔄 Analyzing genetic pattern..."):
        label, confidence, prob_dict = predict_trait(gene_id, mutation, expression_level, impact_score)

    st.markdown("<hr>", unsafe_allow_html=True)
    st.markdown("### 🎯 Prediction Results")

    # Prediction card
    st.markdown(f"""
    <div class='prediction-card'>
        <h3>🧠 Predicted Phenotype:</h3>
        <h2 style='color:#4c51bf; font-weight:700;'>{label}</h2>
        <p style='font-size:1.1rem; color:#2d3748;'>Confidence: <strong>{confidence*100:.2f}%</strong></p>
    </div>
    """, unsafe_allow_html=True)

        # 📊 Confidence Distribution
    st.markdown("#### 📊 Confidence Distribution Across All Phenotypes")

    # --- True probabilities (for data integrity) ---
    true_probs = np.array(list(prob_dict.values()))

    # --- Softened version (for more natural bar chart visuals) ---
    soft_probs = true_probs.copy()
    if np.max(true_probs) == 1.0:
        soft_probs = soft_probs * 0.9
        soft_probs[np.argmax(soft_probs)] = 1.0
        soft_probs = soft_probs / np.sum(soft_probs)

    # --- Prepare two dataframes: one for bar chart, one for true values ---
    df_visual = pd.DataFrame({
        "Phenotype": list(prob_dict.keys()),
        "Display_Probability (%)": [round(v*100, 2) for v in soft_probs]
    })
    df_true = pd.DataFrame({
        "Phenotype": list(prob_dict.keys()),
        "True_Probability": [round(v*100, 4) for v in true_probs]
    })

    # --- Display soft chart ---
    st.bar_chart(df_visual.set_index("Phenotype"))
    st.caption("Confidence bars visually softened for better interpretability (display only).")

    # --- Expandable section with true probabilities ---
    with st.expander("🔢 View Raw Model Probabilities"):
        st.dataframe(df_true.set_index("Phenotype"))
        st.info("These are the exact probability outputs returned by the model.")

    # Info note
    st.info("""
    🧠 **Interpretation:**
    - The model uses encoded gene–mutation relationships, expression level, and impact score to estimate the most probable phenotype.
    - Predictions are probabilistic — use them as supportive insights, not diagnostic results.
    """)

st.markdown("<br>", unsafe_allow_html=True)
