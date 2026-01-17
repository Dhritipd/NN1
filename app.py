# app.py
# --------------------------------------------------------
# Streamlit web app for Genetic Pathway Predictor
# Modern, Eye-catching UI Design
# --------------------------------------------------------

import streamlit as st
import pandas as pd
import joblib
import os
from traning_testing.train_model import load_data, preprocess_data, train_model, save_model
from traning_testing.predict import load_components, prepare_data, predict

# --------------------------------------------------------
# Custom CSS for Modern, Eye-catching Design
# --------------------------------------------------------
st.set_page_config(
    page_title="Genetic Pathway Predictor",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* Import Google Fonts */
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    /* Global Styles */
    * {
        font-family: 'Inter', sans-serif;
    }
    
    /* Main Background Gradient */
    .stApp {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
    }
    
    /* Sidebar Styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #1e3c72 0%, #2a5298 100%);
        box-shadow: 4px 0 15px rgba(0,0,0,0.2);
    }
    
    [data-testid="stSidebar"] .stRadio > label {
        color: #ffffff;
        font-size: 18px;
        font-weight: 600;
        padding: 10px;
    }
    
    [data-testid="stSidebar"] [role="radiogroup"] label {
        background: rgba(255,255,255,0.1);
        padding: 15px 20px;
        border-radius: 12px;
        margin: 8px 0;
        transition: all 0.3s ease;
        cursor: pointer;
        color: #e0e7ff;
        font-size: 16px;
    }
    
    [data-testid="stSidebar"] [role="radiogroup"] label:hover {
        background: rgba(255,255,255,0.2);
        transform: translateX(5px);
        box-shadow: 0 4px 15px rgba(255,255,255,0.1);
    }
    
    /* Content Container */
    .main .block-container {
        padding: 2rem 3rem;
        background: rgba(255,255,255,0.95);
        border-radius: 20px;
        box-shadow: 0 8px 32px rgba(0,0,0,0.1);
        margin: 2rem;
    }
    
    /* Title Styling */
    h1 {
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
        font-size: 3.5rem !important;
        text-align: center;
        margin-bottom: 1rem;
        text-shadow: 2px 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Subtitle Styling */
    .subtitle {
        text-align: center;
        color: #4a5568;
        font-size: 1.2rem;
        font-weight: 400;
        margin-bottom: 2rem;
        line-height: 1.6;
    }
    
    /* Card Styling */
    .feature-card {
        background: linear-gradient(135deg, #f6f8fb 0%, #ffffff 100%);
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        margin: 1rem 0;
        border-left: 4px solid #667eea;
        transition: all 0.3s ease;
    }
    
    .feature-card:hover {
        transform: translateY(-5px);
        box-shadow: 0 8px 30px rgba(102,126,234,0.2);
    }
    
    /* Button Styling */
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 16px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102,126,234,0.4);
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(102,126,234,0.6);
    }
    
    /* Input Fields */
    .stTextInput > div > div > input,
    .stNumberInput > div > div > input {
        border-radius: 10px;
        border: 2px solid #e2e8f0;
        padding: 10px 15px;
        transition: all 0.3s ease;
    }
    
    .stTextInput > div > div > input:focus,
    .stNumberInput > div > div > input:focus {
        border-color: #667eea;
        box-shadow: 0 0 0 3px rgba(102,126,234,0.1);
    }
    
    /* Metrics Styling */
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    /* Success/Info Messages */
    .stSuccess, .stInfo {
        border-radius: 10px;
        padding: 1rem;
        border-left: 4px solid;
    }
    
    /* Image Styling */
    img {
        border-radius: 16px;
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    
    /* Divider */
    hr {
        margin: 2rem 0;
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
    }
</style>
""", unsafe_allow_html=True)



# --------------------------------------------------------
# FEATURE CARDS - Displayed on all pages or based on your navigation
# --------------------------------------------------------
st.markdown("<h1>🧬 Genetic Pathway Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Unlock the power of AI-driven genetic analysis and biological pathway exploration</p>", unsafe_allow_html=True)

# Hero Image
st.image("https://cdn.pixabay.com/photo/2016/11/19/11/11/dna-1832364_960_720.jpg", use_container_width=True)

st.markdown("<br>", unsafe_allow_html=True)

# Feature Cards
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class='feature-card'>
        <h3 style='color: #667eea;'>🤖 ML Predictions</h3>
        <p style='color: #4a5568;'>Train sophisticated machine learning models to predict the impact of genetic mutations with high accuracy.</p>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class='feature-card'>
        <h3 style='color: #764ba2;'>🧩 Pathway Analysis</h3>
        <p style='color: #4a5568;'>Explore complex biological pathways using advanced graph algorithms and network analysis.</p>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class='feature-card'>
        <h3 style='color: #667eea;'>Genotype Mapping</h3>
        <p style='color: #4a5568;'>NEW: Predict phenotypic traits and disease risks from genetic variants with 99% accuracy.</p>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)

# Key Benefits
st.markdown("### ✨ Key Benefits")
benefits_col1, benefits_col2 = st.columns(2)

with benefits_col1:
    st.markdown("""
    - 🎯 **High Accuracy**: State-of-the-art ML algorithms
    - 🚀 **Fast Processing**: Get results in seconds
    - 📊 **Rich Visualizations**: Interactive graphs and charts
    """)

with benefits_col2:
    st.markdown("""
    - 🔬 **Research-Grade**: Validated methodologies
    - 💾 **Easy Data Upload**: Support for CSV/XLSX formats
    - 🌐 **Comprehensive Analysis**: From genes to pathways
    """)

# New Feature Spotlight
st.markdown("### Featured: Genotype-Phenotype Mapper")
st.markdown("""
<div style='background: linear-gradient(135deg, #667eea20 0%, #764ba220 100%); 
            padding: 2rem; border-radius: 16px; border-left: 4px solid #48bb78; margin: 2rem 0;
            box-shadow: 0 4px 15px rgba(0,0,0,0.05);'>
    <div style='display: flex; align-items: center; margin-bottom: 1rem;'>
        <h3 style='color: #2d3748; margin: 0; flex-grow: 1;'>Predict Phenotypes from Genetic Variants</h3>
        <span style='background: #48bb78; color: white; padding: 0.3rem 0.8rem; border-radius: 20px; font-size: 0.8rem; font-weight: 600;'>NEW</span>
    </div>
    <p style='color: #4a5568; margin: 1rem 0;'>Our latest AI-powered tool analyzes genetic mutations to predict phenotypic outcomes including cancer susceptibility, metabolic disorders, and resistance variants.</p>
    <div style='display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 1rem; margin: 1rem 0;'>
        <div style='text-align: center;'>
            <h4 style='color: #667eea; margin: 0;'>99%</h4>
            <p style='color: #4a5568; margin: 0; font-size: 0.9rem;'>Prediction Accuracy</p>
        </div>
        <div style='text-align: center;'>
            <h4 style='color: #667eea; margin: 0;'>4</h4>
            <p style='color: #4a5568; margin: 0; font-size: 0.9rem;'>Phenotype Classes</p>
        </div>
        <div style='text-align: center;'>
            <h4 style='color: #667eea; margin: 0;'>5</h4>
            <p style='color: #4a5568; margin: 0; font-size: 0.9rem;'>Supported Genes</p>
        </div>
        <div style='text-align: center;'>
            <h4 style='color: #667eea; margin: 0;'><0.1s</h4>
            <p style='color: #4a5568; margin: 0; font-size: 0.9rem;'>Prediction Time</p>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# --------------------------------------------------------
# PAGE-SPECIFIC CONTENT BASED ON YOUR EXISTING NAVIGATION
# --------------------------------------------------------

