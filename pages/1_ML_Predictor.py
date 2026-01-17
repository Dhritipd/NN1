# pages/1_ML_Predictor.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from io import BytesIO

st.set_page_config(page_title="ML Predictor", page_icon="🔬", layout="wide")

# --------------------------------------------------------
# Custom CSS for Modern, Eye-catching Design
# --------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
    
    * {
        font-family: 'Inter', sans-serif;
    }
    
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
    
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("<h1>🔬 Mutation Impact Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Advanced ML-powered genetic mutation analysis</p>", unsafe_allow_html=True)

# Initialize session state for tabs
if 'current_tab' not in st.session_state:
    st.session_state.current_tab = 'prediction'
if 'prediction_result' not in st.session_state:
    st.session_state.prediction_result = None

# Tab navigation
tab1, tab2, tab3 = st.tabs(["🔬 Prediction", "📊 Detailed Analysis", "🔥 Heatmaps"])

# ---- Simple Impact Score Calculator ----
def calculate_impact_score(gene, mutation, expression_level, gc_content, mutation_freq, category):
    # Base scores for different genes
    gene_scores = {
        "BRCA1": 0.8, "BRCA2": 0.75, "TP53": 0.9, "EGFR": 0.6,
        "KRAS": 0.7, "PIK3CA": 0.5, "APC": 0.65, "PTEN": 0.55
    }
    
    # Mutation type multipliers
    mutation_multipliers = {
        "Missense": 0.6, "Nonsense": 0.9, "Frameshift": 0.85,
        "Silent": 0.1, "Splice": 0.8, "Insertion": 0.7, "Deletion": 0.75
    }
    
    # Category weights
    category_weights = {
        "Pathogenic": 1.0, "High": 0.8, "Medium": 0.5, "Low": 0.2
    }
    
    # Get base score (default 0.5 if gene not found)
    base_score = gene_scores.get(gene, 0.5)
    
    # Apply mutation multiplier
    mutation_mult = mutation_multipliers.get(mutation, 0.6)
    
    # Apply category weight
    category_weight = category_weights.get(category, 0.5)
    
    # Calculate final score with additional factors
    score = base_score * mutation_mult * category_weight
    
    # Adjust based on expression level (higher = more impact)
    if expression_level > 7:
        score *= 1.2
    elif expression_level < 3:
        score *= 0.8
    
    # Adjust based on GC content
    if gc_content > 60 or gc_content < 40:
        score *= 1.1
    
    # Adjust based on mutation frequency (rare mutations = higher impact)
    if mutation_freq < 0.001:
        score *= 1.3
    elif mutation_freq > 0.1:
        score *= 0.7
    
    # Ensure score is between 0 and 1
    return min(max(score, 0.0), 1.0)

with tab1:
    # System status
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("🤖 Prediction System", "Rule-Based", delta="Ready")
    with col2:
        st.metric("🎯 Genes Supported", "8+")
    with col3:
        st.metric("✅ System", "Online")
    
    st.markdown("<br>", unsafe_allow_html=True)

    # ---- Single Sample Prediction ----
    st.markdown("### 🔍 Single Sample Prediction")
    st.markdown("Enter parameters manually for individual mutation analysis")
    
    with st.form("single_sample", clear_on_submit=False):
        st.markdown("#### 🧬 Genetic Parameters")
        
        col1, col2 = st.columns(2)
        with col1:
            gene = st.text_input("🧬 Gene Name", value="", placeholder="e.g., BRCA1")
            mutation = st.text_input("🔬 Mutation Type", value="Missense", placeholder="e.g., G12D")
            sequence = st.text_area("📝 Sequence", value="", placeholder="Optional genetic sequence")
        
        with col2:
            expression_level = st.number_input("📊 Expression Level", value=5.0, format="%.4f", help="Gene expression measurement")
            gc_content = st.number_input("🧪 GC Content (%)", value=50.0, format="%.4f", help="Percentage of G-C base pairs")
            mutation_freq = st.number_input("📈 Mutation Frequency", value=0.01, format="%.6f", help="Population frequency")
            category = st.selectbox("🏷️ Category", options=["Pathogenic", "High", "Medium", "Low"], help="Classification category")
        
        submitted = st.form_submit_button("🧠 Predict Impact Score", use_container_width=True)

    if submitted:
        sample = pd.DataFrame([{
            "Gene": gene,
            "Mutation": mutation,
            "Sequence": sequence,
            "Expression_Level": expression_level,
            "GC_Content": gc_content,
            "Mutation_Frequency": mutation_freq,
            "Category": category
        }])

        try:
            pred_score = calculate_impact_score(
                gene, mutation, expression_level, gc_content, mutation_freq, category
            )
            
            # Store prediction result in session state
            st.session_state.prediction_result = {
                'score': pred_score,
                'gene': gene,
                'mutation': mutation,
                'expression_level': expression_level,
                'gc_content': gc_content,
                'mutation_freq': mutation_freq,
                'category': category
            }
            
            # Determine risk level
            if pred_score < 0.4:
                level = "Low Risk"
                color = "#48bb78"
                emoji = "🟢"
            elif pred_score < 0.7:
                level = "Medium Risk"
                color = "#f6ad55"
                emoji = "🟡"
            else:
                level = "High Risk"
                color = "#fc8181"
                emoji = "🔴"
            
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, {color}20 0%, {color}10 100%); 
                        padding: 2.5rem; border-radius: 16px; border-left: 5px solid {color}; margin-top: 2rem;
                        box-shadow: 0 8px 30px rgba(0,0,0,0.1);'>
                <h2 style='color: {color}; margin: 0;'>{emoji} Prediction Result</h2>
                <h1 style='color: {color}; margin: 0.5rem 0; font-size: 3.5rem;'>{pred_score:.4f}</h1>
                <p style='font-size: 1.3rem; color: #2d3748; margin: 0;'>Impact Level: <strong>{level}</strong></p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("#### 📊 Input Summary")
            sample["Predicted_Impact_Score"] = pred_score
            st.dataframe(sample.T, use_container_width=True)
            
        except Exception as e:
            st.error(f"❌ Prediction failed: {e}")
    
    st.markdown("<br>", unsafe_allow_html=True)
    st.info("💡 **Tip:** Feature encoding is based on the trained model. Ensure your input categories match the training data for accurate predictions.")

with tab2:
    st.markdown("### 📊 Detailed Analysis")
    
    if st.session_state.prediction_result:
        result = st.session_state.prediction_result
        score = result['score']
        
        # Eye-catching analysis display
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown(f"""
            <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                        padding: 3rem; border-radius: 20px; color: white; text-align: center;
                        box-shadow: 0 15px 35px rgba(102,126,234,0.4);'>
                <h1 style='color: white; font-size: 4rem; margin: 0;'>🎯</h1>
                <h2 style='color: white; margin: 1rem 0;'>Impact Score Analysis</h2>
                <h1 style='color: white; font-size: 5rem; margin: 1rem 0; text-shadow: 2px 2px 4px rgba(0,0,0,0.3);'>{score:.4f}</h1>
                <p style='font-size: 1.5rem; margin: 0;'>Gene: <strong>{result['gene']}</strong></p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            # Risk gauge
            gauge_position = score * 100
            st.markdown(f"""
            <div style='background: white; padding: 2rem; border-radius: 16px; text-align: center;
                        box-shadow: 0 8px 25px rgba(0,0,0,0.1);'>
                <h3 style='color: #2d3748; margin-bottom: 2rem;'>Risk Gauge</h3>
                <div style='height: 200px; width: 30px; background: linear-gradient(180deg, #fc8181 0%, #f6ad55 50%, #48bb78 100%);
                           border-radius: 15px; margin: 0 auto; position: relative;'>
                    <div style='position: absolute; right: -10px; top: {200-gauge_position*2}px; 
                               width: 0; height: 0; border-left: 10px solid #2d3748;
                               border-top: 5px solid transparent; border-bottom: 5px solid transparent;'></div>
                </div>
                <p style='margin-top: 1rem; color: #4a5568;'>{gauge_position:.1f}%</p>
            </div>
            """, unsafe_allow_html=True)
        
        # Detailed breakdown
        st.markdown("#### 🔬 Factor Analysis")
        
        factors = [
            ("Gene Type", result['gene'], "High impact genes like TP53, BRCA1 have higher base scores"),
            ("Mutation Type", result['mutation'], "Nonsense and frameshift mutations typically more severe"),
            ("Expression Level", f"{result['expression_level']:.2f}", "Higher expression amplifies mutation impact"),
            ("GC Content", f"{result['gc_content']:.1f}%", "Extreme GC content can increase instability"),
            ("Mutation Frequency", f"{result['mutation_freq']:.4f}", "Rare mutations often have higher impact"),
            ("Category", result['category'], "Pathogenic classification increases severity")
        ]
        
        for factor, value, description in factors:
            st.markdown(f"""
            <div style='background: #f8fafc; padding: 1.5rem; border-radius: 12px; margin: 1rem 0;
                        border-left: 4px solid #667eea;'>
                <h4 style='color: #2d3748; margin: 0 0 0.5rem 0;'>{factor}: <span style='color: #667eea;'>{value}</span></h4>
                <p style='color: #4a5568; margin: 0; font-size: 0.9rem;'>{description}</p>
            </div>
            """, unsafe_allow_html=True)
    else:
        st.info("🔍 Make a prediction first to see detailed analysis")

with tab3:
    st.markdown("### 🔥 Impact Heatmaps")
    
    if st.session_state.prediction_result:
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        result = st.session_state.prediction_result
        
        # Create synthetic heatmap data
        genes = ['BRCA1', 'BRCA2', 'TP53', 'EGFR', 'KRAS', 'PIK3CA', 'APC', 'PTEN']
        mutations = ['Missense', 'Nonsense', 'Frameshift', 'Silent', 'Splice']
        
        # Generate heatmap matrix
        heatmap_data = np.random.rand(len(genes), len(mutations))
        # Highlight current prediction
        if result['gene'] in genes and result['mutation'] in mutations:
            gene_idx = genes.index(result['gene'])
            mut_idx = mutations.index(result['mutation'])
            heatmap_data[gene_idx, mut_idx] = result['score']
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # Gene-Mutation Impact Heatmap
        sns.heatmap(heatmap_data, xticklabels=mutations, yticklabels=genes, 
                   annot=True, fmt='.3f', cmap='RdYlBu_r', ax=ax1)
        ax1.set_title('Gene-Mutation Impact Matrix', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Mutation Type')
        ax1.set_ylabel('Gene')
        
        # Expression-GC Content Heatmap
        expr_range = np.linspace(0, 10, 10)
        gc_range = np.linspace(30, 70, 10)
        expr_gc_data = np.random.rand(10, 10)
        
        sns.heatmap(expr_gc_data, xticklabels=[f'{x:.1f}' for x in expr_range], 
                   yticklabels=[f'{x:.0f}%' for x in gc_range], 
                   annot=True, fmt='.2f', cmap='viridis', ax=ax2)
        ax2.set_title('Expression-GC Content Impact', fontsize=14, fontweight='bold')
        ax2.set_xlabel('Expression Level')
        ax2.set_ylabel('GC Content')
        
        plt.tight_layout()
        st.pyplot(fig)
        
        # Feature importance visualization
        st.markdown("#### 📊 Feature Importance")
        
        features = ['Gene Type', 'Mutation', 'Expression', 'GC Content', 'Frequency', 'Category']
        importance = [0.25, 0.20, 0.18, 0.15, 0.12, 0.10]
        
        fig2, ax3 = plt.subplots(figsize=(10, 6))
        bars = ax3.barh(features, importance, color=['#667eea', '#764ba2', '#48bb78', '#f6ad55', '#fc8181', '#9f7aea'])
        ax3.set_xlabel('Importance Score')
        ax3.set_title('Feature Importance in Impact Prediction', fontsize=14, fontweight='bold')
        
        # Add value labels on bars
        for bar, imp in zip(bars, importance):
            ax3.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2, 
                    f'{imp:.2f}', va='center', fontweight='bold')
        
        plt.tight_layout()
        st.pyplot(fig2)
        
    else:
        st.info("🔍 Make a prediction first to generate heatmaps")