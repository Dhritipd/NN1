import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
import heapq

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="Gene Stability Predictor", page_icon="🛡️", layout="wide")

# -----------------------------
# Custom CSS
# -----------------------------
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
    
    .stability-card {
        background: linear-gradient(135deg, #f6f8fb 0%, #ffffff 100%);
        padding: 2rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        margin: 1rem 0;
        border-left: 4px solid;
        transition: all 0.3s ease;
    }
    
    .stability-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(0,0,0,0.12);
    }
    
    .gauge-container {
        background: linear-gradient(135deg, #f8fafc 0%, #ffffff 100%);
        padding: 2rem;
        border-radius: 16px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        margin: 1rem 0;
    }
    
    .gauge {
        height: 20px;
        background: linear-gradient(90deg, #fc8181 0%, #f6ad55 50%, #48bb78 100%);
        border-radius: 10px;
        margin: 1rem 0;
        position: relative;
    }
    
    .gauge-marker {
        position: absolute;
        top: -5px;
        width: 4px;
        height: 30px;
        background: #2d3748;
        border-radius: 2px;
    }
    
    .rank-table {
        background: white;
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        margin: 1rem 0;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 2.5rem;
        font-weight: 700;
        background: linear-gradient(135deg, #2d3748 0%, #1a202c 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    hr {
        margin: 2rem 0;
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Load Model and Components
# -----------------------------
MODEL_PATH = "models/stability_index_model.pkl"
SCALER_PATH = "models/stability_index_scaler.pkl"
FEATURES_PATH = "models/stability_index_features.pkl"

def load_stability_components():
    """Load the trained stability model and preprocessing components"""
    if not all(os.path.exists(path) for path in [MODEL_PATH, SCALER_PATH, FEATURES_PATH]):
        return None, None, None, "⚠️ Model files not found. Please train the stability model first."
    
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        feature_names = joblib.load(FEATURES_PATH)
        return model, scaler, feature_names, None
    except Exception as e:
        return None, None, None, f"⚠️ Error loading model: {e}"

# -----------------------------
# DSA: Priority Queue for Top Stable Genes
# -----------------------------
class GeneStabilityHeap:
    def __init__(self, max_size=5):
        self.max_size = max_size
        self.heap = []
    
    def add_gene(self, gene_name, stability_score, features):
        """Add gene to heap, maintaining only top N most stable genes"""
        heapq.heappush(self.heap, (stability_score, gene_name, features))
        if len(self.heap) > self.max_size:
            heapq.heappop(self.heap)
    
    def get_top_genes(self):
        """Get top stable genes in descending order"""
        return sorted(self.heap, reverse=True)

# -----------------------------
# Page Header
# -----------------------------
st.markdown("<h1>🛡️ Gene Stability Predictor</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Predict gene stability under mutation stress and expression variability</p>", unsafe_allow_html=True)

# Load model
model, scaler, feature_names, error = load_stability_components()

if error:
    st.error(error)
    st.info("💡 Please ensure the stability model is trained and saved in the models directory")
    st.stop()

# Success metrics
col1, col2, col3 = st.columns(3)
with col1:
    st.metric("🤖 Model Status", "Loaded", delta="Ready")
with col2:
    st.metric("📊 Features", len(feature_names))
with col3:
    st.metric("🎯 Target", "Stability Index")

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------
# Single Gene Prediction
# -----------------------------
st.markdown("### 🔍 Single Gene Stability Prediction")

with st.form("stability_prediction"):
    st.markdown("#### 🧬 Genetic Parameters")
    
    col1, col2 = st.columns(2)
    
    with col1:
        amino_acid_length = st.number_input(
            "🔢 Amino Acid Length", 
            min_value=50, 
            max_value=5000, 
            value=300,
            help="Length of the protein sequence"
        )
        hydrophobicity_index = st.number_input(
            "💧 Hydrophobicity Index", 
            min_value=0.0, 
            max_value=1.0, 
            value=0.5,
            format="%.3f",
            help="Measure of protein hydrophobicity"
        )
        gc_content = st.slider(
            "🧬 GC Content (%)", 
            min_value=0.0, 
            max_value=100.0, 
            value=50.0,
            help="Percentage of G-C base pairs"
        )
        binding_affinity = st.number_input(
            "⚡ Binding Affinity (kcal/mol)", 
            min_value=-20.0, 
            max_value=0.0, 
            value=-8.5,
            format="%.2f",
            help="Protein binding energy"
        )
    
    with col2:
        thermal_stability = st.number_input(
            "🔥 Thermal Stability (°C)", 
            min_value=0.0, 
            max_value=100.0, 
            value=37.0,
            help="Temperature stability threshold"
        )
        mutation_frequency = st.slider(
            "📈 Mutation Frequency", 
            min_value=0.0, 
            max_value=1.0, 
            value=0.01,
            format="%.4f",
            help="Frequency of mutations in population"
        )
        expression_level = st.slider(
            "📊 Expression Level (%)", 
            min_value=0.0, 
            max_value=100.0, 
            value=75.0,
            help="Gene expression percentage"
        )
        interaction_score = st.number_input(
            "🔗 Interaction Score", 
            min_value=0.0, 
            max_value=10.0, 
            value=7.5,
            format="%.2f",
            help="Protein interaction strength"
        )
    
    gene_name = st.text_input(
        "🏷️ Gene Name (Optional)",
        placeholder="e.g., TP53, BRCA1, EGFR",
        help="Name for reference in results"
    )
    
    submitted = st.form_submit_button("🧠 Predict Stability Index", use_container_width=True)

# Initialize heap for top genes
if 'stability_heap' not in st.session_state:
    st.session_state.stability_heap = GeneStabilityHeap(max_size=5)

if submitted:
    try:
        # Prepare input data
        input_data = pd.DataFrame([{
            "Amino_Acid_Length": amino_acid_length,
            "Hydrophobicity_Index": hydrophobicity_index,
            "GC_Content(%)": gc_content,
            "Binding_Affinity(kcal/mol)": binding_affinity,
            "Thermal_Stability(°C)": thermal_stability,
            "Mutation_Frequency": mutation_frequency,
            "Expression_Level(%)": expression_level,
            "Interaction_Score": interaction_score
        }])
        
        # Scale features
        X_scaled = scaler.transform(input_data)
        
        # Predict stability
        stability_score = model.predict(X_scaled)[0]
        stability_score = max(0.0, min(1.0, stability_score))  # Clamp between 0-1
        
        # Add to heap if gene name provided
        if gene_name:
            features_dict = {
                "Amino_Acid_Length": amino_acid_length,
                "GC_Content": gc_content,
                "Mutation_Frequency": mutation_frequency
            }
            st.session_state.stability_heap.add_gene(gene_name, stability_score, features_dict)
        
        # Determine stability level
        if stability_score < 0.3:
            level = "Highly Unstable"
            color = "#fc8181"
            emoji = "🔴"
            description = "Gene is highly susceptible to mutations and environmental stress"
        elif stability_score < 0.7:
            level = "Moderately Stable"
            color = "#f6ad55"
            emoji = "🟡"
            description = "Gene shows moderate resistance to mutations and stress"
        else:
            level = "Highly Stable"
            color = "#48bb78"
            emoji = "🟢"
            description = "Gene maintains function well under stress conditions"
        
        # Display results
        st.success("✅ Stability Prediction Completed!")
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.markdown(f"""
            <div class='stability-card' style='border-left-color: {color};'>
                <h3 style='color: {color}; margin: 0;'>{emoji} Prediction Result</h3>
                <h1 style='color: {color}; margin: 0.5rem 0; font-size: 3.5rem;'>{stability_score:.4f}</h1>
                <p style='font-size: 1.3rem; color: #2d3748; margin: 0;'>Stability Level: <strong>{level}</strong></p>
                <p style='color: #718096; margin: 1rem 0 0 0;'>{description}</p>
            </div>
            """, unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class='gauge-container'>
                <h4 style='color: #2d3748;'>📊 Stability Scale</h4>
                <div class='gauge'>
                    <div class='gauge-marker' style='left: 30%;'></div>
                    <div class='gauge-marker' style='left: 70%;'></div>
                </div>
                <div style='display: flex; justify-content: space-between; font-size: 0.8rem; color: #718096;'>
                    <span>Unstable</span>
                    <span>Moderate</span>
                    <span>Stable</span>
                </div>
            </div>
            """, unsafe_allow_html=True)
        
        # Show current marker position
        marker_position = stability_score * 100
        st.markdown(f"""
        <div style='text-align: center; color: #4a5568; margin-top: 1rem;'>
            <strong>Current Position: {marker_position:.1f}%</strong>
        </div>
        """, unsafe_allow_html=True)
        
    except Exception as e:
        st.error(f"❌ Prediction failed: {e}")

st.markdown("<hr>", unsafe_allow_html=True)

# -----------------------------
# Top Stable Genes Ranking
# -----------------------------
st.markdown("### 🏆 Top Stable Genes Ranking")

top_genes = st.session_state.stability_heap.get_top_genes()

if top_genes:
    st.markdown("#### 📈 Most Stable Genes (Priority Queue)")
    
    # Create ranking table
    rank_data = []
    for i, (score, gene_name, features) in enumerate(top_genes):
        rank_data.append({
            "Rank": i + 1,
            "Gene": gene_name,
            "Stability Score": f"{score:.4f}",
            "Amino Acids": features.get("Amino_Acid_Length", "N/A"),
            "GC Content": f"{features.get('GC_Content', 'N/A')}%",
            "Mutation Freq": f"{features.get('Mutation_Frequency', 'N/A'):.4f}"
        })
    
    rank_df = pd.DataFrame(rank_data)
    st.dataframe(rank_df, use_container_width=True)
    
    # DSA explanation
    with st.expander("🧠 Data Structure Explanation"):
        st.markdown("""
        **Priority Queue Implementation:**
        - Uses Python's `heapq` module for efficient min-heap operations
        - Maintains only the top 5 most stable genes
        - Time Complexity: O(log n) for insertions and deletions
        - Automatically removes least stable gene when heap exceeds size limit
        
        **How it works:**
        1. Each gene prediction is added to the heap
        2. Heap maintains genes in ascending order of stability score
        3. When heap size exceeds 5, the least stable gene is removed
        4. Results are sorted in descending order for display
        """)
else:
    st.info("💡 Predict stability for genes with names to see them ranked here!")



# -----------------------------
# Footer
# -----------------------------
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; color: #718096; padding: 1rem;'>
    <p style='margin: 0;'>🛡️ <strong>Gene Stability Predictor</strong> | Powered by Machine Learning & Priority Queues</p>
    <p style='margin: 0.5rem 0 0 0; font-size: 0.9rem;'>Stability Index: 0-0.3 (Unstable) | 0.3-0.7 (Moderate) | 0.7-1.0 (Stable)</p>
</div>
""", unsafe_allow_html=True)