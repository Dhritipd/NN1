import streamlit as st
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import os

# Import helper functions
from dsa.graph_utils import find_shortest_path, analyze_path, visualize_path

# -----------------------------
# Page Configuration
# -----------------------------
st.set_page_config(page_title="Genetic Pathway Analyzer", page_icon="🧬", layout="wide")

# -----------------------------
# Custom CSS for Modern, Eye-catching Design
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
        font-size: 3.5rem !important;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    
    .subtitle {
        text-align: center;
        color: #4a5568;
        font-size: 1.2rem;
        font-weight: 400;
        margin-bottom: 2rem;
        line-height: 1.6;
    }
    
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        padding: 0.75rem 2.5rem;
        border-radius: 50px;
        font-weight: 600;
        font-size: 16px;
        transition: all 0.3s ease;
        box-shadow: 0 4px 15px rgba(102,126,234,0.4);
        width: 100%;
    }
    
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 25px rgba(102,126,234,0.6);
    }
    
    .stats-card {
        background: linear-gradient(135deg, #f6f8fb 0%, #ffffff 100%);
        padding: 1.5rem;
        border-radius: 16px;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
        border-left: 4px solid #667eea;
        transition: all 0.3s ease;
    }
    
    .stats-card:hover {
        transform: translateY(-3px);
        box-shadow: 0 8px 30px rgba(102,126,234,0.15);
    }
    
    .path-result {
        background: linear-gradient(135deg, #48bb7820 0%, #38a16910 100%);
        padding: 2rem;
        border-radius: 16px;
        border-left: 5px solid #48bb78;
        margin: 1.5rem 0;
        box-shadow: 0 4px 20px rgba(0,0,0,0.08);
    }
    
    .path-arrow {
        color: #667eea;
        font-size: 1.5rem;
        font-weight: bold;
        margin: 0 0.5rem;
    }
    
    .stSelectbox > div > div > div {
        border-radius: 10px;
        border: 2px solid #e2e8f0;
        transition: all 0.3s ease;
    }
    
    [data-testid="stMetricValue"] {
        font-size: 2rem;
        font-weight: 700;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }
    
    .analysis-box {
        background: #f7fafc;
        padding: 1.5rem;
        border-radius: 12px;
        border: 1px solid #e2e8f0;
        margin: 1rem 0;
    }
    
    hr {
        margin: 2rem 0;
        border: none;
        height: 2px;
        background: linear-gradient(90deg, transparent, #667eea, transparent);
    }
    
    .dataframe {
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
    }
    
    .info-badge {
        display: inline-block;
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 0.5rem 1rem;
        border-radius: 50px;
        font-size: 0.9rem;
        font-weight: 600;
        margin: 0.5rem 0;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Page Header
# -----------------------------
st.markdown("<h1>🧬 Genetic Pathway Analyzer</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle'>Discover optimal biological pathways using advanced graph algorithms</p>", unsafe_allow_html=True)

# -----------------------------
# Load Dataset
# -----------------------------
data_path = "data/gene_interaction_dsa.csv"

if not os.path.exists(data_path):
    st.error("❌ Dataset not found! Please ensure 'gene_interaction_dsa.csv' exists in the 'data' folder.")
    st.stop()

df = pd.read_csv(data_path)

required_cols = [
    "Gene", "Protein", "Pathway_Type", "Interaction_Strength",
    "Path_Distance", "Energy_Cost", "Reliability_Score"
]

if not all(col in df.columns for col in required_cols):
    st.error("❌ Missing required columns in dataset. Please check file format.")
    st.stop()

# Success metrics
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("📊 Dataset", "Loaded", delta="Success")
with col2:
    st.metric("🧬 Genes", len(df["Gene"].unique()))
with col3:
    st.metric("🔬 Proteins", len(df["Protein"].unique()))
with col4:
    st.metric("🔗 Interactions", len(df))

# Dataset preview
with st.expander("📄 View Dataset Preview"):
    st.dataframe(df.head(15), use_container_width=True)

# -----------------------------
# Build Graph
# -----------------------------
G = nx.DiGraph()
for _, row in df.iterrows():
    weight = row["Path_Distance"] + row["Energy_Cost"] - (0.5 * row["Reliability_Score"])
    G.add_edge(row["Gene"], row["Protein"], weight=weight)

st.markdown("<br>", unsafe_allow_html=True)

# Graph statistics
st.markdown("### 📈 Network Statistics")
col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class='stats-card'>
        <h4 style='color: #667eea; margin: 0;'>🌐 Total Nodes</h4>
        <h2 style='color: #2d3748; margin: 0.5rem 0;'>{}</h2>
        <p style='color: #718096; margin: 0;'>Genes + Proteins</p>
    </div>
    """.format(len(G.nodes)), unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class='stats-card'>
        <h4 style='color: #764ba2; margin: 0;'>🔗 Connections</h4>
        <h2 style='color: #2d3748; margin: 0.5rem 0;'>{}</h2>
        <p style='color: #718096; margin: 0;'>Directed Edges</p>
    </div>
    """.format(len(G.edges)), unsafe_allow_html=True)

with col3:
    avg_degree = sum(dict(G.degree()).values()) / len(G.nodes) if len(G.nodes) > 0 else 0
    st.markdown("""
    <div class='stats-card'>
        <h4 style='color: #667eea; margin: 0;'>📊 Avg Degree</h4>
        <h2 style='color: #2d3748; margin: 0.5rem 0;'>{:.2f}</h2>
        <p style='color: #718096; margin: 0;'>Connections/Node</p>
    </div>
    """.format(avg_degree), unsafe_allow_html=True)

st.markdown("<hr>", unsafe_allow_html=True)

# -----------------------------
# Pathway Exploration Section
# -----------------------------
st.markdown("### 🔍 Pathway Exploration")
st.markdown("Select a start gene and target protein to find the optimal biological pathway")

col1, col2 = st.columns(2)
with col1:
    start_gene = st.selectbox(
        "🧬 Start Gene",
        options=sorted(df["Gene"].unique()),
        help="Select the starting gene for pathway analysis"
    )
with col2:
    target_protein = st.selectbox(
        "🔬 Target Protein",
        options=sorted(df["Protein"].unique()),
        help="Select the target protein to reach"
    )

st.markdown("<br>", unsafe_allow_html=True)

# -----------------------------
# Pathfinding
# -----------------------------
if st.button("🚀 Find Shortest Pathway"):
    with st.spinner("🧠 Computing optimal pathway..."):
        path, distance = find_shortest_path(G, start_gene, target_protein)

    if path:
        # Success message
        st.success("✅ Optimal Biological Pathway Found!")
        
        # Display path
        st.markdown("### 🗺️ Pathway Route")
        path_html = " <span class='path-arrow'>→</span> ".join([f"<strong>{node}</strong>" for node in path])
        st.markdown(f"""
        <div class='path-result'>
            <h4 style='color: #2d3748; margin-bottom: 1rem;'>Pathway Sequence:</h4>
            <div style='font-size: 1.2rem; color: #667eea;'>{path_html}</div>
            <br>
            <div style='background: white; padding: 1rem; border-radius: 8px; margin-top: 1rem;'>
                <strong style='color: #2d3748;'>Total Weighted Distance:</strong> 
                <span style='color: #667eea; font-size: 1.5rem; font-weight: 700;'>{distance:.3f}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Path metrics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("🎯 Path Length", f"{len(path)} nodes")
        with col2:
            st.metric("⚡ Steps", f"{len(path) - 1} transitions")
        with col3:
            st.metric("📊 Efficiency", f"{distance/len(path):.2f} avg weight")
        
        st.markdown("<hr>", unsafe_allow_html=True)
        
        # -----------------------------
        # Path Analysis
        # -----------------------------
        st.markdown("### 📊 Detailed Pathway Analysis")
        analysis = analyze_path(G, path)
        
        # Display analysis in formatted way
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            <div class='analysis-box'>
                <h4 style='color: #667eea;'>🔢 Node Count</h4>
                <p style='font-size: 1.8rem; font-weight: 700; color: #2d3748; margin: 0.5rem 0;'>{}</p>
            </div>
            """.format(analysis.get("node_count", "N/A")), unsafe_allow_html=True)
            
            st.markdown("""
            <div class='analysis-box'>
                <h4 style='color: #764ba2;'>🔗 Edge Count</h4>
                <p style='font-size: 1.8rem; font-weight: 700; color: #2d3748; margin: 0.5rem 0;'>{}</p>
            </div>
            """.format(analysis.get("edge_count", "N/A")), unsafe_allow_html=True)
        
        with col2:
            st.markdown("""
            <div class='analysis-box'>
                <h4 style='color: #667eea;'>⚡ Total Weight</h4>
                <p style='font-size: 1.8rem; font-weight: 700; color: #2d3748; margin: 0.5rem 0;'>{:.3f}</p>
            </div>
            """.format(analysis.get("total_weight", 0)), unsafe_allow_html=True)
            
            st.markdown("""
            <div class='analysis-box'>
                <h4 style='color: #764ba2;'>📈 Avg Weight</h4>
                <p style='font-size: 1.8rem; font-weight: 700; color: #2d3748; margin: 0.5rem 0;'>{:.3f}</p>
            </div>
            """.format(analysis.get("average_weight", 0)), unsafe_allow_html=True)
        
        # Full analysis JSON
        with st.expander("🔬 View Complete Analysis Data"):
            st.json(analysis)
        
        st.markdown("<hr>", unsafe_allow_html=True)
        
        # -----------------------------
        # Visualization
        # -----------------------------
        st.markdown("### 🎨 Interactive Network Visualization")
        st.info("💡 The visualization highlights the discovered pathway within the biological network")
        
        fig = visualize_path(G, path)
        st.pyplot(fig, use_container_width=True)
        
    else:
        st.error("⚠️ No valid pathway found between the selected gene and protein.")
        st.info("💡 Try selecting different nodes or check if they're connected in the network")

# -----------------------------
# Footer
# -----------------------------
st.markdown("<hr>", unsafe_allow_html=True)
st.markdown("""
<div style='text-align: center; color: #718096; padding: 1rem;'>
    <p style='margin: 0;'>🧬 <strong>Genetic Pathway Predictor</strong> | Powered by Graph Theory & Machine Learning</p>
    <p style='margin: 0.5rem 0 0 0; font-size: 0.9rem;'>© 2025 Advanced Bioinformatics Platform</p>
</div>
""", unsafe_allow_html=True)