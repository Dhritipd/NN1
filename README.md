# 🧬 Genofy – AI-Based Genetic Analysis & Prediction System

Genofy is an AI-powered system designed to analyze genetic data and provide intelligent predictions related to gene behavior, inheritance patterns, and phenotype mapping. Built using machine learning and deployed with Streamlit, it offers an interactive multi-module interface for exploring complex biological insights.

---

## 🚀 Features

* 🤖 **ML Predictor**
  Predicts outcomes using trained machine learning models

* 🧬 **Pathway Analyzer**
  Analyzes biological pathways and gene interactions

* 📊 **Gene Stability Predictor**
  Evaluates the stability and reliability of gene expressions

* 🧬 **Genetic Inheritance Predictor**
  Predicts inheritance patterns across generations

* 🔗 **Genotype → Phenotype Mapper**
  Maps genetic composition to observable traits

---

## 🧠 Tech Stack

* **Language:** Python
* **Framework:** Streamlit
* **Concepts:** Machine Learning, Genetic Analysis
* **Libraries:** NumPy, Pandas, Scikit-learn

---

## ⚙️ How It Works

1. User interacts through a Streamlit interface
2. Inputs genetic or biological data
3. Backend modules process and analyze data
4. Different components perform:

   * Prediction
   * Stability analysis
   * Inheritance modeling
   * Phenotype mapping
5. Results are displayed interactively

---

## 📁 Project Structure

```
Genofy/
│
├── data/                         # Dataset and input files
├── dsa/                          # Supporting algorithms / logic
├── models/                       # Trained ML models
│
├── pages/                        # Streamlit multi-page modules
│   ├── 1_ML_Predictor.py
│   ├── 2_Pathway_Analyzer.py
│   ├── 3_Gene_Stability_Predictor.py
│   ├── 4_Genetic_Inheritance_Predictor.py
│   ├── 5_Genotype_Phenotype_mapper.py
│
├── training_modules/
│   └── stability_index/
│
├── traning_testing/              # Training & testing scripts
│
├── app.py                        # Main Streamlit app entry point
├── requirements.txt              # Dependencies
├── setup_genotype_phenotype.py   # Setup script
├── test_genotype_integration.py  # Testing script
├── README_Genotype_Phenotype.md
│
└── README.md
```

---

## ▶️ How to Run (Streamlit)

### 1. Clone the repository

```
git clone https://github.com/your-username/genofy.git
cd genofy
```

### 2. Install dependencies

```
pip install -r requirements.txt
```

### 3. Run the application

```
streamlit run app.py
```

---

## 🌐 Open in Browser

After running, open:

```
http://localhost:8501
```

---

## 💡 Additional Notes

* Install Streamlit if not installed:

```
pip install streamlit
```

* This is a **multi-page Streamlit app**, so all modules appear in the sidebar automatically

---

## 📊 Use Cases

* 🧬 Genetic research and analysis
* 🏥 Healthcare prediction systems
* 📈 Biological data modeling
* 🧠 AI-driven scientific insights

---

## 🎯 Future Scope

* Integration with real genomic datasets
* Deep learning-based prediction models
* Advanced visualization dashboards
* Cloud deployment (Streamlit Cloud / AWS)

---

## 👨‍💻 Author

**Dhriti Prasad**

---

## ⭐ Support

If you found this project useful, consider giving it a ⭐ on GitHub!
