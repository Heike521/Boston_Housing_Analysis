# 📊 Boston Housing Analysis

This project analyzes the **Boston Housing dataset** using statistical
methods, machine learning models, and visualization techniques.  
The goal is to identify key factors influencing housing prices and to build
models that can predict the median home value (**MEDV**).

---

## 📦 Features

- Data loading and preprocessing with **DataLoadAndPrepare**
  - Handling of missing values, duplicates, and outliers
  - One-hot encoding of categorical variables
  - Scaling of numerical features
- Boston-specific adjustments:
  - `CHAS` → integer
  - `RAD` → categorical
  - `CRIM_log` → logarithmic feature
- Export functions:
  - Save cleaned dataset as `.csv`
  - Save process information as `.json`
  - Save feature specifications as `.json`
- Scatter plots and regression plots (e.g., RM, LSTAT, CRIM vs. MEDV)
- Structured logging output for all steps
- All results and reports stored in a dedicated output folder

---

## 🧮 Methods & Models

1. **Descriptive Statistics**  
   Overview of distributions, correlations, and key dataset insights.  

2. **Visualization**  
   Scatter plots, correlation heatmaps, cluster visualizations.  

3. **Modeling (planned/extendable)**  
   - Linear Regression  
   - K-Nearest Neighbors (KNN)  
   - Decision Trees  
   - Feedforward Neural Network  

---

## 🔧 Prerequisites

```bash
pip install -r requirements.txt

---

## Minimum dependencies:

pandas
numpy
scikit-learn
matplotlib
jupyter

---

## 📂 Project Structure
Boston_Housing_Analysis/
├─ Boston_Housing_Analysis.ipynb   # Jupyter Notebook
├─ data/                           # Input data (place housing.csv here)
├─ speicher_daten/                 # Outputs (CSV/JSON/plots)
├─ .gitignore
├─ requirements.txt
├─ README.md
├─ README_EN.md
├─ KURZINFO.md
└─ CHANGELOG.md

---

## 👩‍💻 Author & Project Status

Author: Heike Fasold
Project: Boston Housing Analysis
Status as of: September 26, 2025

The aim of this project is to implement a complete workflow from
data preprocessing to modeling and evaluation — with a focus on
reproducibility and clear project structure
