The Problem
Traditional HR systems react to burnout after it happens. The goal here was to build a model that flags at-risk employees early, using data organizations already collect — stress levels, work hours, manager support scores, sleep habits, and more.

Dataset

Source: Kaggle — Tech Mental Health & Burnout Dataset
Size: ~150,000 employee records
Features: 25 variables across 4 domains — demographic, organizational, behavioral, and psychological
Target: burnout_level — Low (0) / Medium (1) / High (2)


Note on data integrity: We removed burnout_score from the feature set before modeling. It correlates strongly with the target (r ≈ 0.71) and including it would cause data leakage — producing inflated accuracy that wouldn't hold in real deployment.


Methods
Preprocessing

Missing values: median imputation for numerical, mode for categorical
Categorical encoding: Label Encoding
Feature scaling: StandardScaler (applied to LR, KNN, Naive Bayes)
Train/test split: 80/20, stratified

Models Compared
ModelAccuracyNotesLogistic Regression~93%Best accuracy + interpretabilityRandom Forest~93%Best feature importance analysisDecision Tree~91%Most interpretable rulesKNN~91%Distance-based, no training phaseNaive Bayes~89%Fastest probabilistic baseline
Additional Analysis

PCA — dimensionality reduction to visualize burnout class separation
K-Means clustering — employee profiling for targeted wellness programs


Key Findings

Stress level is the strongest predictor of burnout (importance score: 0.21 in Random Forest)
Employees working 60+ hours/week are disproportionately represented in the high-burnout group
Work-life balance (r = −0.31) and manager support (r = −0.20) act as protective factors
Age, gender, and job role show near-zero correlations — burnout is structural, not demographic
PCA confirms that high- and low-burnout employees are visually separable in 2D feature space
Logistic Regression matches Random Forest — the decision boundary is approximately linear, meaning simpler models are deployment-ready


Repository Structure
├── Predicting_At-Risk_Employees_in_Tech.ipynb   # Main modeling notebook
├── Tech_mental_health.ipynb                     # EDA and exploration notebook
├── tech_mental_health_burnout.csv               # Dataset
├── Report.pdf                                   # Full project report
├── Presentation.pdf                             # Project presentation slides

How to Run

Clone the repository
Install dependencies: pip install pandas numpy scikit-learn matplotlib seaborn
Open either notebook in Jupyter or Google Colab
Run all cells in order


Business Recommendations

Deploy a real-time burnout risk scoring system integrated with HR systems
Set working-hour alerts when employees consistently exceed 55 hrs/week
Invest in manager development — direct manager support has the strongest protective effect
Use cluster-based employee profiles to design targeted wellness programs (not one-size-fits-all)
