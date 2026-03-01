# Loan Risk Prediction: Data Analytics Project

## 📌 Project Overview
The **Loan Risk Prediction Dataset** is a comprehensive project designed to simulate a real-world financial lending environment. The primary goal is to predict whether a loan application will be approved based on applicant demographic, financial, and employment information.

This project is an end-to-end machine learning workflow, covering data cleaning, exploratory data analysis (EDA), feature engineering, and binary classification modeling.

## 📊 Dataset Characteristics
- **Total Rows:** 5000 loan applications.
- **Features:** A mix of numerical and categorical variables (Income, Credit Score, Education, etc.).
- **Target Variable:** `LoanApproved` (1 = Approved, 0 = Rejected).
- **Format:** CSV (Tabular structured data).

## 🚀 Key Features & Challenges
- **Missing Value Handling:** Handled missing values in `Income`, `CreditScore`, and `Education` using statistical imputation.
- **Data Anomalies:** Identified and corrected negative values in `LoanAmount` to ensure data integrity.
- **Advanced EDA:**
    - **Automated Profiling:** Comprehensive data audit report generated using `ydata-profiling`.
    - **3D Interactive Visualization:** Explored high-dimensional relationships (Income, Credit Score, Loan Amount) via interactive Plotly 3D scatter plots.
    - **Bivariate Analysis:** Analyzed the interplay between Income and Credit Score.
    - **Categorical Insights:** Evaluated approval rates across different Education levels and Employment types.
- **Feature Importance:** Utilized Random Forest to identify that **Credit Score** and **Employment Type** are the strongest predictors of loan approval.
- **Modeling & Evaluation:** Implemented and compared Logistic Regression and Random Forest models with full confusion matrix analysis.

## 📁 Project Structure
```text
loan_risk_prediction/
├── data/
│   └── loan_risk_prediction_dataset.csv  # Raw Dataset
├── plots/                                # Saved EDA and Performance plots
│   ├── correlation_heatmap.png
│   ├── roc_curve.png
│   └── ...
├── analysis.py                           # Main implementation script
├── requirements.txt                      # Project dependencies
└── README.md                             # Project Documentation
```

## 🛠️ Installation & Usage

1. **Clone the repository:**
   ```bash
   git clone <your-repo-link>
   cd loan_risk_prediction
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Run the analysis:**
   ```bash
   python analysis.py
   ```

## 📈 Results Summary
- **Model Comparison:** 
  - **Logistic Regression:** ~86.5% Accuracy
  - **Random Forest:** ~96.5% Accuracy
- **Key Performance Metrics (Random Forest):**
  - **Accuracy:** 96.50%
  - **ROC-AUC Score:** 0.9439
- **Top Feature Influencers:** Credit Score and Income were found to be the most critical factors in loan approval.

## 💡 Real-World Problem Solved
Automating the loan approval process helps financial institutions:
- Reduce manual overhead and processing time.
- Minimize human bias in credit assessments.
- Improve risk management by identifying high-risk applicants accurately.

## 📝 License
This project is intended for educational and research use.
