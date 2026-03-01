import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from ydata_profiling import ProfileReport
import plotly.express as px

# Create plots directory if it doesn't exist
if not os.path.exists('plots'):
    os.makedirs('plots')

# 1. Load the Dataset
print("Loading dataset...")
df = pd.read_csv("loan_risk_prediction_dataset.csv")

# 2. Exploratory Data Analysis (Initial)
print("\nDataset Info:")
print(df.info())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nBasic Statistics:")
print(df.describe())

# 3. Data Cleaning
print("\nCleaning data...")

# Address challenge: Negative LoanAmount
# We'll treat negative values as errors and convert them to absolute values or replace them.
# Here, we'll use absolute values as a simple fix.
df['LoanAmount'] = df['LoanAmount'].abs()

# Handle missing values
# Numerical columns: Fill with median
num_cols = ['Income', 'LoanAmount', 'CreditScore', 'YearsExperience', 'Age']
for col in num_cols:
    df[col] = df[col].fillna(df[col].median())

# Categorical columns: Fill with mode or 'Unknown'
cat_cols = ['Gender', 'Education', 'City', 'EmploymentType']
for col in cat_cols:
    df[col] = df[col].fillna(df[col].mode()[0])

print("Missing values after cleaning:", df.isnull().sum().sum())

# 3.1 Generate Automated Profile Report
print("\nGenerating Automated EDA Report (ydata-profiling)...")
profile = ProfileReport(df, title="Loan Risk Prediction Profile Report", explorative=True)
profile.to_file("loan_profile_report.html")
print("Profile report saved as 'loan_profile_report.html'")

# 4. Data Visualization
print("\nGenerating EDA plots...")

# Setting aesthetic style
sns.set_theme(style="whitegrid")

# Target Variable Distribution
plt.figure(figsize=(6, 4))
sns.countplot(x='LoanApproved', data=df, palette='viridis')
plt.title('Distribution of Loan Approval (Target)')
plt.savefig('plots/target_distribution.png')
plt.close()

# Correlation Matrix
plt.figure(figsize=(10, 8))
# Only numeric columns for correlation
corr_matrix = df.select_dtypes(include=[np.number]).corr()
sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', fmt=".2f")
plt.title('Correlation Heatmap')
plt.savefig('plots/correlation_heatmap.png')
plt.close()

# Relationship between CreditScore and LoanApproved
plt.figure(figsize=(8, 6))
sns.boxplot(x='LoanApproved', y='CreditScore', data=df)
plt.title('Credit Score vs Loan Approval')
plt.savefig('plots/credit_score_vs_approval.png')
plt.close()

# Income vs Loan Approved
plt.figure(figsize=(8, 6))
sns.violinplot(x='LoanApproved', y='Income', data=df)
plt.title('Income Distribution by Loan Approval')
plt.savefig('plots/income_vs_approval.png')
plt.close()

# Bivariate Analysis: Income vs CreditScore
plt.figure(figsize=(10, 6))
sns.scatterplot(x='Income', y='CreditScore', hue='LoanApproved', data=df, alpha=0.6)
plt.title('Income vs Credit Score (Colored by Loan Approval)')
plt.savefig('plots/bivariate_income_credit.png')
plt.close()

# Categorical Insights: Approval Rate by Education
plt.figure(figsize=(8, 6))
sns.barplot(x='Education', y='LoanApproved', data=df, palette='magma')
plt.title('Loan Approval Rate by Education Level')
plt.ylabel('Approval Probability')
plt.savefig('plots/approval_by_education.png')
plt.close()

# 4.1 Advanced 3D Visualization (Plotly)
print("\nGenerating 3D Interactive Plot (Plotly)...")
fig = px.scatter_3d(df, x='Income', y='CreditScore', z='LoanAmount',
                    color='LoanApproved', 
                    title='3D Visualization: Income vs Credit Score vs Loan Amount',
                    labels={'LoanApproved': 'Approved (1/0)'},
                    opacity=0.7)
fig.write_html("plots/3d_loan_analysis.html")
print("3D Interactive plot saved as 'plots/3d_loan_analysis.html'")

# 5. Feature Engineering and Preprocessing
print("\nPreprocessing data for modeling...")

# Encode Categorical Variables
le = LabelEncoder()
for col in cat_cols:
    df[col] = le.fit_transform(df[col])

# Split Features and Target
X = df.drop('LoanApproved', axis=1)
y = df['LoanApproved']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# 6. Model Training and Evaluation
print("\nTraining Models...")

# Logistic Regression
lr_model = LogisticRegression()
lr_model.fit(X_train_scaled, y_train)
lr_y_pred = lr_model.predict(X_test_scaled)

print("\n--- Logistic Regression Results ---")
print(f"Accuracy: {accuracy_score(y_test, lr_y_pred):.4f}")
print("Classification Report:")
print(classification_report(y_test, lr_y_pred))

# Confusion Matrix Heatmap for Logistic Regression
plt.figure(figsize=(8, 6))
sns.heatmap(confusion_matrix(y_test, lr_y_pred), annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix: Logistic Regression')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.savefig('plots/confusion_matrix_lr.png')
plt.close()

# Random Forest
rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
rf_model.fit(X_train, y_train) # Random Forest handles raw numeric features well
rf_y_pred = rf_model.predict(X_test)
rf_y_prob = rf_model.predict_proba(X_test)[:, 1]

print("\n--- Random Forest Results ---")
print(f"Accuracy: {accuracy_score(y_test, rf_y_pred):.4f}")
print("Classification Report:")
print(classification_report(y_test, rf_y_pred))

# 7. Model Evaluation (ROC-AUC)
roc_auc = roc_auc_score(y_test, rf_y_prob)
print(f"\nRandom Forest ROC-AUC Score: {roc_auc:.4f}")

# Plot ROC Curve
fpr, tpr, _ = roc_curve(y_test, rf_y_prob)
plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curve')
plt.legend(loc="lower right")
plt.savefig('plots/roc_curve.png')
plt.close()

# 8. Feature Importance (Random Forest)
print("\nExtracting feature importance...")
importances = rf_model.feature_importances_
feature_names = X.columns
feature_importance_df = pd.DataFrame({'Feature': feature_names, 'Importance': importances})
feature_importance_df = feature_importance_df.sort_values(by='Importance', ascending=False)

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance_df, palette='viridis')
plt.title('Feature Importance (Random Forest)')
plt.savefig('plots/feature_importance.png')
plt.close()

print("\nTop 5 Important Features:")
print(feature_importance_df.head())

print("\nAll plots have been saved to the 'plots/' directory.")
print("Project Analysis Complete!")
