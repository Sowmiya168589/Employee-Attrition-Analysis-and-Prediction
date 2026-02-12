# employee_attrition_complete_app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_auc_score,
    roc_curve
)

# -----------------------------
# 1. Title
# -----------------------------
st.title("👨‍💼 Employee Attrition Analysis & Prediction")

# -----------------------------
# 2. Load Dataset
# -----------------------------
@st.cache_data
def load_data():
    df = pd.read_csv("D:\sowmiya\Python\Employee-Attrition - Employee-Attrition.csv")
    return df

df = load_data()

st.subheader("📊 Dataset Preview")
st.write(df.head())

# -----------------------------
# 3. Data Cleaning
# -----------------------------
df.drop(["EmployeeCount", "EmployeeNumber", "Over18", "StandardHours"],
        axis=1, inplace=True, errors="ignore")

df["Attrition"] = df["Attrition"].map({"Yes": 1, "No": 0})

df.fillna(df.median(numeric_only=True), inplace=True)

# -----------------------------
# 4. Feature Engineering
# -----------------------------
df["TenureCategory"] = pd.cut(df["YearsAtCompany"],
                              bins=[0,2,5,10,40],
                              labels=[0,1,2,3])

# -----------------------------
# 5. Label Encoding
# -----------------------------
label_encoders = {}

for col in df.select_dtypes(include="object").columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    label_encoders[col] = le

# -----------------------------
# 6. EDA Section
# -----------------------------
st.subheader("📈 Exploratory Data Analysis")

col1, col2 = st.columns(2)

with col1:
    fig1 = plt.figure()
    sns.countplot(x="Attrition", data=df)
    plt.title("Attrition Distribution")
    st.pyplot(fig1)

with col2:
    fig2 = plt.figure(figsize=(6,4))
    sns.heatmap(df.corr(), cmap="coolwarm")
    plt.title("Correlation Heatmap")
    st.pyplot(fig2)

# -----------------------------
# 7. Model Building
# -----------------------------
X = df.drop("Attrition", axis=1)
y = df["Attrition"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# -----------------------------
# 8. Model Evaluation
# -----------------------------
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:,1]

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc_auc = roc_auc_score(y_test, y_prob)

st.subheader("📊 Model Evaluation Metrics")

st.write(f"✅ Accuracy: {accuracy:.2f}")
st.write(f"🎯 Precision: {precision:.2f}")
st.write(f"📢 Recall: {recall:.2f}")
st.write(f"⚖️ F1 Score: {f1:.2f}")
st.write(f"📈 AUC-ROC: {roc_auc:.2f}")

# Confusion Matrix
st.subheader("🔢 Confusion Matrix")
cm = confusion_matrix(y_test, y_pred)

fig_cm = plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.xlabel("Predicted")
plt.ylabel("Actual")
st.pyplot(fig_cm)

# ROC Curve
st.subheader("📈 ROC Curve")
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

fig_roc = plt.figure()
plt.plot(fpr, tpr)
plt.plot([0,1], [0,1], linestyle="--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
st.pyplot(fig_roc)

# Feature Importance
st.subheader("⭐ Feature Importance")

importance = pd.DataFrame({
    "Feature": X.columns,
    "Importance": model.feature_importances_
}).sort_values("Importance", ascending=False)

fig_imp = plt.figure(figsize=(8,6))
sns.barplot(x="Importance", y="Feature", data=importance.head(10))
st.pyplot(fig_imp)

# -----------------------------
# 9. Prediction Section
# -----------------------------
st.subheader("📝 Predict Employee Attrition")

age = st.number_input("Age", 18, 60, 30)
income = st.number_input("Monthly Income", 1000, 20000, 5000)
job_sat = st.slider("Job Satisfaction", 1, 4, 3)
years = st.number_input("Years At Company", 0, 40, 5)
overtime = st.selectbox("OverTime", ["Yes", "No"])

overtime_val = 1 if overtime == "Yes" else 0

if st.button("Predict"):

    input_dict = {
        "Age": age,
        "MonthlyIncome": income,
        "JobSatisfaction": job_sat,
        "YearsAtCompany": years,
        "OverTime": overtime_val
    }

    input_df = pd.DataFrame([input_dict])

    for col in X.columns:
        if col not in input_df.columns:
            input_df[col] = 0

    input_df = input_df[X.columns]

    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][1]

    if prediction == 1:
        st.error(f"⚠️ High Risk of Attrition (Probability: {probability:.2f})")
    else:
        st.success(f"✅ Low Risk of Attrition (Probability: {probability:.2f})")

# -----------------------------
# 10. Business Insights
# -----------------------------
st.subheader("🏢 Business Insights")

st.write("""
• Identify high-risk employees early  
• Reduce hiring and training costs  
• Improve employee engagement  
• Support HR strategic decisions  
""")
