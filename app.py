# =========================================================
# HEART DISEASE PREDICTION APP
# RANDOM FOREST CLASSIFIER - STREAMLIT
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =========================================================
# PAGE CONFIG
# =========================================================

st.set_page_config(
    page_title="Heart Disease Predictor",
    page_icon="❤️",
    layout="wide"
)

# =========================================================
# TITLE
# =========================================================

st.title("❤️ Heart Disease Prediction App")
st.write("Machine Learning Project using Random Forest Classifier")

# =========================================================
# LOAD DATASET
# =========================================================

df = pd.read_csv("heart.csv")

# =========================================================
# SHOW DATASET
# =========================================================

st.subheader("📄 Dataset")

if st.checkbox("Show Dataset"):
    st.dataframe(df)

# =========================================================
# DATASET INFORMATION
# =========================================================

st.subheader("📊 Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.write("Dataset Shape")
    st.write(df.shape)

with col2:
    st.write("Missing Values")
    st.write(df.isnull().sum())

# =========================================================
# VISUALIZATION
# =========================================================

st.subheader("📈 Data Visualization")

# TARGET COUNT

fig1, ax1 = plt.subplots()

sns.countplot(x='target', data=df, ax=ax1)

ax1.set_title("Target Count")
ax1.set_xlabel("0 = No Disease, 1 = Disease")

st.pyplot(fig1)

# HEATMAP

fig2, ax2 = plt.subplots(figsize=(12,8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap='coolwarm',
    ax=ax2
)

ax2.set_title("Correlation Heatmap")

st.pyplot(fig2)

# =========================================================
# FEATURES & TARGET
# =========================================================

X = df.drop("target", axis=1)
y = df["target"]

# =========================================================
# TRAIN TEST SPLIT
# =========================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# =========================================================
# FEATURE SCALING
# =========================================================

scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================================================
# MODEL TRAINING
# =========================================================

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=6,
    random_state=42
)

model.fit(X_train, y_train)

# =========================================================
# MODEL EVALUATION
# =========================================================

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

st.subheader("🎯 Model Accuracy")

st.success(f"Accuracy: {accuracy * 100:.2f}%")

# =========================================================
# CONFUSION MATRIX
# =========================================================

st.subheader("📌 Confusion Matrix")

cm = confusion_matrix(y_test, y_pred)

fig3, ax3 = plt.subplots()

sns.heatmap(
    cm,
    annot=True,
    fmt='d',
    cmap='Blues',
    ax=ax3
)

ax3.set_xlabel("Predicted")
ax3.set_ylabel("Actual")

st.pyplot(fig3)

# =========================================================
# CLASSIFICATION REPORT
# =========================================================

st.subheader("📋 Classification Report")

report = classification_report(y_test, y_pred)

st.text(report)

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

st.subheader("⭐ Feature Importance")

importance = model.feature_importances_

feature_df = pd.DataFrame({
    'Feature': X.columns,
    'Importance': importance
})

feature_df = feature_df.sort_values(
    by='Importance',
    ascending=False
)

st.dataframe(feature_df)

fig4, ax4 = plt.subplots(figsize=(10,6))

sns.barplot(
    x='Importance',
    y='Feature',
    data=feature_df,
    ax=ax4
)

ax4.set_title("Feature Importance")

st.pyplot(fig4)

# =========================================================
# FEATURE MEANINGS
# =========================================================

st.subheader("ℹ️ Feature Value Meanings")

st.markdown("""
| Feature | Values Meaning |
|---|---|
| Sex | 0 = Female, 1 = Male |
| Chest Pain Type (cp) | 0 = Typical Angina, 1 = Atypical Angina, 2 = Non-anginal Pain, 3 = Asymptomatic |
| Fasting Blood Sugar (fbs) | 0 = ≤120 mg/dl, 1 = >120 mg/dl |
| Rest ECG (restecg) | 0 = Normal, 1 = ST-T Wave Abnormality, 2 = Left Ventricular Hypertrophy |
| Exercise Angina (exang) | 0 = No, 1 = Yes |
| Slope | 0 = Upsloping, 1 = Flat, 2 = Downsloping |
| CA | Number of major vessels (0–3) |
| Thal | 0 = Normal, 1 = Fixed Defect, 2 = Reversible Defect, 3 = Unknown |
| Target | 0 = No Heart Disease, 1 = Heart Disease |
""")

# =========================================================
# USER INPUT
# =========================================================

st.subheader("🩺 Enter Patient Details")

col1, col2 = st.columns(2)

with col1:

    age = st.slider("Age", 20, 100, 50)

    sex_option = st.selectbox(
        "Sex",
        ["Female", "Male"]
    )

    sex = 0 if sex_option == "Female" else 1

    cp = st.selectbox(
        "Chest Pain Type",
        {
            0: "Typical Angina",
            1: "Atypical Angina",
            2: "Non-anginal Pain",
            3: "Asymptomatic"
        }.keys(),
        format_func=lambda x: {
            0: "Typical Angina",
            1: "Atypical Angina",
            2: "Non-anginal Pain",
            3: "Asymptomatic"
        }[x]
    )

    trestbps = st.slider(
        "Resting Blood Pressure",
        80,
        200,
        120
    )

    chol = st.slider(
        "Cholesterol",
        100,
        600,
        200
    )

    fbs_option = st.selectbox(
        "Fasting Blood Sugar > 120 mg/dl?",
        ["No", "Yes"]
    )

    fbs = 1 if fbs_option == "Yes" else 0

with col2:

    restecg = st.selectbox(
        "Rest ECG",
        {
            0: "Normal",
            1: "ST-T Wave Abnormality",
            2: "Left Ventricular Hypertrophy"
        }.keys(),
        format_func=lambda x: {
            0: "Normal",
            1: "ST-T Wave Abnormality",
            2: "Left Ventricular Hypertrophy"
        }[x]
    )

    thalach = st.slider(
        "Maximum Heart Rate",
        60,
        220,
        150
    )

    exang_option = st.selectbox(
        "Exercise Induced Angina",
        ["No", "Yes"]
    )

    exang = 1 if exang_option == "Yes" else 0

    oldpeak = st.slider(
        "Oldpeak",
        0.0,
        6.0,
        1.0
    )

    slope = st.selectbox(
        "Slope",
        {
            0: "Upsloping",
            1: "Flat",
            2: "Downsloping"
        }.keys(),
        format_func=lambda x: {
            0: "Upsloping",
            1: "Flat",
            2: "Downsloping"
        }[x]
    )

    ca = st.selectbox(
        "Number of Major Vessels",
        [0,1,2,3]
    )

    thal = st.selectbox(
        "Thal",
        {
            0: "Normal",
            1: "Fixed Defect",
            2: "Reversible Defect",
            3: "Unknown"
        }.keys(),
        format_func=lambda x: {
            0: "Normal",
            1: "Fixed Defect",
            2: "Reversible Defect",
            3: "Unknown"
        }[x]
    )

# =========================================================
# PREDICTION
# =========================================================

input_data = np.array([[
    age,
    sex,
    cp,
    trestbps,
    chol,
    fbs,
    restecg,
    thalach,
    exang,
    oldpeak,
    slope,
    ca,
    thal
]])

input_data = scaler.transform(input_data)

prediction = model.predict(input_data)

# =========================================================
# PREDICT BUTTON
# =========================================================

if st.button("Predict Heart Disease"):

    if prediction[0] == 1:

        st.error("⚠️ Person HAS Heart Disease")

    else:

        st.success("✅ Person DOES NOT have Heart Disease")

# =========================================================
# FOOTER
# =========================================================

st.markdown("---")
st.write("Built using Streamlit and Random Forest Classifier")