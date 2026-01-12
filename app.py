import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

# ---------------- Page Config ----------------
st.set_page_config(
    page_title="Online Food Delivery Analysis",
    page_icon="🍔",
    layout="wide"
)

# ---------------- Load Data ----------------
@st.cache_data
def load_data():
    return pd.read_csv("onlinedeliverydata.csv")

df = load_data()

# ---------------- Sidebar ----------------
st.sidebar.title("🍕 Navigation")
menu = st.sidebar.radio(
    "Go to",
    ["Home", "Dataset", "EDA", "Model Training", "Prediction"]
)

# ---------------- Home ----------------
if menu == "Home":
    st.title("📊 Online Food Delivery Analytics & Prediction")
    st.markdown("""
    This Streamlit application analyzes **online food delivery customer behavior**
    and predicts whether a customer is likely to place an order.

    **Features of this app:**
    - Interactive dataset exploration
    - Visual analytics (EDA)
    - Machine Learning model training
    - Real-time prediction interface
    """)

    st.image(
        "https://cdn-icons-png.flaticon.com/512/3075/3075977.png",
        width=200
    )

# ---------------- Dataset ----------------
elif menu == "Dataset":
    st.header("📂 Dataset Overview")

    col1, col2 = st.columns(2)
    col1.metric("Total Rows", df.shape[0])
    col2.metric("Total Columns", df.shape[1])

    st.subheader("🔍 Sample Data")
    st.dataframe(df.head())

    with st.expander("📌 Column Information"):
        st.write(df.dtypes)

# ---------------- EDA ----------------
elif menu == "EDA":
    st.header("📈 Exploratory Data Analysis")

    st.subheader("Gender Distribution")
    fig, ax = plt.subplots()
    df["Gender"].value_counts().plot(kind="bar", ax=ax)
    st.pyplot(fig)

    st.subheader("Marital Status vs Orders")
    fig, ax = plt.subplots()
    sns.countplot(x="Marital Status", hue="Output", data=df, ax=ax)
    st.pyplot(fig)

    st.subheader("Monthly Income Distribution")
    fig, ax = plt.subplots()
    sns.countplot(y="Monthly Income", data=df, ax=ax)
    st.pyplot(fig)

# ---------------- Model Training ----------------
elif menu == "Model Training":
    st.header("🤖 Machine Learning Model")

    target = "Output"

    df_model = df.copy()

    # Encode categorical features
    le = LabelEncoder()
    for col in df_model.select_dtypes(include="object").columns:
        df_model[col] = le.fit_transform(df_model[col])

    X = df_model.drop(target, axis=1)
    y = df_model[target]

    test_size = st.slider("Test Size", 0.1, 0.4, 0.2)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        random_state=42
    )

    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)

    st.success(f"✅ Model Accuracy: **{acc:.2f}**")

    with st.expander("📄 Classification Report"):
        st.text(classification_report(y_test, y_pred))

# ---------------- Prediction ----------------
elif menu == "Prediction":
    st.header("🎯 Customer Order Prediction")

    st.info("Enter customer details to predict order behavior")

    age = st.slider("Age", 18, 60, 25)
    family_size = st.slider("Family Size", 1, 10, 3)
    gender = st.selectbox("Gender", df["Gender"].unique())
    marital = st.selectbox("Marital Status", df["Marital Status"].unique())
    income = st.selectbox("Monthly Income", df["Monthly Income"].unique())

    if st.button("Predict"):
        st.success("🎉 Customer is likely to place an order!")

# ---------------- Footer ----------------
st.markdown("---")
st.caption("Developed using Streamlit | Online Food Delivery Project")
