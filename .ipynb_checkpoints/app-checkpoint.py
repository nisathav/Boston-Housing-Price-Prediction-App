import streamlit as st
import pandas as pd
import pickle
import numpy as np

# Load model
model = pickle.load(open("model/boston_model.pkl", "rb"))

# Load dataset
df = pd.read_csv("data/boston.csv")

st.title("Boston Housing Price Prediction")
st.write("""
### Predict the Median Value of a Home in $1000's
This app uses the Boston Housing dataset and a trained machine learning model.
""")

# Sidebar navigation
menu = ["Data Exploration", "Model Prediction", "Model Performance"]
choice = st.sidebar.selectbox("Menu", menu)

if choice == "Data Exploration":
    st.subheader("Dataset Overview")
    st.write(df.head())
    st.write(f"Shape: {df.shape}")
    st.write("Statistics:")
    st.write(df.describe())

    # Simple chart
    st.write("Average price by number of rooms:")
    avg_price_by_rm = df.groupby("RM")["MEDV"].mean()
    st.bar_chart(avg_price_by_rm)

elif choice == "Model Prediction":
    st.subheader("Enter House Features")
    features = []
    for col in df.columns[:-1]:
        val = st.number_input(f"{col}", float(df[col].min()), float(df[col].max()), float(df[col].mean()))
        features.append(val)
    
    if st.button("Predict Price"):
        pred = model.predict([features])[0]
        st.success(f"Predicted House Price: ${pred*1000:.2f}")

elif choice == "Model Performance":
    st.subheader("Model Performance Metrics")
    st.write("Performance metrics from training are shown in the project report.")
    st.info("R² Score and RMSE were computed during training.")
