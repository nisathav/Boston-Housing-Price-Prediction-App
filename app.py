import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import os

# Set page config
st.set_page_config(
    page_title="Boston Housing Price Prediction",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Load model and data
@st.cache_resource
def load_model():
    return joblib.load(os.path.join("model", "boston_model.pkl"))

@st.cache_data
def load_data():
    df = pd.read_csv(os.path.join("data", "boston.csv"))
    return df

model = load_model()
df = load_data()

# Sidebar navigation
st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Home", "Data Exploration", "Visualizations", "Model Prediction", "Model Performance"])

# Home Page
if page == "Home":
    st.title("🏠 Boston Housing Price Prediction App")
    st.markdown("""
    This interactive web app allows you to:
    - Explore the Boston Housing dataset
    - Visualize feature relationships
    - Predict the median house price based on input features
    """)

# Data Exploration Page
elif page == "Data Exploration":
    st.title("Data Exploration")
    
    st.subheader("Dataset Overview")
    st.write(f"Shape of dataset: {df.shape}")
    st.write("First 5 rows:")
    st.dataframe(df.head())
    
    st.subheader("Data Description")
    st.write(df.describe())
    
    st.subheader("Filter Data")
    col1, col2 = st.columns(2)
    
    with col1:
        features_filter = st.multiselect(
            "Select features to display",
            options=df.columns[:-1],
            default=df.columns[:-1]
        )
    
    filtered_df = df[features_filter + ['MEDV']]
    st.dataframe(filtered_df)

# Visualizations Page
elif page == "Visualizations":
    st.title("Data Visualizations")
    
    st.subheader("Pair Plot")
    fig = px.scatter_matrix(
        df,
        dimensions=df.columns[:-1],
        color="MEDV",
        title="Boston Housing Pair Plot",
        color_continuous_scale=px.colors.sequential.Viridis
    )
    st.plotly_chart(fig, use_container_width=True)
    
    st.subheader("Feature Distribution vs MEDV")
    feature = st.selectbox(
        "Select a feature to visualize",
        options=df.columns[:-1]
    )
    
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.scatterplot(data=df, x=feature, y="MEDV", ax=ax)
    st.pyplot(fig)
    
    st.subheader("Correlation Heatmap")
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.heatmap(df.corr(), annot=True, cmap='coolwarm', ax=ax)
    st.pyplot(fig)

# Model Prediction Page
elif page == "Model Prediction":
    st.title("Predict House Price")
    st.markdown("Enter the features below to predict the median house price ($1000s).")
    
    cols = st.columns(3)
    input_features = []
    
    for i, col_name in enumerate(df.columns[:-1]):
        val = cols[i % 3].slider(
            label=col_name,
            min_value=float(df[col_name].min()),
            max_value=float(df[col_name].max()),
            value=float(df[col_name].mean())
        )
        input_features.append(val)
    
    if st.button("Predict Price"):
        pred = model.predict([input_features])[0]
        st.success(f"Predicted House Price: ${pred*1000:.2f}")

# Model Performance Page
elif page == "Model Performance":
    st.title("Model Performance Metrics")
    st.markdown("Performance metrics from training are available in the project report.")
    st.info("R² Score and RMSE were computed during model training.")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("Built with Streamlit 🏠")
