"""
Streamlit App for Exploratory Data Analysis
This app loads the Iris dataset and provides interactive data exploration tools.
"""

import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.datasets import load_iris

# Configure the page
st.set_page_config(
    page_title="EDA - Iris Dataset",
    page_icon="📊",
    layout="wide"
)

# Title and description
st.title("📊 Exploratory Data Analysis - Iris Dataset")
st.markdown("Interactive tool to explore the Iris dataset with statistics and visualizations.")

# Load the Iris dataset
iris = load_iris()
iris_df = pd.DataFrame(iris.data, columns=iris.feature_names)
iris_df["Species"] = iris.target_names[iris.target]

# Display the first rows of the data
st.header("Dataset Overview")

# Create two columns for better layout
col1, col2 = st.columns(2)

with col1:
    st.subheader("First Rows of Data")
    # Allow user to select number of rows to display
    num_rows = st.slider("Number of rows to display:", min_value=1, max_value=20, value=5)
    st.dataframe(iris_df.head(num_rows), use_container_width=True)

with col2:
    st.subheader("Dataset Info")
    st.write(f"**Total Rows:** {len(iris_df)}")
    st.write(f"**Total Columns:** {len(iris_df.columns)}")
    st.write(f"**Column Names:** {', '.join(iris_df.columns)}")

# Display summary statistics
st.header("Summary Statistics")
st.subheader("Descriptive Statistics")
st.dataframe(iris_df.describe(), use_container_width=True)

# Column selection for visualization
st.header("Interactive Visualizations")

# Get numeric columns (excluding Species which is categorical)
numeric_columns = iris_df.select_dtypes(include=['float64', 'int64']).columns.tolist()

# User selection for visualizations
selected_column = st.selectbox(
    "Select a numeric column for histogram:",
    numeric_columns
)

col1, col2 = st.columns(2)

# Histogram
with col1:
    st.subheader(f"Histogram - {selected_column}")
    hist_fig = px.histogram(
        iris_df,
        x=selected_column,
        nbins=20,
        color="Species",
        title=f"Distribution of {selected_column}",
        labels={"count": "Frequency"}
    )
    st.plotly_chart(hist_fig, use_container_width=True)

# Scatter plot
with col2:
    st.subheader("Scatter Plot")
    
    # Select two numeric columns for scatter plot
    col_x = st.selectbox(
        "Select X-axis column:",
        numeric_columns,
        key="scatter_x"
    )
    
    col_y = st.selectbox(
        "Select Y-axis column:",
        numeric_columns,
        key="scatter_y",
        index=1 if len(numeric_columns) > 1 else 0
    )
    
    scatter_fig = px.scatter(
        iris_df,
        x=col_x,
        y=col_y,
        color="Species",
        title=f"{col_x} vs {col_y}",
        labels={"Species": "Iris Species"}
    )
    st.plotly_chart(scatter_fig, use_container_width=True)

# Display species distribution
st.header("Species Distribution")
species_counts = iris_df["Species"].value_counts()
species_fig = px.bar(
    x=species_counts.index,
    y=species_counts.values,
    labels={"x": "Species", "y": "Count"},
    title="Number of Samples per Species",
    color=species_counts.index
)
st.plotly_chart(species_fig, use_container_width=True)

# Footer
st.markdown("---")
st.markdown("*Built with Streamlit and Plotly for interactive data exploration*")
