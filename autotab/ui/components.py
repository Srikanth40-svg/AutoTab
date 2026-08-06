"""
autotab.ui.components
=====================
Reusable UI components for Streamlit.
"""

import streamlit as st
import pandas as pd


def render_dataset_overview(df: pd.DataFrame, target_col: str):
    """Render basic dataset stats."""
    st.subheader("Dataset Overview")
    
    col1, col2, col3 = st.columns(3)
    col1.metric("Samples", df.shape[0])
    col2.metric("Features", df.shape[1] - 1)
    
    if target_col in df.columns:
        n_classes = df[target_col].nunique()
        col3.metric("Target Classes", n_classes)
        
    st.dataframe(df.head(10))


def render_recommendation(best_algo: str, confidence: float, nlp_explanation: str):
    """Render the recommendation results."""
    st.subheader("Recommendation")
    
    st.success(f"### Best Algorithm: {best_algo}")
    st.progress(confidence, text=f"Confidence Score: {confidence:.2f}")
    
    st.markdown("#### Why this algorithm?")
    st.info(nlp_explanation)
