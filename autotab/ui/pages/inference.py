"""
autotab.ui.pages.inference
==========================
Main inference and recommendation page.
"""

import os
from pathlib import Path
import pandas as pd
import streamlit as st
import requests
import matplotlib.pyplot as plt
import shap

from autotab.ui.components import render_dataset_overview, render_recommendation
from autotab.pipeline.inference import AutoTabService

# Local instance of service for standalone UI mode
# In production, this would make HTTP calls to FastAPI
@st.cache_resource
def get_service():
    return AutoTabService(recommender_path="artifacts/meta_learner.pkl")

def render():
    st.header("New Inference")
    
    uploaded_file = st.file_uploader("Upload CSV Dataset", type=["csv"])
    
    if uploaded_file is not None:
        # Save temp file
        temp_dir = Path("artifacts/uploads")
        temp_dir.mkdir(parents=True, exist_ok=True)
        file_path = temp_dir / uploaded_file.name
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
            
        df = pd.read_csv(file_path)
        
        target_col = st.selectbox("Select Target Column", options=df.columns.tolist(), index=len(df.columns)-1)
        
        render_dataset_overview(df, target_col)
        
        if st.button("Recommend Algorithm", type="primary"):
            with st.spinner("Analyzing dataset and generating recommendation..."):
                try:
                    service = get_service()
                    result = service.process(str(file_path), target_col, dataset_name=uploaded_file.name)
                    
                    st.divider()
                    
                    # Display metrics
                    render_recommendation(result.best_algorithm, result.confidence, result.nlp_explanation)
                    
                    # Store result in session state for optional training
                    st.session_state["inference_result"] = result
                    st.session_state["file_path"] = str(file_path)
                    st.session_state["target_col"] = target_col
                    
                except Exception as e:
                    st.error(f"Inference failed: {e}")
                    
        # Optional Training
        if "inference_result" in st.session_state:
            res = st.session_state["inference_result"]
            st.divider()
            st.subheader(f"Train {res.best_algorithm}")
            
            if st.button(f"Train Model Now"):
                with st.spinner(f"Training {res.best_algorithm} on the dataset..."):
                    try:
                        service = get_service()
                        save_path = f"artifacts/{res.best_algorithm}_model.pkl"
                        service.train_model(
                            st.session_state["file_path"], 
                            st.session_state["target_col"], 
                            res.best_algorithm, 
                            save_path
                        )
                        st.success(f"Model trained successfully! Saved to {save_path}")
                        
                        # Provide download
                        with open(save_path, "rb") as f:
                            st.download_button("Download Model", f, file_name=f"{res.best_algorithm}_model.pkl")
                            
                    except Exception as e:
                        st.error(f"Training failed: {e}")
