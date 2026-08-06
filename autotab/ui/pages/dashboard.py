from __future__ import annotations

import os
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

def render():
    st.header("Research Dashboard")
    st.markdown("Analyze the meta-learner performance, feature distributions, and evaluation artifacts.")
    
    tabs = st.tabs(["Evaluation Artifacts", "Meta Feature Analysis", "Algorithm Win Counts", "Feature Importance"])
    
    # 1. Evaluation Artifacts
    with tabs[0]:
        st.subheader("Critical Difference Diagrams")
        cd_path = "artifacts/evaluation/cd_diagram.png"
        if os.path.exists(cd_path):
            st.image(cd_path, caption="Critical Difference Diagram")
        else:
            st.info("No CD Diagram found at artifacts/evaluation/cd_diagram.png")
            
        st.subheader("Reliability Diagrams")
        rel_path = "artifacts/evaluation/reliability_diagram.png"
        if os.path.exists(rel_path):
            st.image(rel_path, caption="Reliability Diagram")
        else:
            st.info("No Reliability Diagram found at artifacts/evaluation/reliability_diagram.png")
            
        st.subheader("UMAP / t-SNE Plots")
        tsne_path = "similarity_space.png"
        if os.path.exists(tsne_path):
            st.image(tsne_path, caption="t-SNE Similarity Space")
        else:
            st.info("No t-SNE plot found at similarity_space.png")

    # 2. Meta Feature Distribution
    with tabs[1]:
        st.subheader("Meta Feature Distribution")
        meta_dataset_path = "artifacts/meta_dataset.csv"
        if os.path.exists(meta_dataset_path):
            df = pd.read_csv(meta_dataset_path)
            feature_cols = [c for c in df.columns if not c.startswith("score_") and not c.startswith("roc_auc_") 
                            and c not in ["dataset_id", "dataset_name", "target_col", "best_algorithm", "best_f1"]]
            if feature_cols:
                selected_feat = st.selectbox("Select Meta Feature", feature_cols)
                fig, ax = plt.subplots(figsize=(10, 4))
                ax.hist(df[selected_feat].dropna(), bins=30, edgecolor="black", alpha=0.7)
                ax.set_title(f"Distribution of {selected_feat}")
                ax.set_xlabel(selected_feat)
                ax.set_ylabel("Frequency")
                st.pyplot(fig)
            else:
                st.warning("No meta-features found in the dataset.")
        else:
            st.info("No meta_dataset.csv found in artifacts folder.")

    # 3. Algorithm Win Counts
    with tabs[2]:
        st.subheader("Algorithm Win Counts")
        if os.path.exists(meta_dataset_path):
            df = pd.read_csv(meta_dataset_path)
            if "best_algorithm" in df.columns:
                win_counts = df["best_algorithm"].value_counts()
                fig, ax = plt.subplots(figsize=(8, 5))
                win_counts.plot(kind="bar", ax=ax, color="skyblue", edgecolor="black")
                ax.set_title("Number of Datasets won by each Algorithm")
                ax.set_ylabel("Count")
                ax.set_xlabel("Algorithm")
                st.pyplot(fig)
            else:
                st.warning("Column 'best_algorithm' not found in meta-dataset.")
        else:
            st.info("No meta_dataset.csv found in artifacts folder.")

    # 4. Feature Importance
    with tabs[3]:
        st.subheader("Global Feature Importance")
        importance_path = "artifacts/reports/global_importance.png"
        if os.path.exists(importance_path):
            st.image(importance_path, caption="SHAP Global Feature Importance")
        else:
            st.info("No global importance plot found at artifacts/reports/global_importance.png")
