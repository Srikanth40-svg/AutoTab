"""
autotab.ui.app
==============
Streamlit Dashboard Entry Point.
"""

import streamlit as st

st.set_page_config(
    page_title="AutoTab - Meta-Learning Recommender",
    page_icon="🤖",
    layout="wide"
)

st.title("AutoTab: Automatic Model Recommendation")
st.markdown("""
Welcome to AutoTab. Upload a tabular dataset, and our meta-learning engine will 
analyze its features and recommend the absolute best machine learning algorithm.
""")

st.sidebar.title("Navigation")
page = st.sidebar.radio("Go to", ["Inference", "Benchmark History", "Research Dashboard"])

if page == "Inference":
    import autotab.ui.pages.inference as inference_page
    inference_page.render()
elif page == "Benchmark History":
    st.info("Benchmark History dashboard coming soon.")
elif page == "Research Dashboard":
    import autotab.ui.pages.dashboard as dashboard_page
    dashboard_page.render()
