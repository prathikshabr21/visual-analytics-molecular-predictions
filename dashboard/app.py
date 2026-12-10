from pathlib import Path
import runpy
import streamlit as st

st.set_page_config(
    page_title="Understanding Molecular Predictions",
    page_icon="🧪",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent

# ==================================================
# Compact dashboard styling
# ==================================================

st.markdown(
    """
    <style>

    .block-container {
        padding-top: 1.8rem;
        padding-bottom: 0.8rem;
        max-width: 1500px;
    }

    h1 {
        font-size: 1.8rem !important;
        padding-bottom: 0.15rem !important;
    }

    h2 {
        font-size: 1.3rem !important;
    }

    h3 {
        font-size: 1.05rem !important;
    }

    div[data-testid="stVerticalBlock"] {
        gap: 0.55rem;
    }

    div[data-testid="stMetricValue"] {
        font-size: 1.55rem;
    }

    div[data-testid="stMetricLabel"] {
        font-size: 0.85rem;
    }

    div[data-testid="stMetric"] {
        padding: 8px 12px;
        border: 1px solid rgba(128,128,128,0.2);
        border-radius: 8px;
    }

    section[data-testid="stSidebar"] {
        min-width: 245px;
    }

    div[data-testid="stCaptionContainer"] {
        font-size: 0.78rem;
    }

    hr {
        margin-top: 0.6rem !important;
        margin-bottom: 0.6rem !important;
    }

    </style>
    """,
    unsafe_allow_html=True
)

# ==================================================
# Task navigation
# ==================================================

task = st.sidebar.selectbox(
    "Project task",
    [
        "Task 1 — Our Experiments",
        "Task 2 — Shared Model"
    ],
    index=1,
    key="project_task_selector"
)

st.sidebar.divider()

if task == "Task 1 — Our Experiments":

    runpy.run_path(
        str(ROOT / "app_task1_backup.py"),
        run_name="__main__"
    )

else:

    st.sidebar.title("Molecular Analytics")

    from app_task2 import render_task2

    render_task2()