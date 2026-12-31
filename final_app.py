import streamlit as st
import pandas as pd
import joblib
import re
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Household Electricity Analytics & Predictor",
    page_icon="⚡",
    layout="wide"
)

# Custom CSS - Pink, Blue & Purple Gradient Theme
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #ec4899 0%, #8b5cf6 50%, #3b82f6 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 24px rgba(139, 92, 246, 0.30);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: white;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        opacity: 0.92;
        font-size: 1rem;
    }
    /* Buang garisan merah default Streamlit pada Tab & tukar ke gradient pink-ungu-biru */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        border-bottom: 1px solid rgba(139, 92, 246, 0.25);
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 10px 10px 0 0;
        font-weight: 600;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(236,72,153,0.18), rgba(139,92,246,0.18), rgba(59,130,246,0.18));
        color: #ffffff !important;
        border-bottom: 3px solid #8b5cf6 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }
    /* Kad seksyen borang */
    .form-section-title {
        font-size: 0.92rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #c084fc;
        margin: 0.8rem 0 0.4rem 0;
        padding-bottom: 4px;
        border-bottom: 1px solid rgba(192, 132, 252, 0.25);
    }
    /* Empty state kad sebelah kanan */
    .empty-card {
        background: linear-gradient(135deg, rgba(236,72,153,0.08), rgba(139,92,246,0.10), rgba(59,130,246,0.08));
        border: 1.5px dashed rgba(139, 92, 246, 0.45);
        border-radius: 16px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        margin-top: 0.5rem;
    }
    .empty-card h3 {
        margin: 0.4rem 0;
        color: #e2e8f0;
        font-size: 1.25rem;
    }
    .empty-card p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }
    .kpi-card {
        background: linear-gradient(135deg, rgba(236, 72, 153, 0.08), rgba(139, 92, 246, 0.08), rgba(59, 130, 246, 0.08));
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 14px;
        padding: 1.2rem;
        text-align: center;
    }
    .kpi-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8b5cf6;
        font-weight: 700;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        margin-top: 0.2rem;
    }
    .result-badge {
        padding: 1.2rem;
        border-radius: 14px;
        text-align: center;
        margin: 1rem 0;
        font-weight: 700;
    }
    .badge-low {
        background: rgba(59, 130, 246, 0.14);
        border: 2px solid #3b82f6;
        color: #2563eb;
    }
    .badge-medium {
        background: rgba(139, 92, 246, 0.14);
        border: 2px solid #8b5cf6;
        color: #7c3aed;
    }
    .badge-high {
        background: rgba(236, 72, 153, 0.14);
        border: 2px solid #ec4899;
        color: #db2777;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #ec4899, #8b5cf6, #3b82f6);
        border: none;
        color: white;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover {
        opacity: 0.92;
        border: none;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

TARGET_COL = '21. What is your household’s average monthly electricity bill? '
HOUSE_COL = '13. What type of house do you live in?'
PEOPLE_COL = '1. How many people live in your household?'
AC_COL = '4. How many air conditioners does your household have?'
AC_HRS_COL = '5. On average, how many hours per day are the air conditioners used?'
WASH_COL = '8. On average, how many times per week is the washing machine used?'
IRON_COL = '11. On average, how many hours per week is an electric iron used?'
BULB_COL = '12. Approximately how many light bulbs are installed in your house?'
COOK_COL = '14. What is the main method used for cooking?'

# RM101 - RM300 digabungkan jadi Medium
LEVEL_MAP = {
    'RM100 or below': 'Low',
    'RM101 - RM200': 'Medium',
    'RM201 - RM300': 'Medium',
    'Above RM300': 'High'
}

LEVEL_ORDER = ['Low', 'Medium', 'High']
LEVEL_COLORS = {'Low': '#3b82f6', 'Medium': '#8b5cf6', 'High': '#ec4899'}

# Helper function untuk
