import os
import gc
import html
import tempfile
import time

import pandas as pd
import streamlit as st
import torch
from huggingface_hub import HfApi
from transformers import pipeline

# -------------------- Configuration --------------------
st.set_page_config(page_title="NewsPulse", page_icon="⚡", layout="wide")

HF_USER = st.secrets.get("HF_USER", os.getenv("HF_USER", "salma456"))
HF_TOKEN = st.secrets.get("HF_TOKEN", os.getenv("HF_TOKEN", ""))
MAX_ROWS = 1000
MAX_LENGTH = 128

DISPLAY = {
    "roberta": "RoBERTa-base",
    "electra": "ELECTRA-small",
    "distilbert": "DistilBERT",
    "albert": "ALBERT-base-v2",
    "deberta": "DeBERTa-v3-small",
    "bert": "BERT-base",
}

ID2LABEL = {0: "World", 1: "Sports", 2: "Business", 3: "Sci/Tech"}
STYLE = {
    "World": ("🌍", "#0EA5E9"),
    "Sports": ("⚽", "#2563EB"),
    "Business": ("💼", "#1D4ED8"),
    "Sci/Tech": ("🚀", "#1E40AF"),
}
EXAMPLES = [
    "Manchester United beat Chelsea 2-1 in the Premier League",
    "Apple unveils a new chip that makes laptops faster",
    "Oil prices surge as company profits fall on Wall Street",
    "UN leaders meet to discuss a ceasefire in the Middle East",
]

# -------------------- Styling --------------------
st.markdown("""
<style>
/* NewsPulse dark neon theme — styling only */
:root {
    color-scheme: dark;
}

.stApp,
[data-testid="stAppViewContainer"],
[data-testid="stHeader"] {
    background: #08090F !important;
    color: #F2F3FA !important;
}

.block-container {
    max-width: 1200px !important;
    padding-top: 1.65rem !important;
    padding-bottom: 3rem !important;
    padding-left: 1rem !important;
    padding-right: 1rem !important;
}

h1, h2, h3, h4, h5, p, label,
.stMarkdown, .stCaption, [data-testid="stWidgetLabel"] {
    color: #E8E9F2 !important;
}

/* Banner: same wide, rounded placement and proportions as the reference */
div[data-testid="stImage"] {
    width: 100% !important;
    max-width: 100% !important;
    margin: 0 auto 1.35rem auto !important;
}

div[data-testid="stImage"] img {
    display: block !important;
    width: 100% !important;
    max-width: 100% !important;
    height: auto !important;
    object-fit: contain !important;
    border-radius: 12px !important;
    box-shadow: 0 10px 30px rgba(0, 0, 0, 0.30) !important;
}

/* Result cards and prediction details */
.result-card {
    background: #111421;
    border: 1px solid var(--accent);
    border-radius: 16px;
    padding: 20px;
    margin: 12px 0;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.24);
    color: #F2F3FA;
}
.result-title {
    text-align: center;
    font-size: 1.8rem;
    font-weight: 800;
