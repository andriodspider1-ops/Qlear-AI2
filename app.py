import base64
import io
import json
import os
import re
import time
from datetime import datetime
from typing import List, Literal, Optional

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from groq import Groq
from PIL import Image
from pydantic import BaseModel, Field

# ---------------------------------------------------------------------------
# Page config
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Qlear AI — NIFT Cheque Reader",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Day / Night themes
# ---------------------------------------------------------------------------
if "dark_mode" not in st.session_state:
    st.session_state.dark_mode = False

THEMES = {
    "light": {
        "scheme": "light",
        "bg1": "#E8EFFC", "bg2": "#F6F9FE",
        "card": "#FFFFFF", "text": "#0F1B3D", "muted": "#5B6B8C",
        "line": "#D8E2F4", "field": "#AEBFE0", "input": "#FFFFFF", "soft": "#F2F6FE",
        "accent": "#1D6BF3", "head1": "#0F3F94", "head2": "#1B5FD1",
        "side1": "#0A1F4D", "side2": "#0D2D6E",
        "green": "#0E8A5E", "green-bg": "#E2F6EC",
        "amber": "#8F560A", "amber-bg": "#FDF1DA",
        "red": "#B3261E", "red-bg": "#FCE8E6",
        "blue-bg": "#E3EDFD", "shadow": "rgba(15, 45, 110, 0.08)",
        "k1": "#EAF2FF", "k2": "#E5F8EE", "k3": "#EFEBFE", "k4": "#FFF5E1",
        "i1": "#CFE1FF", "i2": "#C4EFDA", "i3": "#DDD5FB", "i4": "#FCE7B2",
    },
    "dark": {
        "scheme": "dark",
        "bg1": "#080E1D", "bg2": "#0E1730",
        "card": "#111B33", "text": "#E7EDFB", "muted": "#9AA9CA",
        "line": "#22325A", "field": "#4A6199", "input": "#0B1530", "soft": "#0D1833",
        "accent": "#3B82F6", "head1": "#123A86", "head2": "#1D63D8",
        "side1": "#050A18", "side2": "#091431",
        "green": "#34D399", "green-bg": "rgba(52, 211, 153, 0.14)",
        "amber": "#FBBF24", "amber-bg": "rgba(251, 191, 36, 0.13)",
        "red": "#F87171", "red-bg": "rgba(248, 113, 113, 0.14)",
        "blue-bg": "rgba(59, 130, 246, 0.18)", "shadow": "rgba(0, 0, 0, 0.35)",
        "k1": "#12244A", "k2": "#102A27", "k3": "#1D1B40", "k4": "#2A2415",
        "i1": "#1E3B73", "i2": "#14473A", "i3": "#32296E", "i4": "#5A4615",
    },
}
_theme = THEMES["dark" if st.session_state.dark_mode else "light"]
THEME_VARS = (
    "<style>:root{"
    + "".join(f"--{k}:{v};" for k, v in _theme.items() if k != "scheme")
    + f"color-scheme:{_theme['scheme']};"
    + "}</style>"
)
DARK_EXTRA = """
<style>
    [data-testid="stDataFrame"] { filter: invert(0.92) hue-rotate(180deg); }
    [data-testid="stImage"] img { opacity: 0.95; }
</style>
"""

BASE_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=IBM+Plex+Mono:wght@400;500&display=swap');

    .stApp, .stApp input, .stApp textarea, .stApp button, .stApp select {
        font-family: 'Plus Jakarta Sans', system-ui, sans-serif;
    }
    .stApp {
        background: linear-gradient(160deg, var(--bg1) 0%, var(--bg2) 70%);
        color: var(--text);
    }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stHeader"] { background: transparent; }
    [data-testid="stToolbar"], [data-testid="stToolbar"] * { color: var(--text); }
    .block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1320px; }

    /* Text colour in the main area follows the theme */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stCaptionContainer"] { color: var(--text); }
    [data-testid="stCaptionContainer"] { color: var(--muted); }
    h1, h2, h3, h4 { color: var(--text); }

    /* ---------- Sidebar (navy in both modes) ---------- */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, var(--side1) 0%, var(--side2) 100%);
        border-right: 1px solid rgba(255,255,255,0.08);
    }
    [data-testid="stSidebar"] * { color: #FFFFFF !important; }
    [data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 1rem; }

    .brand { display: flex; align-items: center; gap: 12px; padding: 4px 2px 18px 2px; }
    .brand-name { font-size: 1.4rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; }
    .brand-name .ai { color: #5FA0FF !important; }
    .brand-tag { font-size: 0.74rem; opacity: 0.8; margin-top: 3px; }

    [data-testid="stSidebar"] div[role="radiogroup"] { gap: 4px; }
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 11px 14px; border-radius: 10px; width: 100%;
        cursor: pointer; transition: background 0.15s ease;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: rgba(255,255,255,0.09); }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, #1D6BF3, #3B86FF);
        box-shadow: 0 6px 16px rgba(29,107,243,0.35);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label p { font-size: 0.97rem; font-weight: 600; }

    [data-testid="stSidebar"] [data-testid="stExpander"] {
        background: rgba(255,255,255,0.06);
        border: 1px solid rgba(255,255,255,0.14);
        border-radius: 10px;
    }

    .mode-box {
        background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.14);
        border-radius: 12px; padding: 4px 12px; margin-top: 6px;
    }
    .secure-card {
        background: rgba(255,255,255,0.07); border: 1px solid rgba(255,255,255,0.14);
        border-radius: 14px; padding: 16px 12px; text-align: center; margin-top: 14px;
    }
    .secure-card .big { font-size: 1.6rem; }
    .secure-card .t { font-size: 0.86rem; font-weight: 600; margin-top: 4px; }
    .secure-card .s { font-size: 0.74rem; opacity: 0.75; margin-top: 2px; }
    .side-note { font-size: 0.72rem; opacity: 0.7; line-height: 1.5; margin-top: 12px; }

    /* ---------- Page header ---------- */
    .page-head {
        display: flex; align-items: center; justify-content: space-between;
        gap: 16px; flex-wrap: wrap; margin-bottom: 20px;
    }
    .page-title { font-size: 1.7rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.15; color: var(--text); }
    .page-sub { font-size: 0.92rem; color: var(--muted); margin-top: 4px; }
    .head-meta { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; }
    .pill {
        display: inline-flex; align-items: center; gap: 8px;
        padding: 8px 14px; border-radius: 12px; font-size: 0.82rem; font-weight: 600;
        background: var(--card); border: 1px solid var(--line); color: var(--text);
        box-shadow: 0 2px 10px var(--shadow);
    }
    .pill.ok .dot { color: var(--green); }
    .pill.warn .dot { color: var(--amber); }
    .dot { width: 9px; height: 9px; border-radius: 50%; background: currentColor; }

    /* ---------- KPI cards ---------- */
    .kpi-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin-bottom: 22px; }
    @media (max-width: 1000px) { .kpi-row { grid-template-columns: repeat(2, 1fr); } }
    .kpi {
        display: flex; align-items: center; gap: 14px;
        padding: 16px 18px; border-radius: 16px;
        border: 1px solid var(--line); box-shadow: 0 4px 16px var(--shadow);
    }
    .kpi.k1 { background: var(--k1); } .kpi.k2 { background: var(--k2); }
    .kpi.k3 { background: var(--k3); } .kpi.k4 { background: var(--k4); }
    .kpi-icon {
        width: 54px; height: 54px; border-radius: 50%; flex-shrink: 0;
        display: flex; align-items: center; justify-content: center; font-size: 1.5rem;
    }
    .k1 .kpi-icon { background: var(--i1); } .k2 .kpi-icon { background: var(--i2); }
    .k3 .kpi-icon { background: var(--i3); } .k4 .kpi-icon { background: var(--i4); }
    .kpi-value { font-size: 1.75rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; color: var(--text); }
    .kpi-label { font-size: 0.84rem; color: var(--muted); font-weight: 500; margin-top: 2px; }
    .kpi-sub { font-size: 0.8rem; font-weight: 700; color: var(--green); margin-top: 3px; }

    /* ---------- Panels with blue header bars ---------- */
    [data-testid="stVerticalBlockBorderWrapper"]:has(.panel-head) {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 16px;
        overflow: hidden;
        box-shadow: 0 8px 26px var(--shadow);
    }
    .panel-head {
        margin: -1rem -1rem 0.2rem -1rem;
        padding: 13px 18px;
        background: linear-gradient(90deg, var(--head1) 0%, var(--head2) 100%);
        color: #FFFFFF;
        display: flex; align-items: center; justify-content: space-between; gap: 12px;
    }
    .ph-left { display: flex; align-items: center; gap: 10px; font-weight: 700; font-size: 1.02rem; }
    .ph-icon {
        width: 30px; height: 30px; border-radius: 50%;
        display: inline-flex; align-items: center; justify-content: center;
        background: rgba(255,255,255,0.95); font-size: 0.95rem;
    }
    .ph-icon.green { background: #22C07A; }
    .ph-right { font-size: 0.8rem; opacity: 0.92; }
    .ph-right.chip {
        background: #1FAE72; color: #FFFFFF; opacity: 1; font-weight: 600;
        padding: 4px 12px; border-radius: 999px;
    }
    .sub-head { font-weight: 700; font-size: 0.95rem; color: var(--text); display: flex; align-items: center; gap: 8px; }
    .sub-head .tick { color: var(--green); }

    /* ---------- Badges & notes ---------- */
    .badge { display: inline-block; padding: 3px 10px; border-radius: 6px; font-size: 0.8rem; font-weight: 700; }
    .badge.reviewed, .badge.sharp { background: var(--green-bg); color: var(--green); }
    .badge.ready { background: var(--blue-bg); color: var(--accent); }
    .badge.needs { background: var(--amber-bg); color: var(--amber); }
    .badge.soft { background: var(--red-bg); color: var(--red); }

    .record-meta {
        display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
        font-size: 0.84rem; color: var(--muted); margin: 2px 0 6px 0;
    }
    .record-meta strong { color: var(--text); }

    .note { border-radius: 10px; padding: 11px 15px; margin-bottom: 12px; font-size: 0.88rem; line-height: 1.5; }
    .note.warn { background: var(--amber-bg); border: 1px solid var(--amber); }
    .note.ok { background: var(--green-bg); border: 1px solid var(--green); font-weight: 600; }
    .note ul { margin: 4px 0 0 0; padding-left: 18px; }
    .note.warn, .note.warn li, .note.warn strong { color: var(--amber) !important; }
    .note.ok, .note.ok strong { color: var(--green) !important; }

    .empty {
        border: 1.5px dashed var(--line); border-radius: 12px; background: var(--soft);
        padding: 26px 20px; text-align: center; color: var(--muted); font-size: 0.9rem; line-height: 1.6;
    }
    .empty strong { display: block; color: var(--text); font-size: 1rem; margin-bottom: 4px; }

    /* ---------- Inputs ---------- */
    [data-testid="stWidgetLabel"] p { font-weight: 600; font-size: 0.86rem; }

    /* every layer of a text / number input gets the theme background */
    [data-testid="stTextInputRootElement"],
    [data-testid="stNumberInputContainer"],
    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stTextInput"] [data-baseweb="base-input"],
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stNumberInput"] [data-baseweb="base-input"] {
        background: var(--input) !important;
        background-color: var(--input) !important;
    }
    /* one visible border, on the outer wrapper only */
    [data-testid="stTextInputRootElement"],
    [data-testid="stNumberInputContainer"] {
        border: 1.5px solid var(--field) !important; border-radius: 10px !important;
    }
    [data-testid="stTextInput"] [data-baseweb="input"],
    [data-testid="stTextInput"] [data-baseweb="base-input"],
    [data-testid="stNumberInput"] [data-baseweb="input"],
    [data-testid="stNumberInput"] [data-baseweb="base-input"] { border-color: transparent !important; }
    [data-testid="stTextInputRootElement"]:focus-within,
    [data-testid="stNumberInputContainer"]:focus-within { border-color: var(--accent) !important; }

    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input {
        background: transparent !important;
        color: var(--text) !important;
        -webkit-text-fill-color: var(--text) !important;
        caret-color: var(--text);
        font-family: 'IBM Plex Mono', monospace; font-size: 0.92rem; font-weight: 500;
    }
    [data-testid="stTextInput"] input::placeholder { color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important; }
    [data-testid="stNumberInput"] button { background: var(--soft) !important; color: var(--text) !important; }
    [data-testid="stNumberInput"] button svg { fill: var(--text); }

    /* dropdowns in the main area */
    .stApp [data-baseweb="select"] > div,
    .stApp [data-baseweb="select"] > div > div {
        background: var(--input) !important; background-color: var(--input) !important;
    }
    .stApp [data-baseweb="select"] > div {
        border: 1.5px solid var(--field) !important; border-radius: 10px !important;
    }
    .stApp [data-baseweb="select"] * { color: var(--text) !important; -webkit-text-fill-color: var(--text) !important; }
    .stApp [data-baseweb="select"] svg { fill: var(--muted) !important; }
    .stApp [data-baseweb="select"] [data-baseweb="tag"],
    .stApp [data-baseweb="select"] [data-baseweb="tag"] * {
        background: var(--accent) !important; color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
    }

    /* dropdowns inside the navy sidebar stay translucent with white text */
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] > div,
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] > div > div {
        background: rgba(255,255,255,0.10) !important; background-color: rgba(255,255,255,0.10) !important;
    }
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] > div { border: 1px solid rgba(255,255,255,0.25) !important; }
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] * {
        color: #FFFFFF !important; -webkit-text-fill-color: #FFFFFF !important;
    }
    .stApp [data-testid="stSidebar"] [data-baseweb="select"] svg { fill: #FFFFFF !important; }

    [data-testid="stCheckbox"] p, [data-testid="stToggle"] p { color: var(--text); }
    [data-testid="stForm"] { background: transparent; }
    [data-baseweb="popover"] [data-baseweb="menu"],
    [data-baseweb="popover"] ul[role="listbox"] { background: var(--card) !important; }
    [data-baseweb="popover"] li { color: var(--text) !important; background: transparent !important; }
    [data-baseweb="popover"] li:hover { background: var(--blue-bg) !important; }
    [data-baseweb="tag"] { background: var(--accent) !important; }
    [data-baseweb="tag"] * { color: #FFFFFF !important; }

    [data-testid="stFileUploaderDropzone"] {
        background: var(--soft); border: 1.5px dashed var(--accent); border-radius: 12px;
    }
    [data-testid="stFileUploaderDropzone"] * { color: var(--muted); }
    [data-testid="stFileUploaderDropzone"] button {
        background: var(--accent); border: none; border-radius: 999px;
    }
    [data-testid="stFileUploaderDropzone"] button * { color: #FFFFFF !important; }
    [data-testid="stFileUploaderFile"] * { color: var(--text); }
    [data-testid="stImage"] img { border-radius: 10px; border: 1px solid var(--line); }

    /* ---------- Buttons ---------- */
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
        border-radius: 10px; font-weight: 700; background: var(--card);
        border: 1px solid var(--line); color: var(--text);
    }
    .stButton > button p, .stDownloadButton > button p { color: var(--text); }
    button[kind^="primary"] {
        background: linear-gradient(90deg, #1D6BF3, #3B86FF) !important;
        border: none !important; color: #FFFFFF !important;
        box-shadow: 0 6px 16px rgba(29,107,243,0.3);
    }
    button[kind^="primary"] * { color: #FFFFFF !important; }

    /* ---------- Tabs, metrics, code ---------- */
    .stTabs [data-baseweb="tab"] { font-weight: 700; }
    .stTabs [data-baseweb="tab"] p { color: var(--muted); }
    .stTabs [aria-selected="true"] p { color: var(--accent); }
    .stTabs [data-baseweb="tab-highlight"] { background-color: var(--accent); }
    .stTabs [data-baseweb="tab-border"] { background-color: var(--line); }
    [data-testid="stMetricValue"], [data-testid="stMetricLabel"] * { color: var(--text); }
    [data-testid="stCode"] pre, [data-testid="stCode"] code { background: var(--soft); color: var(--text); }
</style>
"""
st.markdown(THEME_VARS + BASE_CSS, unsafe_allow_html=True)
if st.session_state.dark_mode:
    st.markdown(DARK_EXTRA, unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Schema & Validation
# ---------------------------------------------------------------------------
GROQ_VISION_MODELS = [
    "meta-llama/llama-4-scout-17b-16e-instruct",
    "meta-llama/llama-4-maverick-17b-128e-instruct",
    "qwen/qwen3.8-27b",
]


class ChequeRecord(BaseModel):
    record_id: str
    file_name: str
    processed_at: str
    latency_sec: float = 0.0
    bank_name: str = ""
    cheque_number: str = ""
    cheque_date: str = ""
    payee_name: str = ""
    account_number: str = ""
    amount_figures: Optional[float] = None
    amount_words: str = ""
    micr_line: str = ""
    signature_presence: Literal["Present", "Absent", "Uncertain"] = "Uncertain"
    review_status: Literal["Needs review", "Ready for review", "Reviewed"] = "Needs review"
    validation_warnings: List[str] = Field(default_factory=list)
    confidence_note: str = ""
    image_info: dict = Field(default_factory=dict)


ONES = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
TENS = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
SCALES = {
    "hundred": 100,
    "thousand": 1_000,
    "lac": 100_000,
    "lakh": 100_000,
    "million": 1_000_000,
    "crore": 10_000_000,
}


def words_to_number_pk(text: str) -> Optional[float]:
    """Best-effort parser for English/Pakistani cheque amount words (e.g., lakh/thousand)."""
    if not text:
        return None
    cleaned = re.sub(r"\b(rupees|pkr|rs|only|and|pakistani)\b", " ", text.lower())
    tokens = re.findall(r"[a-z]+", cleaned)
    if not tokens:
        return None

    total = 0.0
    current = 0.0
    matched = False
    for tok in tokens:
        if tok in ONES:
            current += ONES[tok]
            matched = True
        elif tok in TENS:
            current += TENS[tok]
            matched = True
        elif tok == "hundred":
            current = (current if current > 0 else 1) * 100
            matched = True
        elif tok in ("thousand", "lac", "lakh", "million", "crore"):
            scale = SCALES[tok]
            current = (current if current > 0 else 1) * scale
            total += current
            current = 0.0
            matched = True
    total += current
    return total if matched and total > 0 else None


def validate_cheque_record(rec: ChequeRecord) -> List[str]:
    warnings: List[str] = []
    if not rec.bank_name.strip():
        warnings.append("Missing Bank Name.")
    if not rec.cheque_number.strip():
        warnings.append("Missing Cheque Number.")
    if not rec.payee_name.strip():
        warnings.append("Missing Payee Name.")
    if not rec.cheque_date.strip():
        warnings.append("Missing Cheque Date.")
    if rec.amount_figures is None or rec.amount_figures <= 0:
        warnings.append("Missing or invalid Amount in Figures (PKR).")
    if not rec.account_number.strip():
        warnings.append("Missing Account Number.")
    if rec.signature_presence != "Present":
        warnings.append(f"Signature status is '{rec.signature_presence}' — verify manually.")

    parsed_words = words_to_number_pk(rec.amount_words)
    if rec.amount_figures is not None and parsed_words is not None:
        if abs(rec.amount_figures - parsed_words) > 1.0:
            warnings.append(
                f"Amount mismatch: Figures show PKR {rec.amount_figures:,.2f}, "
                f"words suggest ~PKR {parsed_words:,.2f}."
            )
    return warnings


def mask_account(acc: str) -> str:
    acc = (acc or "").strip()
    if len(acc) <= 4:
        return acc
    return "•" * (len(acc) - 4) + acc[-4:]


def sanitize_csv_cell(val):
    """Prevent spreadsheet formula injection while preserving text."""
    if isinstance(val, str) and val.startswith(("=", "+", "-", "@", "\t", "\r")):
        return "'" + val
    return val


# ---------------------------------------------------------------------------
# API key — read from Streamlit secrets or the environment (no input box)
# ---------------------------------------------------------------------------
def get_groq_api_key() -> str:
    key = ""
    try:
        key = st.secrets.get("GROQ_API_KEY", "")
    except Exception:
        key = ""
    return (key or os.environ.get("GROQ_API_KEY", "")).strip()


# ---------------------------------------------------------------------------
# Image Preprocessing (OpenCV + Pillow)
# ---------------------------------------------------------------------------
def preprocess_cheque_image(file_bytes: bytes, enhance: bool = True):
    pil_img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    arr = np.array(pil_img)
    h, w, _ = arr.shape

    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    blur_score = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    if enhance:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced_gray = clahe.apply(gray)
        denoised = cv2.fastNlMeansDenoising(enhanced_gray, h=7)
        processed_rgb = cv2.cvtColor(denoised, cv2.COLOR_GRAY2RGB)
    else:
        processed_rgb = arr

    processed_pil = Image.fromarray(processed_rgb)
    info = {
        "width": w,
        "height": h,
        "sharpness_var": round(blur_score, 1),
        "quality_flag": "Sharp" if blur_score >= 120 else "Soft / Check Focus",
        "size_kb": round(len(file_bytes) / 1024, 1),
    }
    return pil_img, processed_pil, info


def pil_to_base64_jpeg(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return base64.b64encode(buf.getvalue()).decode("utf-8")


# ---------------------------------------------------------------------------
# Groq Vision Extraction
# ---------------------------------------------------------------------------
EXTRACTION_PROMPT = """You are Qlear AI, a banking document extraction specialist for Pakistani (NIFT) cheques.
Extract fields strictly from the cheque image. Never fabricate unreadable digits or invent MICR values.
Preserve leading zeros in cheque_number and account_number as strings.

Return ONLY valid JSON matching this schema:
{
  "bank_name": "string or empty",
  "cheque_number": "string preserving leading zeros",
  "cheque_date": "raw or normalized date string",
  "payee_name": "string preserving wording",
  "account_number": "string preserving leading zeros",
  "amount_figures": number or null,
  "amount_words": "string preserving wording",
  "micr_line": "visible MICR characters only, else empty",
  "signature_presence": "Present | Absent | Uncertain",
  "confidence_note": "brief note on legibility"
}
"""


def extract_with_groq(api_key: str, model: str, pil_img: Image.Image, file_name: str, record_id: str) -> ChequeRecord:
    t0 = time.perf_counter()
    client = Groq(api_key=api_key)
    b64 = pil_to_base64_jpeg(pil_img)

    resp = client.chat.completions.create(
        model=model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": EXTRACTION_PROMPT},
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                    },
                ],
            }
        ],
    )
    latency = round(time.perf_counter() - t0, 2)
    raw_content = resp.choices[0].message.content or "{}"

    try:
        data = json.loads(raw_content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", raw_content, re.DOTALL)
        data = json.loads(match.group(0)) if match else {}

    amt_fig = data.get("amount_figures")
    if isinstance(amt_fig, str):
        num_clean = re.sub(r"[^0-9.]", "", amt_fig)
        amt_fig = float(num_clean) if num_clean else None
    elif isinstance(amt_fig, (int, float)):
        amt_fig = float(amt_fig)
    else:
        amt_fig = None

    sig = data.get("signature_presence", "Uncertain")
    if sig not in ("Present", "Absent", "Uncertain"):
        sig = "Uncertain"

    rec = ChequeRecord(
        record_id=record_id,
        file_name=file_name,
        processed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        latency_sec=latency,
        bank_name=str(data.get("bank_name") or ""),
        cheque_number=str(data.get("cheque_number") or ""),
        cheque_date=str(data.get("cheque_date") or ""),
        payee_name=str(data.get("payee_name") or ""),
        account_number=str(data.get("account_number") or ""),
        amount_figures=amt_fig,
        amount_words=str(data.get("amount_words") or ""),
        micr_line=str(data.get("micr_line") or ""),
        signature_presence=sig,
        confidence_note=str(data.get("confidence_note") or ""),
    )
    rec.validation_warnings = validate_cheque_record(rec)
    rec.review_status = "Needs review" if rec.validation_warnings else "Ready for review"
    return rec


# ---------------------------------------------------------------------------
# Export Helpers
# ---------------------------------------------------------------------------
def build_dataframe(records: List[ChequeRecord], mask_accounts: bool = True) -> pd.DataFrame:
    rows = []
    for r in records:
        rows.append({
            "Record ID": r.record_id,
            "File Name": r.file_name,
            "Bank Name": r.bank_name,
            "Cheque No.": r.cheque_number,
            "Date": r.cheque_date,
            "Payee Name": r.payee_name,
            "Account No.": mask_account(r.account_number) if mask_accounts else r.account_number,
            "Amount (PKR)": r.amount_figures if r.amount_figures is not None else "",
            "Amount in Words": r.amount_words,
            "MICR Line": r.micr_line,
            "Signature": r.signature_presence,
            "Review Status": r.review_status,
            "Warnings": " | ".join(r.validation_warnings),
            "Latency (s)": r.latency_sec,
            "Processed At": r.processed_at,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        for col in df.select_dtypes(include="object").columns:
            df[col] = df[col].map(sanitize_csv_cell)
    return df


def to_xlsx_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        df.to_excel(writer, index=False, sheet_name="Qlear_AI_Cheques")
        ws = writer.sheets["Qlear_AI_Cheques"]
        for col_idx, col_name in enumerate(df.columns, start=1):
            if col_name in ("Cheque No.", "Account No.", "MICR Line"):
                for row_idx in range(2, len(df) + 2):
                    cell = ws.cell(row=row_idx, column=col_idx)
                    cell.number_format = "@"
    return buf.getvalue()


# ---------------------------------------------------------------------------
# UI helpers
# ---------------------------------------------------------------------------
STATUS_CLASS = {"Reviewed": "reviewed", "Ready for review": "ready", "Needs review": "needs"}
NAV_ITEMS = ["Dashboard", "Scanner & Review", "Records & Export", "Settings", "Help"]
NAV_ICONS = {
    "Dashboard": "🏠",
    "Scanner & Review": "🔍",
    "Records & Export": "📁",
    "Settings": "⚙️",
    "Help": "❓",
}


def status_badge(status: str) -> str:
    return f'<span class="badge {STATUS_CLASS.get(status, "needs")}">{status}</span>'


def panel_head(title: str, icon: str = "☁️", right: str = "", chip: bool = False, green_icon: bool = False) -> None:
    icon_cls = "ph-icon green" if green_icon else "ph-icon"
    right_cls = "ph-right chip" if chip else "ph-right"
    right_html = f'<span class="{right_cls}">{right}</span>' if right else ""
    st.markdown(
        f'<div class="panel-head"><div class="ph-left"><span class="{icon_cls}">{icon}</span>{title}</div>{right_html}</div>',
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Session State
# ---------------------------------------------------------------------------
if "records" not in st.session_state:
    st.session_state.records: List[ChequeRecord] = []
if "active_record_idx" not in st.session_state:
    st.session_state.active_record_idx = 0
if "exports_count" not in st.session_state:
    st.session_state.exports_count = 0
if "last_latency" not in st.session_state:
    st.session_state.last_latency = 0.0
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

flash_msg = st.session_state.pop("flash", None)
if flash_msg:
    st.toast(flash_msg, icon="✅")

groq_api_key = get_groq_api_key()

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        """
        <div class="brand">
            <svg width="42" height="42" viewBox="0 0 42 42" fill="none" xmlns="http://www.w3.org/2000/svg">
                <rect x="3" y="5" width="30" height="32" rx="6" fill="#FFFFFF"/>
                <rect x="9" y="12" width="14" height="3" rx="1.5" fill="#1D6BF3"/>
                <rect x="9" y="19" width="18" height="3" rx="1.5" fill="#9DB8EC"/>
                <rect x="9" y="26" width="10" height="3" rx="1.5" fill="#9DB8EC"/>
                <circle cx="31" cy="29" r="9" fill="#1D6BF3" stroke="#0A1F4D" stroke-width="2"/>
                <path d="M26.8 29.2l3 3 5-5.6" stroke="#FFFFFF" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/>
            </svg>
            <div>
                <div class="brand-name">Qlear <span class="ai">AI</span></div>
                <div class="brand-tag">Read • Extract • Export</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_page = st.radio(
        "Navigation",
        NAV_ITEMS,
        format_func=lambda x: f"{NAV_ICONS[x]}  {x}",
        label_visibility="collapsed",
    )

    st.write("")
    st.toggle("🌙  Night mode", key="dark_mode", help="Switch between day and night appearance.")

    with st.expander("Processing options"):
        selected_model = st.selectbox("Vision model", GROQ_VISION_MODELS, index=0)
        enhance_img = st.toggle("Enhance image before reading", value=True,
                                help="Applies OpenCV contrast and noise cleanup.")
        mask_acc_toggle = st.toggle("Mask account numbers in tables and exports", value=True)

    st.markdown(
        """
        <div class="secure-card">
            <div class="big">🛡️</div>
            <div class="t">Secure • Accurate • Fast</div>
            <div class="s">Powered by AI</div>
        </div>
        <div class="side-note">Team 58, Cohort 12. Review prototype, not an official NIFT clearing service.</div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------
PAGE_TITLES = {
    "Dashboard": ("👋 Welcome to Qlear AI", "Upload a cheque image and get instant, accurate results"),
    "Scanner & Review": ("Scanner & Review", "Read cheque images and confirm each field against the original"),
    "Records & Export": ("Records & Export", "Filter this session's cheques and download them"),
    "Settings": ("Settings", "How this workspace handles your data"),
    "Help": ("About Qlear AI", "What this prototype does and what it does not"),
}
title, subtitle = PAGE_TITLES[nav_page]
now_str = datetime.now().strftime("%b %d, %Y, %I:%M %p")
if groq_api_key:
    status_html = '<span class="pill ok"><span class="dot"></span>Online</span>'
else:
    status_html = '<span class="pill warn"><span class="dot"></span>Groq key not configured</span>'

st.markdown(
    f"""
    <div class="page-head">
        <div>
            <div class="page-title">{title}</div>
            <div class="page-sub">{subtitle}</div>
        </div>
        <div class="head-meta">
            {status_html}
            <span class="pill">🗓️ {now_str}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# KPI cards (dashboard only)
# ---------------------------------------------------------------------------
total_processed = len(st.session_state.records)
reviewed_count = sum(1 for r in st.session_state.records if r.review_status == "Reviewed")
accuracy_pct = f"{(reviewed_count / total_processed * 100):.1f}%" if total_processed else "—"
avg_latency = (
    f"{sum(r.latency_sec for r in st.session_state.records) / total_processed:.1f}s"
    if total_processed
    else "—"
)

if nav_page == "Dashboard":
    st.markdown(
        f"""
        <div class="kpi-row">
            <div class="kpi k1">
                <div class="kpi-icon">📄</div>
                <div>
                    <div class="kpi-value">{total_processed}</div>
                    <div class="kpi-label">Total cheques processed</div>
                    <div class="kpi-sub">{reviewed_count} reviewed</div>
                </div>
            </div>
            <div class="kpi k2">
                <div class="kpi-icon">✅</div>
                <div>
                    <div class="kpi-value">{accuracy_pct}</div>
                    <div class="kpi-label">Confirmation rate</div>
                    <div class="kpi-sub">Human-verified records</div>
                </div>
            </div>
            <div class="kpi k3">
                <div class="kpi-icon">⏱️</div>
                <div>
                    <div class="kpi-value">{avg_latency}</div>
                    <div class="kpi-label">Avg. processing time</div>
                    <div class="kpi-sub">Per cheque</div>
                </div>
            </div>
            <div class="kpi k4">
                <div class="kpi-icon">📥</div>
                <div>
                    <div class="kpi-value">{st.session_state.exports_count}</div>
                    <div class="kpi-label">Reports exported</div>
                    <div class="kpi-sub">CSV and XLSX</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
if nav_page in ("Dashboard", "Scanner & Review"):
    col_left, col_right = st.columns([1.0, 1.05], gap="large")

    # ---------------- Left: upload & preview ----------------
    with col_left:
        with st.container(border=True):
            panel_head("Upload Cheque", "☁️", "Supports: JPG, PNG, WEBP")

            batch_mode = st.toggle("Upload several cheques at once", value=False)
            uploaded_files = st.file_uploader(
                "Cheque image",
                type=["jpg", "jpeg", "png", "webp"],
                accept_multiple_files=batch_mode,
                label_visibility="collapsed",
                key=f"uploader_{st.session_state.uploader_key}_{int(batch_mode)}",
            )

            current_pil = None
            current_proc = None
            current_info = None

            if uploaded_files:
                files_list = uploaded_files if isinstance(uploaded_files, list) else [uploaded_files]
                primary_file = files_list[0]
                raw_bytes = primary_file.getvalue()
                current_pil, current_proc, current_info = preprocess_cheque_image(raw_bytes, enhance=enhance_img)

                quality_cls = "sharp" if current_info["quality_flag"] == "Sharp" else "soft"
                extra = f" +{len(files_list) - 1} more queued" if len(files_list) > 1 else ""
                st.markdown(
                    '<div class="sub-head"><span class="tick">●</span> Cheque preview</div>',
                    unsafe_allow_html=True,
                )
                st.markdown(
                    f'<div class="record-meta"><strong>{primary_file.name}</strong>'
                    f'<span class="badge {quality_cls}">{current_info["quality_flag"]}</span>'
                    f'<span>{current_info["width"]}×{current_info["height"]} px, {current_info["size_kb"]} KB{extra}</span></div>',
                    unsafe_allow_html=True,
                )
                st.image(current_proc if enhance_img else current_pil, use_container_width=True)

                b1, b2 = st.columns([1, 2])
                with b1:
                    clear_clicked = st.button("🗑️ Clear", use_container_width=True)
                with b2:
                    n = len(files_list)
                    process_clicked = st.button(
                        "▶ Process Cheque" if n == 1 else f"▶ Process {n} Cheques",
                        type="primary",
                        use_container_width=True,
                    )

                if clear_clicked:
                    st.session_state.uploader_key += 1
                    st.rerun()

                if process_clicked:
                    if not groq_api_key:
                        st.error(
                            "Groq API key is not configured. Add GROQ_API_KEY to "
                            ".streamlit/secrets.toml or set it as an environment variable, then restart the app."
                        )
                    else:
                        with st.spinner("Reading cheque fields with Groq Vision..."):
                            for f in files_list:
                                try:
                                    f_bytes = f.getvalue()
                                    orig_img, proc_img, f_info = preprocess_cheque_image(f_bytes, enhance=enhance_img)
                                    rec_id = f"CHK-{len(st.session_state.records) + 1:04d}"
                                    rec = extract_with_groq(
                                        api_key=groq_api_key,
                                        model=selected_model,
                                        pil_img=proc_img if enhance_img else orig_img,
                                        file_name=f.name,
                                        record_id=rec_id,
                                    )
                                    rec.image_info = f_info
                                    st.session_state.records.append(rec)
                                    st.session_state.active_record_idx = len(st.session_state.records) - 1
                                    st.session_state.last_latency = rec.latency_sec
                                except Exception as exc:
                                    st.error(f"Could not read {f.name}: {exc}")
                        st.rerun()
            else:
                st.markdown(
                    '<div class="empty"><strong>No cheque selected</strong>'
                    "Drop a cheque photo or scan above. You'll see a preview and a focus check before reading it.</div>",
                    unsafe_allow_html=True,
                )

    # ---------------- Right: extracted details ----------------
    with col_right:
        with st.container(border=True):
            if st.session_state.records:
                active = st.session_state.records[
                    min(st.session_state.active_record_idx, len(st.session_state.records) - 1)
                ]
                panel_head("Extracted Cheque Details", "✓", active.review_status, chip=True, green_icon=True)
            else:
                panel_head("Extracted Cheque Details", "✓", "Waiting for a cheque", green_icon=True)

            if st.session_state.records:
                rec_options = [f"{r.record_id} — {r.file_name} ({r.review_status})" for r in st.session_state.records]
                selected_idx = st.selectbox(
                    "Record",
                    options=range(len(rec_options)),
                    index=min(st.session_state.active_record_idx, len(rec_options) - 1),
                    format_func=lambda i: rec_options[i],
                )
                st.session_state.active_record_idx = selected_idx
                rec = st.session_state.records[selected_idx]

                tab_details, tab_info, tab_export = st.tabs(["📋 Details", "🖼️ Image Info", "📤 Export Options"])

                with tab_details:
                    if rec.validation_warnings:
                        items = "".join(f"<li>{w}</li>" for w in rec.validation_warnings)
                        count = len(rec.validation_warnings)
                        st.markdown(
                            f'<div class="note warn"><strong>{count} thing{"s" if count != 1 else ""} to check</strong><ul>{items}</ul></div>',
                            unsafe_allow_html=True,
                        )

                    with st.form(key=f"review_form_{rec.record_id}", border=False):
                        bank_name = st.text_input("Bank name", value=rec.bank_name)
                        c_no, c_dt = st.columns(2)
                        with c_no:
                            cheque_number = st.text_input("Cheque no.", value=rec.cheque_number)
                        with c_dt:
                            cheque_date = st.text_input("Date", value=rec.cheque_date)

                        payee_name = st.text_input("Payee name", value=rec.payee_name)
                        account_number = st.text_input("Account no.", value=rec.account_number)

                        a_fig, a_wrd = st.columns([1, 1.4])
                        with a_fig:
                            amount_figures = st.number_input(
                                "Amount (PKR)",
                                min_value=0.0,
                                value=float(rec.amount_figures or 0.0),
                                step=100.0,
                            )
                        with a_wrd:
                            amount_words = st.text_input("Amount in words", value=rec.amount_words)

                        micr_line = st.text_input("MICR line", value=rec.micr_line)
                        sig_options = ["Present", "Absent", "Uncertain"]
                        signature_presence = st.selectbox(
                            "Signature",
                            options=sig_options,
                            index=sig_options.index(rec.signature_presence),
                        )
                        confirm_chk = st.checkbox(
                            "I checked these fields against the cheque image",
                            value=(rec.review_status == "Reviewed"),
                        )

                        saved = st.form_submit_button("💾 Save & Confirm Record", type="primary", use_container_width=True)
                        if saved:
                            rec.bank_name = bank_name
                            rec.cheque_number = cheque_number
                            rec.cheque_date = cheque_date
                            rec.payee_name = payee_name
                            rec.account_number = account_number
                            rec.amount_figures = amount_figures if amount_figures > 0 else None
                            rec.amount_words = amount_words
                            rec.micr_line = micr_line
                            rec.signature_presence = signature_presence
                            rec.validation_warnings = validate_cheque_record(rec)
                            if confirm_chk:
                                rec.review_status = "Reviewed"
                            elif rec.validation_warnings:
                                rec.review_status = "Needs review"
                            else:
                                rec.review_status = "Ready for review"
                            st.session_state.flash = f"{rec.record_id} saved ({rec.review_status})."
                            st.rerun()

                    st.markdown(
                        f'<div class="note ok">✓ Cheque data extracted in {rec.latency_sec} seconds. Status: {rec.review_status}</div>',
                        unsafe_allow_html=True,
                    )

                with tab_info:
                    if rec.image_info:
                        i1, i2 = st.columns(2)
                        i1.metric("Dimensions", f'{rec.image_info["width"]}×{rec.image_info["height"]} px')
                        i2.metric("File size", f'{rec.image_info["size_kb"]} KB')
                        i3, i4 = st.columns(2)
                        i3.metric("Focus", rec.image_info["quality_flag"])
                        i4.metric("Sharpness score", rec.image_info["sharpness_var"])
                    if rec.confidence_note:
                        st.markdown("**Model note**")
                        st.write(rec.confidence_note)
                    st.markdown("**Account number (masked)**")
                    st.code(mask_account(rec.account_number) or "—", language=None)

                with tab_export:
                    df_single = build_dataframe([rec], mask_accounts=mask_acc_toggle)
                    st.caption("Download this record only. Use Records & Export for the full list.")
                    c1, c2 = st.columns(2)
                    with c1:
                        if st.download_button(
                            "⬇️ Download CSV",
                            data=df_single.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"{rec.record_id}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        ):
                            st.session_state.exports_count += 1
                    with c2:
                        if st.download_button(
                            "⬇️ Download XLSX",
                            data=to_xlsx_bytes(df_single),
                            file_name=f"{rec.record_id}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True,
                        ):
                            st.session_state.exports_count += 1
            else:
                st.markdown(
                    '<div class="empty"><strong>Nothing to review yet</strong>'
                    "Upload a cheque and choose <em>Process Cheque</em>. Extracted fields appear here for you to check.</div>",
                    unsafe_allow_html=True,
                )

    # ---------------- Dashboard: recent records ----------------
    if nav_page == "Dashboard" and st.session_state.records:
        st.write("")
        with st.container(border=True):
            panel_head("Recent Records", "🕘", "Latest five")
            recent = build_dataframe(st.session_state.records[-5:][::-1], mask_accounts=mask_acc_toggle)
            st.dataframe(
                recent[["Record ID", "Payee Name", "Amount (PKR)", "Review Status"]],
                use_container_width=True,
                hide_index=True,
            )

elif nav_page == "Records & Export":
    if st.session_state.records:
        all_statuses = ["Needs review", "Ready for review", "Reviewed"]
        with st.container(border=True):
            panel_head("Records", "📁", f"{len(st.session_state.records)} in this session")
            status_filter = st.multiselect("Show status", all_statuses, default=all_statuses)
            filtered = [r for r in st.session_state.records if r.review_status in status_filter]
            df_all = build_dataframe(filtered, mask_accounts=mask_acc_toggle)
            st.dataframe(df_all, use_container_width=True, hide_index=True)

            c1, c2, _ = st.columns([1, 1, 2])
            with c1:
                st.download_button(
                    "⬇️ Download CSV",
                    data=df_all.to_csv(index=False).encode("utf-8-sig"),
                    file_name="qlear_ai_records.csv",
                    mime="text/csv",
                    use_container_width=True,
                    disabled=df_all.empty,
                )
            with c2:
                st.download_button(
                    "⬇️ Download XLSX",
                    data=to_xlsx_bytes(df_all),
                    file_name="qlear_ai_records.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    use_container_width=True,
                    disabled=df_all.empty,
                )
    else:
        st.markdown(
            '<div class="empty"><strong>No records yet</strong>'
            "Read a cheque in Scanner &amp; Review and it will be listed here.</div>",
            unsafe_allow_html=True,
        )

elif nav_page == "Settings":
    with st.container(border=True):
        panel_head("Workspace & Security", "⚙️")
        st.markdown(
            """
            - **Provider:** Groq Cloud Vision API (JSON mode)
            - **API key:** Read from `GROQ_API_KEY` in `.streamlit/secrets.toml` or the environment. It is never shown in the app.
            - **Leading zeros:** Kept in CSV (`utf-8-sig`) and XLSX (text format)
            - **Formula injection guard:** On for all exported text cells
            """
        )
        st.write("")
        if st.button("🗑️ Clear session records"):
            st.session_state.records = []
            st.session_state.active_record_idx = 0
            st.session_state.flash = "Session records cleared."
            st.rerun()

else:
    with st.container(border=True):
        panel_head("About Qlear AI", "❓")
        st.markdown(
            """
            **Qlear AI** is a prototype for the **AI-Powered NIFT Cheque Reader** PRD (Team 58, Pak Angels Cohort 12).

            **What it does**
            - Cleans up the cheque image
            - Reads fields with Groq vision
            - Runs checks on amounts and missing fields
            - Lets a person confirm each record
            - Exports to CSV and XLSX

            **What it does not do:** clear cheques, verify MICR magnetic ink, or authenticate signatures.
            """
        )


