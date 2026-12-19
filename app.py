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
# Styling
# Palette: ink #172033 · paper #F3F4F0 · cheque green #1D6F4A · stamp amber #9A5B0B
# Type: IBM Plex Sans for interface text, IBM Plex Mono for cheque numbers
# ---------------------------------------------------------------------------
CUSTOM_CSS = """
<style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    :root {
        --ink: #172033;
        --paper: #F3F4F0;
        --card: #FFFFFF;
        --line: #DCDFD6;
        --muted: #5F6B7A;
        --green: #1D6F4A;
        --green-bg: #E4F2EA;
        --amber: #8A5008;
        --amber-bg: #FBF0DC;
        --red: #A63128;
        --red-bg: #FBE7E4;
        --blue: #214E8F;
        --blue-bg: #E6EEF9;
    }

    .stApp, .stApp input, .stApp textarea, .stApp button, .stApp select {
        font-family: 'IBM Plex Sans', system-ui, sans-serif;
    }
    .stApp { background: var(--paper); color: var(--ink); }

    /* Hide default Streamlit chrome, keep the sidebar toggle */
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stHeader"] { background: transparent; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1280px; }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] {
        background: #FFFFFF;
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] .block-container,
    [data-testid="stSidebarUserContent"] { padding-top: 1.2rem; }

    .brand { padding: 4px 4px 18px 4px; }
    .brand-name {
        font-size: 1.45rem; font-weight: 700; letter-spacing: -0.02em; color: var(--ink);
    }
    .brand-tag { font-size: 0.84rem; color: var(--muted); margin-top: 2px; }

    [data-testid="stSidebar"] div[role="radiogroup"] { gap: 2px; }
    [data-testid="stSidebar"] div[role="radiogroup"] label {
        padding: 9px 12px;
        border-radius: 8px;
        width: 100%;
        cursor: pointer;
        transition: background 0.15s ease;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label > div:first-child { display: none; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:hover { background: #F1F3EE; }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {
        background: var(--ink);
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) * {
        color: #FFFFFF !important;
        font-weight: 600;
    }
    [data-testid="stSidebar"] div[role="radiogroup"] label p { font-size: 0.95rem; }

    .side-note { font-size: 0.78rem; color: var(--muted); line-height: 1.5; }

    /* ---------- Page header ---------- */
    .page-head {
        display: flex; align-items: flex-end; justify-content: space-between;
        gap: 16px; flex-wrap: wrap; margin-bottom: 20px;
    }
    .page-title { font-size: 1.75rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.15; }
    .page-sub { font-size: 0.95rem; color: var(--muted); margin-top: 4px; }
    .head-meta { display: flex; gap: 8px; align-items: center; flex-wrap: wrap; }

    .pill {
        display: inline-flex; align-items: center; gap: 7px;
        padding: 5px 11px; border-radius: 999px;
        font-size: 0.8rem; font-weight: 500;
        border: 1px solid var(--line); background: #FFFFFF; color: var(--muted);
    }
    .pill.ok { background: var(--green-bg); color: var(--green); border-color: #BFDECC; }
    .pill.warn { background: var(--amber-bg); color: var(--amber); border-color: #EBD3A4; }
    .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; }

    /* ---------- Stat strip ---------- */
    .stat-strip {
        display: grid; grid-template-columns: repeat(4, 1fr);
        background: var(--card); border: 1px solid var(--line); border-radius: 10px;
        margin-bottom: 22px;
    }
    .stat { padding: 16px 20px; border-right: 1px solid var(--line); }
    .stat:last-child { border-right: none; }
    .stat-value {
        font-family: 'IBM Plex Mono', monospace; font-size: 1.65rem; font-weight: 500;
        letter-spacing: -0.02em; line-height: 1.1;
    }
    .stat-label { font-size: 0.86rem; font-weight: 600; margin-top: 6px; }
    .stat-sub { font-size: 0.8rem; color: var(--muted); margin-top: 1px; }
    @media (max-width: 900px) {
        .stat-strip { grid-template-columns: repeat(2, 1fr); }
        .stat:nth-child(2) { border-right: none; }
        .stat:nth-child(-n+2) { border-bottom: 1px solid var(--line); }
    }

    /* ---------- Panels (real Streamlit bordered containers) ---------- */
    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .panel-title) {
        background: var(--card);
        border: 1px solid var(--line);
        border-radius: 10px;
        padding: 6px 8px 10px 8px;
    }
    .panel-title {
        display: flex; justify-content: space-between; align-items: baseline;
        font-size: 1.05rem; font-weight: 600; margin-bottom: 4px;
    }
    .panel-title span { font-size: 0.8rem; font-weight: 400; color: var(--muted); }

    /* ---------- Badges & notes ---------- */
    .badge {
        display: inline-block; padding: 3px 10px; border-radius: 6px;
        font-size: 0.8rem; font-weight: 600;
    }
    .badge.reviewed { background: var(--green-bg); color: var(--green); }
    .badge.ready { background: var(--blue-bg); color: var(--blue); }
    .badge.needs { background: var(--amber-bg); color: var(--amber); }
    .badge.sharp { background: var(--green-bg); color: var(--green); }
    .badge.soft { background: var(--red-bg); color: var(--red); }

    .record-meta {
        display: flex; align-items: center; gap: 10px; flex-wrap: wrap;
        font-size: 0.84rem; color: var(--muted); margin: 6px 0 10px 0;
    }

    .note {
        border-radius: 8px; padding: 10px 14px; margin-bottom: 12px;
        font-size: 0.88rem; line-height: 1.5;
    }
    .note.warn { background: var(--amber-bg); color: var(--amber); border-left: 3px solid #D9A441; }
    .note.ok { background: var(--green-bg); color: var(--green); border-left: 3px solid var(--green); }
    .note ul { margin: 4px 0 0 0; padding-left: 18px; }
    .note strong { font-weight: 600; }

    /* ---------- Inputs ---------- */
    .stTextInput input, .stNumberInput input {
        border-radius: 8px;
        font-family: 'IBM Plex Mono', monospace;
        font-size: 0.92rem;
    }
    .stTextInput label p, .stNumberInput label p, .stSelectbox label p {
        font-size: 0.84rem; font-weight: 600; color: var(--ink);
    }
    [data-testid="stFileUploaderDropzone"] {
        background: #FAFBF8;
        border: 1.5px dashed #AEB5A5;
        border-radius: 10px;
    }

    /* ---------- Buttons ---------- */
    .stButton > button, .stDownloadButton > button, [data-testid="stFormSubmitButton"] > button {
        border-radius: 8px; font-weight: 600; border: 1px solid var(--line);
    }
    button[kind^="primary"] {
        background: var(--green) !important;
        border-color: var(--green) !important;
        color: #FFFFFF !important;
    }
    button[kind^="primary"]:hover { background: #17593B !important; border-color: #17593B !important; }

    /* ---------- Tabs ---------- */
    .stTabs [data-baseweb="tab"] { font-weight: 600; }
    .stTabs [aria-selected="true"] { color: var(--green); }
    .stTabs [data-baseweb="tab-highlight"] { background-color: var(--green); }

    /* ---------- Empty state ---------- */
    .empty {
        border: 1.5px dashed #C9CEC0; border-radius: 10px;
        padding: 28px 20px; text-align: center; color: var(--muted); font-size: 0.92rem;
        line-height: 1.6;
    }
    .empty strong { display: block; color: var(--ink); font-size: 1rem; margin-bottom: 4px; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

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


def status_badge(status: str) -> str:
    return f'<span class="badge {STATUS_CLASS.get(status, "needs")}">{status}</span>'


def panel_title(title: str, hint: str = "") -> None:
    hint_html = f"<span>{hint}</span>" if hint else ""
    st.markdown(f'<div class="panel-title">{title}{hint_html}</div>', unsafe_allow_html=True)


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
            <div class="brand-name">🏦 Qlear AI</div>
            <div class="brand-tag">Read, check and export NIFT cheques</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    nav_page = st.radio(
        "Navigation",
        ["Dashboard", "Scanner & Review", "Records & Export", "Settings", "Help"],
        label_visibility="collapsed",
    )

    st.write("")
    with st.expander("Processing options"):
        selected_model = st.selectbox("Vision model", GROQ_VISION_MODELS, index=0)
        enhance_img = st.toggle("Enhance image before reading", value=True,
                                help="Applies OpenCV contrast and noise cleanup.")
        mask_acc_toggle = st.toggle("Mask account numbers in tables and exports", value=True)

    st.write("")
    st.markdown(
        '<div class="side-note">Team 58, Cohort 12<br/>'
        "Review prototype. Not an official NIFT clearing service.</div>",
        unsafe_allow_html=True,
    )

# ---------------------------------------------------------------------------
# Page header
# ---------------------------------------------------------------------------
PAGE_TITLES = {
    "Dashboard": ("Dashboard", "Upload a cheque, check the extracted fields, then export."),
    "Scanner & Review": ("Scanner & Review", "Read cheque images and confirm each field against the original."),
    "Records & Export": ("Records & Export", "Filter this session's cheques and download them."),
    "Settings": ("Settings", "How this workspace handles your data."),
    "Help": ("About Qlear AI", "What this prototype does and what it does not."),
}
title, subtitle = PAGE_TITLES[nav_page]
now_str = datetime.now().strftime("%d %b %Y, %I:%M %p")
if groq_api_key:
    status_html = '<span class="pill ok"><span class="dot"></span>Groq connected</span>'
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
            <span class="pill">{now_str}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Stat strip (dashboard only)
# ---------------------------------------------------------------------------
total_processed = len(st.session_state.records)
reviewed_count = sum(1 for r in st.session_state.records if r.review_status == "Reviewed")
accuracy_pct = f"{(reviewed_count / total_processed * 100):.0f}%" if total_processed else "—"
avg_latency = (
    f"{sum(r.latency_sec for r in st.session_state.records) / total_processed:.1f}s"
    if total_processed
    else "—"
)

if nav_page == "Dashboard":
    st.markdown(
        f"""
        <div class="stat-strip">
            <div class="stat">
                <div class="stat-value">{total_processed}</div>
                <div class="stat-label">Cheques processed</div>
                <div class="stat-sub">This session</div>
            </div>
            <div class="stat">
                <div class="stat-value">{accuracy_pct}</div>
                <div class="stat-label">Confirmed by a person</div>
                <div class="stat-sub">{reviewed_count} of {total_processed} records</div>
            </div>
            <div class="stat">
                <div class="stat-value">{avg_latency}</div>
                <div class="stat-label">Average read time</div>
                <div class="stat-sub">Per cheque</div>
            </div>
            <div class="stat">
                <div class="stat-value">{st.session_state.exports_count}</div>
                <div class="stat-label">Single-record exports</div>
                <div class="stat-sub">CSV and XLSX</div>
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
            panel_title("Upload cheque", "JPG, PNG or WEBP")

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
                    f'<div class="record-meta"><strong style="color:var(--ink)">{primary_file.name}</strong>'
                    f'<span class="badge {quality_cls}">{current_info["quality_flag"]}</span>'
                    f'<span>{current_info["width"]}×{current_info["height"]} px, {current_info["size_kb"]} KB{extra}</span></div>',
                    unsafe_allow_html=True,
                )
                st.image(current_proc if enhance_img else current_pil, use_container_width=True)

                b1, b2 = st.columns([1, 2])
                with b1:
                    clear_clicked = st.button("Clear", use_container_width=True)
                with b2:
                    n = len(files_list)
                    process_clicked = st.button(
                        "Read cheque" if n == 1 else f"Read {n} cheques",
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
            panel_title("Extracted details", "Check each field against the image")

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

                st.markdown(
                    f'<div class="record-meta">{status_badge(rec.review_status)}'
                    f"<span>Read in {rec.latency_sec}s at {rec.processed_at}</span></div>",
                    unsafe_allow_html=True,
                )

                tab_details, tab_info, tab_export = st.tabs(["Details", "Image info", "Export"])

                with tab_details:
                    if rec.validation_warnings:
                        items = "".join(f"<li>{w}</li>" for w in rec.validation_warnings)
                        count = len(rec.validation_warnings)
                        st.markdown(
                            f'<div class="note warn"><strong>{count} thing{"s" if count != 1 else ""} to check</strong><ul>{items}</ul></div>',
                            unsafe_allow_html=True,
                        )
                    else:
                        st.markdown(
                            '<div class="note ok"><strong>All checks passed.</strong> Confirm the fields against the image to finish.</div>',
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

                        saved = st.form_submit_button("Save record", type="primary", use_container_width=True)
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

                with tab_info:
                    if rec.image_info:
                        i1, i2 = st.columns(2)
                        i1.metric("Size", f'{rec.image_info["width"]}×{rec.image_info["height"]} px')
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
                            "Download CSV",
                            data=df_single.to_csv(index=False).encode("utf-8-sig"),
                            file_name=f"{rec.record_id}.csv",
                            mime="text/csv",
                            use_container_width=True,
                        ):
                            st.session_state.exports_count += 1
                    with c2:
                        if st.download_button(
                            "Download XLSX",
                            data=to_xlsx_bytes(df_single),
                            file_name=f"{rec.record_id}.xlsx",
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True,
                        ):
                            st.session_state.exports_count += 1
            else:
                st.markdown(
                    '<div class="empty"><strong>Nothing to review yet</strong>'
                    "Upload a cheque and choose <em>Read cheque</em>. Extracted fields appear here for you to check.</div>",
                    unsafe_allow_html=True,
                )

    # ---------------- Dashboard: recent records ----------------
    if nav_page == "Dashboard" and st.session_state.records:
        st.write("")
        with st.container(border=True):
            panel_title("Recent records", "Latest five")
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
            panel_title("Records", f"{len(st.session_state.records)} in this session")
            status_filter = st.multiselect("Show status", all_statuses, default=all_statuses)
            filtered = [r for r in st.session_state.records if r.review_status in status_filter]
            df_all = build_dataframe(filtered, mask_accounts=mask_acc_toggle)
            st.dataframe(df_all, use_container_width=True, hide_index=True)

            c1, c2, _ = st.columns([1, 1, 2])
            with c1:
                st.download_button(
                    "Download CSV",
                    data=df_all.to_csv(index=False).encode("utf-8-sig"),
                    file_name="qlear_ai_records.csv",
                    mime="text/csv",
                    use_container_width=True,
                    disabled=df_all.empty,
                )
            with c2:
                st.download_button(
                    "Download XLSX",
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
        panel_title("Workspace and security")
        st.markdown(
            """
            - **Provider:** Groq Cloud Vision API (JSON mode)
            - **API key:** Read from `GROQ_API_KEY` in `.streamlit/secrets.toml` or the environment. It is never shown in the app.
            - **Leading zeros:** Kept in CSV (`utf-8-sig`) and XLSX (text format)
            - **Formula injection guard:** On for all exported text cells
            """
        )
        st.write("")
        if st.button("Clear session records"):
            st.session_state.records = []
            st.session_state.active_record_idx = 0
            st.session_state.flash = "Session records cleared."
            st.rerun()

else:
    with st.container(border=True):
        panel_title("About Qlear AI")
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
