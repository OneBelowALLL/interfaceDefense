from __future__ import annotations

from pathlib import Path
import logging
import math
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")
logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("sleeplens")

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "models"
ASSET_DIR = ROOT / "assets"
SHAP_DIR = ASSET_DIR / "shap"
SHAP_TABLE_DIR = ASSET_DIR / "shap_tables"
PERFORMANCE_DIR = ASSET_DIR / "performance"
METRICS_DIR = ASSET_DIR / "metrics"

MODEL_FILES = {
    "E1 Phone Only CatBoost": "E1_Phone_Only_CatBoost.joblib",
    "E1 Combined CatBoost": "E1_Combined_CV_Selected.joblib",
    "E2 Combined Random Forest": "E2_Combined_RandomForest.joblib",
    "E3 Combined + C2 CatBoost": "E3_Combined_C2_CatBoost.joblib",
}

SHAP_FILES = {
    "E1 Phone Only CatBoost": "E1_Phone_Only_CatBoost",
    "E1 Combined CatBoost": "E1_Combined_CV_Selected",
    "E2 Combined Random Forest": "E2_Combined_RandomForest",
    "E3 Combined + C2 CatBoost": "E3_Combined_C2_CatBoost",
}

NAV_ITEMS = ["Overview", "E1 Sleep", "E2 Short", "E3 Exhaustion", "SHAP", "Performance", "About"]

FEATURE_LABELS = {
    "A2": "University type",
    "A4": "Age group",
    "A5": "Gender",
    "A6": "Year / level of study",
    "A7": "Living arrangement",
    "A8": "Paid work alongside study",
    "A9": "Independent study hours",
    "A10": "Classes before 9 a.m.",
    "E1": "Academic workload pressure",
    "E2": "Caffeine after 6 p.m.",
    "B1": "Phone use before sleep",
    "B2": "Active phone use in final hour",
    "B3": "Phone use after midnight",
    "B4": "Phone use after intended sleep time",
    "B5": "Night-time phone checking",
    "B6_notifications": "Sleep-period notifications",
    "B7_primary_use": "Main bedtime phone-use reason",
    "B8": "Daily total screen time",
    "B9_bedtime_sin": "Usual bedtime · sine",
    "B9_bedtime_cos": "Usual bedtime · cosine",
    "B9_no_consistent_time": "No consistent bedtime",
    "C2_numeric": "Average sleep duration (C2)",
}

CATEGORY_FALLBACKS = {
    "A2": ["Private university", "Public university"],
    "A4": ["18 - 20", "21 - 23", "24 - 26", "27 or above"],
    "A5": ["Man", "Woman"],
    "A6": ["1st year", "2nd year", "3rd year", "4th year", "5th year or above", "Postgraduate"],
    "A7": ["Alone / other arrangement", "Shared rented accommodation / mess", "University hall / hostel", "With family"],
    "A8": ["No", "Yes, full-time", "Yes, part-time"],
    "A9": ["1 to less than 2 hours", "2 to less than 4 hours", "4 hours or more", "Less than 1 hour"],
    "A10": ["1-2 days per week", "3-4 days per week", "5 or more days per week", "Never"],
    "E1": ["A little", "High", "Moderate", "Very High"],
    "E2": ["1 - 2 nights a week", "3 - 4 nights a week", "5 - 7 nights a week", "Less than once a week", "Never"],
    "B6_notifications": ["It varies", "No", "Yes"],
    "B7_primary_use": ["Academic work / study", "I usually do not use a phone near bedtime", "Messaging / calls", "News / browsing", "Other", "Social media scrolling", "Videos / entertainment / gaming"],
}

# These are the exact observed training-set midpoint values recovered by inverse-transforming
# the saved pipeline's StandardScaler against the archived transformed training inputs.
B2_MIDPOINTS = [0.0, 8.0, 23.0, 38.0, 53.0]
B8_MIDPOINTS = [1.0, 3.0, 5.0, 7.0, 9.0]
# These are the observed B9 time midpoints in the research data. The 28 "No consistent time"
# responses are represented separately by B9_no_consistent_time = 1.
B9_OBSERVED_TIMES = {
    "12:30 AM": 30,
    "1:30 AM": 90,
    "9:30 PM": 1290,
    "10:30 PM": 1350,
    "11:30 PM": 1410,
}

st.set_page_config(
    page_title="SleepLens | Explainable Student Well-being Research",
    page_icon="🌙",
    layout="wide",
    initial_sidebar_state="collapsed",
)

if "sleep_lens_dark_mode" not in st.session_state:
    st.session_state["sleep_lens_dark_mode"] = False
if "sleep_lens_page" not in st.session_state:
    st.session_state["sleep_lens_page"] = "Overview"

DARK_MODE = bool(st.session_state["sleep_lens_dark_mode"])


def inject_theme_css(dark: bool) -> None:
    if dark:
        palette = {
            "bg": "#101A15", "surface": "#17241C", "surface2": "#203126", "surface3": "#293B2F",
            "text": "#F6F1E9", "muted": "#C4CDBF", "muted2": "#9EAD9D", "accent": "#B8CFB3",
            "accent_strong": "#C8DCC3", "pink": "#F0CAD6", "border": "#35483A", "button_text": "#17241C",
            "hero": "linear-gradient(125deg, #24342A 0%, #17241C 55%, #2B3830 100%)",
            "header": "rgba(16,26,21,.92)", "shadow": "0 16px 42px rgba(0,0,0,.24)",
            "warning_bg": "rgba(197,145,60,.10)", "warning_border": "rgba(224,174,92,.28)",
            "success_bg": "rgba(89,155,117,.14)", "success_border": "rgba(137,193,153,.30)",
        }
    else:
        palette = {
            "bg": "#FEFAF3", "surface": "#FFFEFC", "surface2": "#F6E2E9", "surface3": "#E8F0E5",
            "text": "#253329", "muted": "#5D6B60", "muted2": "#778579", "accent": "#84A282",
            "accent_strong": "#58765A", "pink": "#F6E2E9", "border": "#E7E4DA", "button_text": "#FFFFFF",
            "hero": "linear-gradient(125deg, #F6E2E9 0%, #FEFAF3 53%, #E8F0E5 100%)",
            "header": "rgba(254,250,243,.92)", "shadow": "0 16px 42px rgba(39,54,42,.08)",
            "warning_bg": "rgba(197,145,60,.09)", "warning_border": "rgba(174,132,64,.25)",
            "success_bg": "rgba(90,145,103,.10)", "success_border": "rgba(88,135,94,.24)",
        }

    css = f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@400;500;600;700;800&display=swap');
    :root {{
      color-scheme: {'dark' if dark else 'light'};
      --sl-bg:{palette['bg']}; --sl-surface:{palette['surface']}; --sl-surface-2:{palette['surface2']};
      --sl-surface-3:{palette['surface3']}; --sl-text:{palette['text']}; --sl-muted:{palette['muted']};
      --sl-muted-2:{palette['muted2']}; --sl-accent:{palette['accent']}; --sl-accent-strong:{palette['accent_strong']};
      --sl-pink:{palette['pink']}; --sl-border:{palette['border']}; --sl-button-text:{palette['button_text']};
      --sl-shadow:{palette['shadow']}; --sl-warning-bg:{palette['warning_bg']}; --sl-warning-border:{palette['warning_border']};
      --sl-success-bg:{palette['success_bg']}; --sl-success-border:{palette['success_border']};
      --primary-color:{palette['accent_strong']}; --background-color:{palette['bg']};
      --secondary-background-color:{palette['surface']}; --text-color:{palette['text']};
    }}
    html, body, [class*="css"] {{ font-family:'DM Sans',sans-serif; }}
    .stApp, [data-testid="stAppViewContainer"] {{ background:var(--sl-bg) !important; color:var(--sl-text) !important; }}
    [data-testid="stMain"] {{ background:transparent !important; }}
    .block-container {{ max-width:1420px; padding-top:1.25rem; padding-bottom:3.5rem; }}
    h1,h2,h3,h4 {{ font-family:'Manrope',sans-serif !important; color:var(--sl-text) !important; letter-spacing:-.035em; }}
    h1 {{ font-size:clamp(1.8rem,3vw,2.6rem) !important; font-weight:800 !important; }}
    h2 {{ font-weight:800 !important; }}
    p,li,label,span,div {{ color:inherit; }}
    [data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li {{ color:var(--sl-text); }}
    [data-testid="stCaptionContainer"] p, .small-muted {{ color:var(--sl-muted) !important; }}
    a {{ color:var(--sl-accent-strong) !important; }}
    header[data-testid="stHeader"] {{ display:none !important; }}
    div[data-testid="stToolbar"] {{ display:none !important; height:0 !important; }}
    div[data-testid="stDecoration"] {{ display:none !important; }}
    #MainMenu, footer {{ visibility:hidden !important; height:0 !important; }}
    [data-testid="stSidebar"] {{ background:var(--sl-surface) !important; border-right:1px solid var(--sl-border); }}
    [data-testid="stSidebar"] * {{ color:var(--sl-text) !important; }}
    .sleep-brand {{ display:flex; flex-direction:column; gap:1px; padding:.35rem 0 .2rem; }}
    .sleep-brand-main {{ font-family:'Manrope',sans-serif; font-size:1.35rem; font-weight:800; letter-spacing:-.05em; color:var(--sl-text); }}
    .sleep-brand-sub {{ color:var(--sl-muted); font-size:.61rem; font-weight:800; letter-spacing:.15em; text-transform:uppercase; }}
    .sleep-topline {{ height:1px; background:var(--sl-border); margin:.45rem 0 1.15rem; }}
    .topnav-caption {{ color:var(--sl-muted); font-size:.65rem; font-weight:800; letter-spacing:.12em; text-transform:uppercase; margin:.25rem 0 .35rem; }}
    div[data-testid="stSegmentedControl"] {{ background:transparent !important; }}
    div[data-testid="stSegmentedControl"] button {{ border-radius:999px !important; border:1px solid var(--sl-border) !important; background:var(--sl-surface) !important; color:var(--sl-muted) !important; font-size:.76rem !important; font-weight:700 !important; padding:.48rem .72rem !important; min-height:2.45rem; }}
    div[data-testid="stSegmentedControl"] button[aria-pressed="true"] {{ background:var(--sl-surface-2) !important; border-color:var(--sl-accent) !important; color:var(--sl-accent-strong) !important; box-shadow:0 4px 12px rgba(88,118,90,.08); }}
    div[data-testid="stToggle"] label {{ font-weight:700 !important; color:var(--sl-text) !important; }}
    div.stButton > button, div[data-testid="stFormSubmitButton"] > button {{ border-radius:999px !important; border:1px solid var(--sl-border) !important; background:var(--sl-surface) !important; color:var(--sl-text) !important; font-weight:700 !important; min-height:2.65rem; transition:all .18s ease; }}
    div.stButton > button:hover, div[data-testid="stFormSubmitButton"] > button:hover {{ border-color:var(--sl-accent) !important; transform:translateY(-1px); }}
    div.stButton > button[data-testid="stBaseButton-primary"], div[data-testid="stFormSubmitButton"] > button {{ background:var(--sl-accent-strong) !important; color:var(--sl-button-text) !important; border-color:var(--sl-accent-strong) !important; }}
    div[data-testid="stForm"] {{ background:var(--sl-surface) !important; border:1px solid var(--sl-border) !important; border-radius:22px !important; padding:1.25rem 1.35rem !important; box-shadow:var(--sl-shadow); }}
    input, textarea {{ border-radius:12px !important; }}
    [data-baseweb="select"] > div, [data-baseweb="input"] > div, [data-baseweb="textarea"] > div {{ background:var(--sl-surface) !important; border-color:var(--sl-border) !important; border-radius:12px !important; }}
    [data-baseweb="select"] *, [data-baseweb="input"] input, [data-baseweb="textarea"] textarea {{ color:var(--sl-text) !important; }}
    div[data-testid="stMetric"] {{ background:var(--sl-surface) !important; border:1px solid var(--sl-border) !important; border-radius:18px !important; padding:1rem 1.05rem !important; box-shadow:0 5px 18px rgba(39,54,42,.035); }}
    [data-testid="stMetricLabel"] p {{ color:var(--sl-muted) !important; font-size:.78rem !important; font-weight:700 !important; }}
    [data-testid="stMetricValue"] {{ color:var(--sl-accent-strong) !important; font-family:'Manrope',sans-serif !important; font-weight:800 !important; }}
    .hero {{ position:relative; overflow:hidden; border:1px solid var(--sl-border); border-radius:28px; padding:2rem 2.2rem; background:{palette['hero']}; box-shadow:var(--sl-shadow); margin-bottom:1.1rem; }}
    .hero:after {{ content:''; position:absolute; width:260px; height:260px; border-radius:50%; right:-90px; top:-120px; background:rgba(132,162,130,.10); pointer-events:none; }}
    .eyebrow,.section-kicker {{ color:var(--sl-accent-strong); font-size:.69rem; font-weight:800; letter-spacing:.15em; text-transform:uppercase; }}
    .hero-title {{ font-family:'Manrope',sans-serif; font-size:clamp(2rem,4vw,3.1rem); line-height:1.08; font-weight:800; letter-spacing:-.055em; margin:.55rem 0 .7rem; color:var(--sl-text); }}
    .hero-copy {{ color:var(--sl-muted); font-size:1rem; max-width:850px; line-height:1.7; }}
    .metric-card,.soft-card,.info-card {{ background:var(--sl-surface); border:1px solid var(--sl-border); border-radius:21px; padding:1.15rem 1.25rem; box-shadow:0 5px 18px rgba(39,54,42,.035); height:100%; }}
    .metric-card {{ min-height:112px; }}
    .metric-label {{ color:var(--sl-muted); font-size:.72rem; font-weight:800; letter-spacing:.07em; }}
    .metric-value {{ color:var(--sl-accent-strong); font-family:'Manrope',sans-serif; font-size:1.85rem; font-weight:800; margin-top:.22rem; letter-spacing:-.04em; }}
    .metric-note {{ color:var(--sl-muted); font-size:.73rem; margin-top:.2rem; line-height:1.45; }}
    .soft-card {{ min-height:165px; }}
    .soft-card h3 {{ font-family:'Manrope',sans-serif; font-size:1.18rem; margin:.55rem 0 .35rem; }}
    .soft-card p {{ color:var(--sl-muted); font-size:.86rem; line-height:1.55; }}
    .card-icon {{ display:inline-flex; align-items:center; justify-content:center; width:36px; height:36px; border-radius:12px; background:var(--sl-surface-2); color:var(--sl-accent-strong); font-size:1rem; }}
    .small-muted {{ color:var(--sl-muted) !important; font-size:.86rem; line-height:1.6; }}
    .success-panel {{ background:var(--sl-success-bg); border:1px solid var(--sl-success-border); border-radius:17px; padding:1rem 1.15rem; color:var(--sl-text); }}
    .warning-panel {{ background:var(--sl-warning-bg); border:1px solid var(--sl-warning-border); border-radius:17px; padding:1rem 1.15rem; color:var(--sl-text); }}
    .notice {{ background:var(--sl-surface-2); border:1px solid var(--sl-border); border-radius:17px; padding:1rem 1.15rem; color:var(--sl-muted); }}
    .research-bar {{ background:var(--sl-surface-3); border-radius:999px; height:10px; overflow:hidden; }}
    .research-bar > span {{ display:block; height:100%; border-radius:999px; background:var(--sl-accent-strong); }}
    .section-gap {{ margin-top:1.5rem; }}
    .plot-card {{ background:var(--sl-surface); border:1px solid var(--sl-border); border-radius:20px; padding:.8rem; box-shadow:0 5px 18px rgba(39,54,42,.035); }}
    div[data-testid="stDataFrame"] {{ border:1px solid var(--sl-border); border-radius:14px; overflow:hidden; }}
    div[data-testid="stImage"] img {{ border-radius:14px; }}
    .stTabs [data-baseweb="tab-list"] {{ gap:7px; background:transparent; }}
    .stTabs [data-baseweb="tab"] {{ background:var(--sl-surface); border:1px solid var(--sl-border); border-radius:999px; padding:.55rem 1rem; color:var(--sl-muted); }}
    .stTabs [aria-selected="true"] {{ background:var(--sl-surface-2) !important; color:var(--sl-accent-strong) !important; border-color:var(--sl-accent) !important; }}
    hr {{ border-color:var(--sl-border) !important; }}
    @media (max-width: 900px) {{ .block-container {{ padding-left:1rem; padding-right:1rem; }} .hero {{ padding:1.45rem; }} }}
    </style>
    """
    st.markdown(css, unsafe_allow_html=True)


inject_theme_css(DARK_MODE)


@st.cache_resource(show_spinner="Loading the four saved research models...")
def load_models():
    loaded = {}
    for label, filename in MODEL_FILES.items():
        path = MODEL_DIR / filename
        if not path.exists():
            raise FileNotFoundError(f"Missing model file: {path}")
        model = joblib.load(path)
        if not hasattr(model, "feature_names_in_"):
            raise RuntimeError(f"{filename} does not expose feature_names_in_.")
        loaded[label] = model
    return loaded


@st.cache_data(show_spinner=False)
def read_csv_asset(path_string: str) -> pd.DataFrame:
    path = Path(path_string)
    if not path.exists():
        raise FileNotFoundError(path)
    return pd.read_csv(path)


def category_options(model, feature_name: str) -> list[str]:
    try:
        pre = model.named_steps["preprocess"]
        for _, transformer, columns in pre.transformers_:
            if feature_name in columns and hasattr(transformer, "named_steps"):
                onehot = transformer.named_steps.get("onehot")
                if onehot is not None:
                    idx = list(columns).index(feature_name)
                    return [str(x) for x in onehot.categories_[idx]]
    except Exception:
        LOGGER.exception("Could not read categories for %s; using documented fallback.", feature_name)
    return CATEGORY_FALLBACKS[feature_name]


def build_model_frame(model, raw_values: dict) -> pd.DataFrame:
    expected = list(model.feature_names_in_)
    missing = [name for name in expected if name not in raw_values]
    if missing:
        raise ValueError("Missing required model inputs: " + ", ".join(missing))
    return pd.DataFrame([{name: raw_values[name] for name in expected}], columns=expected)


def predict(model_label: str, raw_values: dict):
    model = MODELS[model_label]
    frame = build_model_frame(model, raw_values)
    prediction = model.predict(frame)[0]
    probabilities = None
    classes = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(frame)[0]
        classes = list(model.classes_)
    return float(prediction), probabilities, classes


def add_metric_card(label: str, value: str, note: str = "") -> None:
    st.markdown(
        f'<div class="metric-card"><div class="metric-label">{label}</div>'
        f'<div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',
        unsafe_allow_html=True,
    )


def add_page_header(kicker: str, title: str, description: str) -> None:
    st.markdown(f'<div class="section-kicker">{kicker}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<p class="small-muted">{description}</p>', unsafe_allow_html=True)


def midpoint_options(values: list[float], unit: str) -> tuple[list[str], dict[str, float]]:
    labels = [f"{int(v) if float(v).is_integer() else v:g} {unit} midpoint" for v in values]
    return labels, dict(zip(labels, values))


def get_common_phone_inputs(prefix: str = "") -> dict:
    st.markdown("#### Smartphone-use information")
    left, right = st.columns(2, gap="large")
    with left:
        b1 = st.slider(
            "B1 · Phone use within 60 minutes before sleep (nights/week)", 0, 7, 5,
            key=f"{prefix}b1", help="Number of nights per week using a phone within 60 minutes before trying to sleep.",
        )
        b2_labels, b2_map = midpoint_options(B2_MIDPOINTS, "min")
        b2_label = st.selectbox(
            "B2 · Active phone use during the final hour", b2_labels, index=1,
            key=f"{prefix}b2", help="Choose one of the exact interval-midpoint values observed in the final training data.",
        )
        b3 = st.slider("B3 · Phone use after midnight (nights/week)", 0, 7, 2, key=f"{prefix}b3")
        b4 = st.slider("B4 · Continued phone use after planned sleep time (nights/week)", 0, 7, 2, key=f"{prefix}b4")
        b5 = st.slider("B5 · Phone checking after waking at night (nights/week)", 0, 7, 1, key=f"{prefix}b5")
    with right:
        b6_opts = category_options(MODELS["E1 Combined CatBoost"], "B6_notifications")
        b6 = st.selectbox("B6 · Notifications during intended sleep", b6_opts, key=f"{prefix}b6")
        b7_opts = category_options(MODELS["E1 Combined CatBoost"], "B7_primary_use")
        b7 = st.selectbox("B7 · Main reason for phone use near bedtime", b7_opts, key=f"{prefix}b7")
        b8_labels, b8_map = midpoint_options(B8_MIDPOINTS, "h")
        b8_labels = b8_labels + ["Not sure (missing response)"]
        b8_label = st.selectbox(
            "B8 · Daily total screen time", b8_labels, index=2,
            key=f"{prefix}b8", help="Select an observed category midpoint. 'Not sure' is passed as missing and handled by the saved pipeline.",
        )
        b8 = np.nan if b8_label.startswith("Not sure") else float(b8_map[b8_label])
        b9_options = list(B9_OBSERVED_TIMES.keys()) + ["No consistent bedtime"]
        b9_choice = st.selectbox(
            "B9 · Usual bedtime", b9_options, index=4,
            key=f"{prefix}b9", help="Choices reflect the observed bedtime midpoints in the final research data.",
        )
        if b9_choice == "No consistent bedtime":
            bedtime_sin, bedtime_cos, no_consistent = np.nan, np.nan, 1.0
        else:
            minutes = B9_OBSERVED_TIMES[b9_choice]
            angle = 2 * math.pi * minutes / 1440.0
            bedtime_sin, bedtime_cos, no_consistent = math.sin(angle), math.cos(angle), 0.0

    st.caption(
        "B2 and B8 use the original research's interval-midpoint representation. "
        "B8 'Not sure' is treated as missing. B9 uses the observed cyclic bedtime choices or a separate no-consistent-time indicator."
    )
    return {
        "B1_nights": float(b1),
        "B2_active_minutes_midpoint": float(b2_map[b2_label]),
        "B3_nights": float(b3),
        "B4_nights": float(b4),
        "B5_nights": float(b5),
        "B6_notifications": b6,
        "B7_primary_use": b7,
        "B8_screen_hours_midpoint": float(b8) if pd.notna(b8) else np.nan,
        "B9_bedtime_sin": bedtime_sin,
        "B9_bedtime_cos": bedtime_cos,
        "B9_no_consistent_time": float(no_consistent),
        # UI-only context for the individual explanation; build_model_frame()
        # selects only the exact saved model columns, so this is not a predictor.
        "B9_bedtime_label": b9_choice,
    }


def get_context_inputs(prefix: str = "") -> dict:
    st.markdown("#### Academic and lifestyle information")
    c1, c2 = st.columns(2, gap="large")
    model = MODELS["E1 Combined CatBoost"]
    with c1:
        a2 = st.selectbox("A2 · University type", category_options(model, "A2"), key=f"{prefix}a2")
        a4 = st.selectbox("A4 · Age group", category_options(model, "A4"), key=f"{prefix}a4")
        a5 = st.selectbox("A5 · Gender", category_options(model, "A5"), key=f"{prefix}a5")
        a6 = st.selectbox("A6 · Year / level of study", category_options(model, "A6"), key=f"{prefix}a6")
        a7 = st.selectbox("A7 · Living arrangement", category_options(model, "A7"), key=f"{prefix}a7")
    with c2:
        a8 = st.selectbox("A8 · Paid work alongside study", category_options(model, "A8"), key=f"{prefix}a8")
        a9 = st.selectbox("A9 · Independent study hours", category_options(model, "A9"), key=f"{prefix}a9")
        a10 = st.selectbox("A10 · Classes beginning before 9 a.m.", category_options(model, "A10"), key=f"{prefix}a10")
        e1 = st.selectbox("E1 · Academic workload pressure", category_options(model, "E1"), key=f"{prefix}e1")
        e2 = st.selectbox("E2 · Caffeine after 6 p.m.", category_options(model, "E2"), key=f"{prefix}e2")
    return {"A2": a2, "A4": a4, "A5": a5, "A6": a6, "A7": a7,
            "A8": a8, "A9": a9, "A10": a10, "E1": e1, "E2": e2}


def friendly_shap_label(encoded_name: str) -> str:
    name = encoded_name.replace("numeric__", "").replace("categorical__", "")
    if encoded_name.startswith("numeric__"):
        return FEATURE_LABELS.get(name, name.replace("_", " "))
    category_features = ["B6_notifications", "B7_primary_use", "A10", "A9", "A8", "A7", "A6", "A5", "A4", "A2", "E1", "E2"]
    for feature in category_features:
        prefix = feature + "_"
        if name.startswith(prefix):
            category = name[len(prefix):]
            category = category.replace("Social media scrolling", "Social media")
            category = category.replace("Videos / entertainment / gaming", "Videos / entertainment")
            category = category.replace("I usually do not use a phone near bedtime", "No phone use")
            return f"{FEATURE_LABELS.get(feature, feature)} · {category}"
    return name.replace("_", " ")


def show_global_shap(model_label: str, top_n: int = 8) -> None:
    prefix = SHAP_FILES[model_label]
    csv_path = SHAP_TABLE_DIR / f"{prefix}_SHAP_question_importance.csv"
    if not csv_path.exists():
        st.info("The aggregate SHAP importance table is not available for this model.")
        return
    df = read_csv_asset(str(csv_path)).copy()
    df["Question"] = df["Original_Question_or_Feature"].map(FEATURE_LABELS).fillna(df["Original_Question_or_Feature"])
    df = df.sort_values("Mean_Absolute_SHAP", ascending=True).tail(top_n)

    bg = "#17241C" if DARK_MODE else "#FFFEFC"
    fg = "#F6F1E9" if DARK_MODE else "#253329"
    muted = "#C4CDBF" if DARK_MODE else "#5D6B60"
    grid = "#35483A" if DARK_MODE else "#E7E4DA"
    bar = "#B8CFB3" if DARK_MODE else "#789777"

    fig, ax = plt.subplots(figsize=(10, max(3.6, len(df) * .48)))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(bg)
    ax.barh(df["Question"], df["Mean_Absolute_SHAP"], color=bar, height=.62)
    ax.set_xlabel("Mean absolute SHAP value", color=muted, labelpad=9)
    ax.tick_params(axis="x", colors=muted, labelsize=8)
    ax.tick_params(axis="y", colors=fg, labelsize=9, length=0)
    ax.grid(axis="x", color=grid, alpha=.65, linewidth=.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)
    fig.tight_layout()
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)
    st.caption("Question-level global importance. One-hot category contributions are consolidated to the original questionnaire item.")



QUESTION_LABELS = {
    "A2": "A2 · University type",
    "A4": "A4 · Age group",
    "A5": "A5 · Gender",
    "A6": "A6 · Year / level of study",
    "A7": "A7 · Living arrangement",
    "A8": "A8 · Paid work alongside study",
    "A9": "A9 · Independent study hours",
    "A10": "A10 · Classes before 9 a.m.",
    "E1": "E1 · Academic workload pressure",
    "E2": "E2 · Caffeine after 6 p.m.",
    "B1_nights": "B1 · Phone use before sleep",
    "B2_active_minutes_midpoint": "B2 · Active phone use in final hour",
    "B3_nights": "B3 · Phone use after midnight",
    "B4_nights": "B4 · Phone use after intended sleep time",
    "B5_nights": "B5 · Night-time phone checking",
    "B6_notifications": "B6 · Sleep-period notifications",
    "B7_primary_use": "B7 · Main bedtime phone-use reason",
    "B8_screen_hours_midpoint": "B8 · Daily total screen time",
    "B9": "B9 · Usual bedtime",
    "C2_numeric": "C2 · Average sleep duration",
}
CATEGORICAL_INPUT_COLUMNS = [
    "B6_notifications", "B7_primary_use", "A10", "A9", "A8",
    "A7", "A6", "A5", "A4", "A2", "E1", "E2",
]


@st.cache_resource(show_spinner=False)
def get_individual_tree_explainer(model_label: str):
    """Cache one TreeExplainer per saved estimator for interactive explanations."""
    import shap

    estimator = MODELS[model_label].named_steps["model"]
    return shap.TreeExplainer(estimator, feature_perturbation="tree_path_dependent")


def _source_feature_from_encoded_name(encoded_name: str) -> str:
    """Map transformed numeric/one-hot columns back to questionnaire variables."""
    clean = str(encoded_name)
    if clean.startswith("numeric__"):
        clean = clean[len("numeric__"):]
    elif clean.startswith("categorical__"):
        clean = clean[len("categorical__"):]

    if clean.startswith("B9_bedtime_") or clean == "B9_no_consistent_time":
        return "B9"
    if clean == "C2_numeric":
        return "C2_numeric"

    for source in sorted(CATEGORICAL_INPUT_COLUMNS, key=len, reverse=True):
        if clean == source or clean.startswith(source + "_"):
            return source
    return clean


def _format_submitted_value(source: str, raw_values: dict) -> str:
    if source == "B9":
        return str(raw_values.get("B9_bedtime_label", "Not available"))
    value = raw_values.get(source, None)
    if value is None:
        return "Not available"
    try:
        if pd.isna(value):
            return "Not sure (imputed by saved pipeline)"
    except (TypeError, ValueError):
        pass
    if source in {"B1_nights", "B3_nights", "B4_nights", "B5_nights"}:
        return f"{float(value):g} nights/week"
    if source == "B2_active_minutes_midpoint":
        return f"{float(value):g} min midpoint"
    if source == "B8_screen_hours_midpoint":
        return f"{float(value):g} h/day"
    if source == "C2_numeric":
        return f"{float(value):g} hours"
    if isinstance(value, (float, np.floating, int, np.integer)):
        return f"{float(value):g}"
    return str(value)


def _normalise_individual_shap_output(
    shap_output,
    expected_value,
    experiment: str,
    prediction: float,
    probabilities,
    classes,
):
    """Handle SHAP's list and ndarray return formats across supported versions."""
    if experiment == "E2":
        if probabilities is None or classes is None:
            raise RuntimeError("The classification model did not return class probabilities.")
        predicted_class = int(round(prediction))
        class_index = next(
            (i for i, value in enumerate(classes) if int(value) == predicted_class),
            None,
        )
        if class_index is None:
            raise RuntimeError("Could not match the predicted class to the model classes.")

        if isinstance(shap_output, list):
            values_array = np.asarray(shap_output[class_index], dtype=float)
            values = values_array[0] if values_array.ndim == 2 else values_array.reshape(-1)
        else:
            values_array = np.asarray(shap_output, dtype=float)
            if values_array.ndim == 3:
                if values_array.shape[0] == 1 and values_array.shape[-1] == len(classes):
                    values = values_array[0, :, class_index]
                elif values_array.shape[0] == len(classes) and values_array.shape[1] == 1:
                    values = values_array[class_index, 0, :]
                else:
                    raise RuntimeError(f"Unsupported classification SHAP shape: {values_array.shape}")
            elif values_array.ndim == 2 and values_array.shape[0] == 1:
                # Some SHAP versions may return a single selected-output matrix.
                values = values_array[0]
            else:
                raise RuntimeError(f"Unsupported classification SHAP shape: {values_array.shape}")

        expected_array = np.asarray(expected_value, dtype=float).reshape(-1)
        if len(expected_array) <= class_index:
            raise RuntimeError("The SHAP expected-value output did not contain the predicted class.")
        base_value = float(expected_array[class_index])
        target_value = float(np.asarray(probabilities, dtype=float)[class_index])
        target_description = (
            "Short sleep (< 7 hours)" if predicted_class == 1
            else "Non-short sleep (≥ 7 hours)"
        )
        return np.asarray(values, dtype=float).reshape(-1), base_value, target_value, target_description

    if isinstance(shap_output, list):
        values_array = np.asarray(shap_output[0], dtype=float)
    else:
        values_array = np.asarray(shap_output, dtype=float)
    if values_array.ndim == 2:
        values = values_array[0]
    elif values_array.ndim == 1:
        values = values_array
    else:
        raise RuntimeError(f"Unsupported regression SHAP shape: {values_array.shape}")

    base_value = float(np.asarray(expected_value, dtype=float).reshape(-1)[0])
    target_value = float(prediction)
    return values.reshape(-1), base_value, target_value, "Regression output"


def calculate_individual_shap(model_label: str, raw_values: dict, experiment: str, prediction: float, probabilities, classes):
    """Explain this submitted row after the saved preprocessing pipeline."""
    model = MODELS[model_label]
    frame = build_model_frame(model, raw_values)
    preprocessor = model.named_steps["preprocess"]
    estimator = model.named_steps["model"]

    transformed = preprocessor.transform(frame)
    feature_names = list(preprocessor.get_feature_names_out())
    explainer = get_individual_tree_explainer(model_label)
    shap_output = explainer.shap_values(transformed, check_additivity=True)

    values, base_value, target_value, target_description = _normalise_individual_shap_output(
        shap_output, explainer.expected_value, experiment, prediction, probabilities, classes
    )
    if len(values) != len(feature_names):
        raise RuntimeError(
            f"SHAP returned {len(values)} contributions for {len(feature_names)} transformed features."
        )

    # Group one-hot categories and B9's cyclic components by their original
    # questionnaire item. The grouped values remain additive to the same output.
    grouped = {}
    for feature_name, contribution in zip(feature_names, values):
        source = _source_feature_from_encoded_name(feature_name)
        grouped.setdefault(source, 0.0)
        grouped[source] += float(contribution)

    rows = []
    for source, contribution in grouped.items():
        rows.append({
            "Question / feature": QUESTION_LABELS.get(source, source.replace("_", " ")),
            "Submitted value": _format_submitted_value(source, raw_values),
            "SHAP contribution": float(contribution),
            "_source": source,
        })

    grouped_sum = float(sum(row["SHAP contribution"] for row in rows))
    residual = abs((base_value + grouped_sum) - target_value)
    tolerance = 5e-3 if experiment == "E2" else 5e-4
    if residual > tolerance:
        raise RuntimeError(
            "The individual SHAP additivity check failed "
            f"(difference {residual:.6g}; tolerance {tolerance:g})."
        )

    return rows, base_value, target_value, target_description, residual


def draw_individual_waterfall(rows, base_value: float, target_value: float, experiment: str, dark: bool):
    """Draw a compact additive waterfall from the per-row SHAP contributions."""
    bg = "#17241C" if dark else "#FFFEFC"
    surface = "#203126" if dark else "#FFFFFF"
    fg = "#F6F1E9" if dark else "#253329"
    muted = "#C4CDBF" if dark else "#5D6B60"
    grid = "#35483A" if dark else "#E7E4DA"
    positive = "#9FC49A" if dark else "#668A68"
    negative = "#E6A9BA" if dark else "#D38A9F"
    accent = "#F0CAD6" if dark else "#D38A9F"

    # Show the nine largest original-question contributions and aggregate the rest.
    ranked = sorted(rows, key=lambda row: abs(row["SHAP contribution"]), reverse=True)
    visible = ranked[:9]
    omitted = ranked[9:]
    plot_rows = [
        (row["Question / feature"], row["SHAP contribution"])
        for row in visible
    ]
    if omitted:
        plot_rows.append(("Other questionnaire features (combined)", sum(r["SHAP contribution"] for r in omitted)))
    plot_rows.sort(key=lambda item: abs(item[1]), reverse=True)

    scale = 100.0 if experiment == "E2" else 1.0
    base_plot = base_value * scale
    target_plot = target_value * scale
    unit = "percentage points" if experiment == "E2" else ("hours" if experiment == "E1" else "composite-score points")

    fig_height = max(4.8, 0.52 * len(plot_rows) + 1.8)
    fig, ax = plt.subplots(figsize=(11.5, fig_height))
    fig.patch.set_facecolor(bg)
    ax.set_facecolor(surface)

    running = base_plot
    all_positions = [base_plot, target_plot]
    for y, (label, contribution) in enumerate(plot_rows):
        scaled = contribution * scale
        start = running
        end = running + scaled
        left = min(start, end)
        width = abs(scaled)
        color = positive if scaled >= 0 else negative
        ax.barh(y, width, left=left, height=0.62, color=color, edgecolor="none", zorder=3)
        ax.plot([start, start], [y - 0.31, y + 0.31], color=muted, linewidth=0.7, alpha=0.65, zorder=2)
        label_pad = max(abs(target_plot - base_plot) * 0.018, 0.0015 * scale)
        ax.text(
            end + (label_pad if scaled >= 0 else -label_pad),
            y,
            f"{scaled:+.3f}" if experiment != "E2" else f"{scaled:+.2f} pp",
            color=fg,
            fontsize=8,
            va="center",
            ha="left" if scaled >= 0 else "right",
            clip_on=False,
        )
        running = end
        all_positions.append(end)

    ax.axvline(base_plot, color=muted, linestyle="--", linewidth=1.2, label="Baseline")
    ax.axvline(target_plot, color=accent, linestyle="-", linewidth=1.5, label="Model output")
    ax.set_yticks(range(len(plot_rows)))
    ax.set_yticklabels([label for label, _ in plot_rows], color=fg, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel(f"Additive contribution path · {unit}", color=muted, labelpad=10)
    ax.tick_params(axis="x", colors=muted, labelsize=8)
    ax.tick_params(axis="y", length=0, pad=8)
    ax.grid(axis="x", color=grid, alpha=0.65, linewidth=0.7)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)

    low, high = min(all_positions), max(all_positions)
    span = max(high - low, abs(target_plot - base_plot), 0.01)
    pad = span * 0.20
    ax.set_xlim(low - pad, high + pad * 1.8)
    ax.legend(
        loc="lower right", frameon=False, fontsize=8,
        labelcolor=fg, facecolor=surface,
    )
    fig.suptitle(
        f"Baseline {base_plot:.3f}  →  Prediction {target_plot:.3f}",
        color=fg, fontsize=11, fontweight="bold", y=0.995,
    )
    fig.subplots_adjust(left=0.37, right=0.96, top=0.91, bottom=0.13)
    return fig


def render_individual_shap(model_label: str, raw_values: dict, experiment: str, prediction: float, probabilities, classes) -> None:
    st.markdown("### Why did the model produce this prediction?")
    st.caption(
        "Individual SHAP explanation for this submitted input. Contributions describe how the saved model "
        "moves from its baseline output to this prediction; they are not causal effects."
    )
    try:
        with st.spinner("Calculating this input's SHAP explanation..."):
            rows, base_value, target_value, target_description, residual = calculate_individual_shap(
                model_label, raw_values, experiment, prediction, probabilities, classes
            )
    except Exception:
        LOGGER.exception("Individual SHAP calculation failed for %s", model_label)
        st.warning(
            "The prediction was generated, but an individual SHAP explanation could not be calculated. "
            "The saved global SHAP analysis remains available below."
        )
        return

    if experiment == "E2":
        output_text = f"{target_value * 100:.2f}%"
        baseline_text = f"{base_value * 100:.2f}%"
    elif experiment == "E1":
        output_text = f"{target_value:.3f} h"
        baseline_text = f"{base_value:.3f} h"
    else:
        output_text = f"{target_value:.3f} / 5"
        baseline_text = f"{base_value:.3f}"

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1:
        st.metric("Model baseline", baseline_text)
    with c2:
        st.metric("This prediction", output_text)
    with c3:
        st.metric("Additivity difference", f"{residual:.2e}")

    if experiment == "E2":
        st.info(
            f"The explanation is for the predicted class: **{target_description}**. "
            "Positive contributions increase this class's predicted probability; negative contributions decrease it."
        )
    elif experiment == "E1":
        st.info("Positive contributions raise the predicted sleep duration; negative contributions lower it.")
    else:
        st.info(
            "Positive contributions raise the predicted E3 composite score; negative contributions lower it. "
            "This is an exploratory composite, not a clinical burnout measure."
        )

    fig = draw_individual_waterfall(rows, base_value, target_value, experiment, DARK_MODE)
    st.pyplot(fig, use_container_width=True)
    plt.close(fig)

    table_rows = sorted(rows, key=lambda row: abs(row["SHAP contribution"]), reverse=True)[:12]
    table = pd.DataFrame([
        {
            "Question / feature": row["Question / feature"],
            "Submitted value": row["Submitted value"],
            "Contribution": (
                f"{row['SHAP contribution'] * 100:+.2f} percentage points"
                if experiment == "E2"
                else (
                    f"{row['SHAP contribution']:+.3f} hours"
                    if experiment == "E1"
                    else f"{row['SHAP contribution']:+.3f} score points"
                )
            ),
            "Direction": (
                ("Toward predicted class" if row["SHAP contribution"] > 0 else "Away from predicted class")
                if experiment == "E2"
                else ("Raises output" if row["SHAP contribution"] > 0 else "Lowers output")
            ),
        }
        for row in table_rows
    ])
    with st.expander("View the 12 strongest question-level contributions"):
        st.dataframe(table, use_container_width=True, hide_index=True)

    st.caption(
        "One-hot category columns are summed within their original questionnaire item, and B9's cyclic "
        "components are grouped together. The additivity check confirms that the grouped contributions "
        "reconstruct the model output within numerical tolerance. This is a model explanation, not a causal explanation."
    )


def render_prediction_output(model_label: str, raw_values: dict, experiment: str) -> None:
    try:
        pred, probs, classes = predict(model_label, raw_values)
    except Exception:
        LOGGER.exception("Prediction failed for %s", model_label)
        st.error("The saved model could not generate a prediction. Please check the deployment environment and try again.")
        return

    st.markdown('<div class="section-kicker">MODEL OUTPUT</div>', unsafe_allow_html=True)
    if experiment == "E1":
        total_minutes = int(round(pred * 60))
        hours, minutes = divmod(total_minutes, 60)
        c1, c2 = st.columns([1, 1.8], gap="large")
        with c1:
            st.metric("Predicted average sleep duration", f"{pred:.2f} hours")
            st.caption(f"Approximately {hours} h {minutes} min.")
        with c2:
            st.markdown(
                '<div class="success-panel"><b>Interpretation</b><br/>This is the model-estimated average sleep duration for the supplied feature values. It is a prediction, not a measurement or clinical assessment.</div>',
                unsafe_allow_html=True,
            )
        if pred < 4 or pred > 10:
            st.warning("The prediction is outside the observed C2 range (4–10 hours). The raw model output is shown without clipping.")
    elif experiment == "E2":
        class_value = int(round(pred))
        class_label = "Short sleep (< 7 hours)" if class_value == 1 else "Non-short sleep (≥ 7 hours)"
        short_probability = None
        predicted_class_probability = None
        if probs is not None and classes is not None:
            for cls, prob in zip(classes, probs):
                if int(cls) == 1:
                    short_probability = float(prob)
                if int(cls) == class_value:
                    predicted_class_probability = float(prob)
        a, b, c = st.columns(3, gap="large")
        with a:
            st.metric("Predicted class", class_label)
        with b:
            st.metric("Short-sleep probability", f"{short_probability*100:.1f}%" if short_probability is not None else "Not available")
        with c:
            st.metric("Predicted-class probability", f"{predicted_class_probability*100:.1f}%" if predicted_class_probability is not None else "Not available")
        st.caption("The <7-hour threshold is the operational definition used in this research; it is not a clinical diagnosis. The individual SHAP explanation below explains the probability of the predicted class.")
    else:
        st.metric("Predicted study-related exhaustion composite", f"{pred:.2f} / 5")
        if pred < 1 or pred > 5:
            st.warning("The regression output falls outside the theoretical 1–5 composite range. The raw model output is shown without clipping.")
        st.caption("Exploratory prediction of the six-item composite (D1, D2, D3, D5, D6, D7); it is not a clinically validated burnout scale.")

    render_individual_shap(model_label, raw_values, experiment, pred, probs, classes)

    with st.expander("View global model explanation for this saved model"):
        st.caption("Global explanation across the research analysis data; different from the individual explanation above.")
        show_global_shap(model_label, top_n=6)


def render_overview() -> None:
    st.markdown(
        '<div class="hero"><div class="eyebrow">EXPLAINABLE MACHINE LEARNING RESEARCH</div>'
        '<div class="hero-title">SleepLens</div>'
        '<div class="hero-copy">An interactive research demonstration exploring sleep duration, short-sleep status, and study-related exhaustion using smartphone-use and academic-lifestyle factors among university students in Bangladesh.</div></div>',
        unsafe_allow_html=True,
    )
    cols = st.columns(4, gap="medium")
    with cols[0]: add_metric_card("STUDENT RESPONSES", "466", "Final research dataset")
    with cols[1]: add_metric_card("UNIVERSITY LABELS", "39", "Normalized A3 labels")
    with cols[2]: add_metric_card("EXPERIMENTS", "03", "E1 · E2 · E3")
    with cols[3]: add_metric_card("EXPLAINED MODELS", "04", "Saved global SHAP analyses")

    st.markdown("### Explore the three experiments")
    c1, c2, c3 = st.columns(3, gap="medium")
    cards = [
        ("01", "E1 · Regression", "Sleep duration", "Predict average self-reported sleep duration in hours. Compare Phone Only and Combined feature sets."),
        ("02", "E2 · Classification", "Short sleep", "Classify the project-defined short-sleep label using Combined predictors. C2 is excluded from model inputs."),
        ("03", "E3 · Regression", "Study-related exhaustion", "Predict the exploratory six-item composite using Combined features plus average sleep duration (C2)."),
    ]
    for col, (number, kicker, title, copy) in zip([c1, c2, c3], cards):
        with col:
            st.markdown(
                f'<div class="soft-card"><div class="card-icon">{number}</div><div class="section-kicker" style="margin-top:.8rem">{kicker}</div><h3>{title}</h3><p>{copy}</p></div>',
                unsafe_allow_html=True,
            )

    st.markdown("### Dataset snapshot")
    d1, d2 = st.columns([1, 1], gap="large")
    with d1:
        st.markdown('<div class="info-card"><b>Research dataset profile</b><p class="small-muted">466 student responses · 41 source columns · 39 normalized university labels. Timestamp and E4 were absent from the final analysis file.</p><p class="small-muted">A3 is retained only as the university grouping label for supplementary GroupKFold validation; it is not a model predictor.</p></div>', unsafe_allow_html=True)
    with d2:
        st.markdown('<div class="info-card"><b>Project-defined sleep classes</b><p class="small-muted">Short sleep: 201 responses (43.1%)</p><div class="research-bar"><span style="width:43.1%"></span></div><p class="small-muted" style="margin-top:.8rem">Non-short sleep: 265 responses (56.9%)</p><div class="research-bar"><span style="width:56.9%;background:#B8CFB3"></span></div></div>', unsafe_allow_html=True)

    st.markdown("### Research workflow")
    st.markdown("**Questionnaire responses → feature conversion → saved preprocessing pipelines → trained models → prediction outputs → global and individual SHAP interpretation**")
    st.markdown(
        '<div class="warning-panel"><b>Academic research-use notice</b><br/>This demonstration uses observational, self-reported survey data. Outputs represent predictive associations, not causal effects, diagnoses, or medical advice. Do not enter names, email addresses, student IDs, or other personally identifying information.</div>',
        unsafe_allow_html=True,
    )


def render_e1() -> None:
    add_page_header("EXPERIMENT 01 · REGRESSION", "Sleep Duration Prediction", "Estimate average sleep duration (C2, hours) using either the Phone Only or Combined feature set.")
    mode = st.radio("Select predictor set", ["Phone Only", "Combined"], horizontal=True, key="e1_mode")
    st.markdown(
        '<div class="notice"><b>Model note</b><br/>The Phone Only prediction form uses the saved fixed-CatBoost model used for its SHAP analysis. Its validation result is distinct from the primary Phone Only model-family-selection result in the thesis.</div>',
        unsafe_allow_html=True,
    )
    with st.form("e1_form"):
        phone = get_common_phone_inputs("e1_")
        context = {}
        if mode == "Combined":
            st.markdown("---")
            context = get_context_inputs("e1_")
        submitted = st.form_submit_button("Generate sleep-duration prediction", use_container_width=True)
    if submitted:
        raw = {**phone, **context}
        label = "E1 Phone Only CatBoost" if mode == "Phone Only" else "E1 Combined CatBoost"
        render_prediction_output(label, raw, "E1")


def render_e2() -> None:
    add_page_header("EXPERIMENT 02 · CLASSIFICATION", "Short-Sleep Classification", "Classify the research-defined short-sleep label from Combined smartphone-use and academic-lifestyle predictors.")
    st.markdown(
        '<div class="notice"><b>Target definition</b><br/>Short sleep = C2 &lt; 7 hours; non-short sleep = C2 ≥ 7 hours. C2 defines the target during training and is deliberately excluded from model inputs.</div>',
        unsafe_allow_html=True,
    )
    with st.form("e2_form"):
        phone = get_common_phone_inputs("e2_")
        st.markdown("---")
        context = get_context_inputs("e2_")
        submitted = st.form_submit_button("Classify short-sleep status", use_container_width=True)
    if submitted:
        raw = {**phone, **context}
        render_prediction_output("E2 Combined Random Forest", raw, "E2")


def render_e3() -> None:
    add_page_header("EXPERIMENT 03 · REGRESSION", "Study-Related Exhaustion Prediction", "Estimate the exploratory six-item study-related exhaustion composite using Combined features plus C2.")
    st.markdown(
        '<div class="notice"><b>Target construction</b><br/>The target is the mean of D1, D2, D3, D5, D6 and D7, coded from Never = 1 through Always = 5. D4 is not included in the primary composite.</div>',
        unsafe_allow_html=True,
    )
    with st.form("e3_form"):
        phone = get_common_phone_inputs("e3_")
        st.markdown("---")
        context = get_context_inputs("e3_")
        c2 = st.number_input(
            "C2 · Average sleep duration (hours)", min_value=4.0, max_value=10.0,
            value=7.0, step=0.1, key="e3_c2",
            help="The observed C2 range in the final research dataset was 4–10 hours. C2 is an additional E3 predictor.",
        )
        submitted = st.form_submit_button("Generate exhaustion-composite prediction", use_container_width=True)
    if submitted:
        raw = {**phone, **context, "C2_numeric": float(c2)}
        render_prediction_output("E3 Combined + C2 CatBoost", raw, "E3")


def render_shap() -> None:
    add_page_header("MODEL INTERPRETABILITY", "SHAP Explainability", "Precomputed global SHAP outputs from the original research run for the four selected models.")
    selected = st.selectbox("Select model explanation", list(SHAP_FILES.keys()), key="shap_select")
    prefix = SHAP_FILES[selected]
    st.markdown("#### Global feature importance")
    show_global_shap(selected, top_n=12)

    beeswarm = SHAP_DIR / f"{prefix}_SHAP_beeswarm_{'dark' if DARK_MODE else 'light'}.png"
    if not beeswarm.exists():
        beeswarm = SHAP_DIR / f"{prefix}_SHAP_beeswarm.png"
    st.markdown("#### SHAP summary distribution")
    if beeswarm.exists():
        st.image(str(beeswarm), use_container_width=True)
    else:
        st.info("The saved SHAP summary plot is unavailable for this model.")

    csv_path = SHAP_TABLE_DIR / f"{prefix}_SHAP_question_importance.csv"
    if csv_path.exists():
        df = read_csv_asset(str(csv_path)).copy()
        df["Question / feature"] = df["Original_Question_or_Feature"].map(FEATURE_LABELS).fillna(df["Original_Question_or_Feature"])
        df = df[["Question / feature", "Mean_Absolute_SHAP"]].rename(columns={"Mean_Absolute_SHAP": "Mean absolute SHAP"})
        with st.expander("View complete question-level importance table"):
            st.dataframe(df, use_container_width=True, hide_index=True)
    st.markdown(
        '<div class="notice"><b>Global vs. individual explanations</b><br/>The charts above show precomputed global explanations from the original research run. Individual SHAP explanations are calculated separately after each E1, E2, or E3 prediction using that submitted input and the corresponding saved model.</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="warning-panel"><b>Interpretation boundary</b><br/>SHAP values describe how the model output is attributed relative to its baseline for the explained input. They are not causal effects, clinical findings, or evidence that changing a feature will change an outcome.</div>',
        unsafe_allow_html=True,
    )


def display_nested_cv_table() -> None:
    path = METRICS_DIR / "NestedCV_Summary.csv"
    if not path.exists():
        return
    df = read_csv_asset(str(path)).copy()
    display_cols = [
        "Experiment", "Fold_R2_Mean", "Fold_R2_SD", "Fold_MAE_Mean", "Fold_MAE_SD",
        "Fold_RMSE_Mean", "Fold_RMSE_SD", "Fold_Accuracy_Mean", "Fold_Accuracy_SD",
        "Fold_Balanced_Accuracy_Mean", "Fold_Macro_F1_Mean", "Fold_ROC_AUC_Mean",
        "Pooled_OOF_R2", "Pooled_OOF_Accuracy", "Pooled_OOF_ROC_AUC",
    ]
    display_cols = [c for c in display_cols if c in df.columns]
    with st.expander("View complete primary nested-CV summary"):
        st.dataframe(df[display_cols], use_container_width=True, hide_index=True)


def render_repeated_cv() -> None:
    st.markdown("#### Repeated five-fold cross-validation")
    st.caption("Five folds repeated twice. These are supplementary model-comparison benchmarks and do not replace the primary nested-CV estimates.")
    configs = [
        ("E1_RepeatedCV_Benchmark.csv", "E1 · Sleep duration"),
        ("E2_RepeatedCV_Benchmark.csv", "E2 · Short sleep"),
        ("E3_RepeatedCV_Benchmark.csv", "E3 · Study-related exhaustion"),
    ]
    for filename, title in configs:
        path = METRICS_DIR / filename
        if path.exists():
            st.markdown(f"**{title}**")
            df = read_csv_asset(str(path)).copy()
            st.dataframe(df, use_container_width=True, hide_index=True)


def render_groupkfold() -> None:
    st.markdown("#### Supplementary university-wise GroupKFold")
    st.caption("Five folds grouped by normalized university name (A3). This is an internal held-out-group analysis, not independent external validation.")
    path = METRICS_DIR / "University_GroupKFold_Summary.csv"
    if path.exists():
        df = read_csv_asset(str(path)).copy()
        st.dataframe(df, use_container_width=True, hide_index=True)
    folds = METRICS_DIR / "University_GroupKFold_Folds.csv"
    if folds.exists():
        with st.expander("View fold-level university GroupKFold results"):
            st.dataframe(read_csv_asset(str(folds)), use_container_width=True, hide_index=True)


def render_reliability() -> None:
    st.markdown("#### Six-item exhaustion composite: preliminary measurement checks")
    path = METRICS_DIR / "Research_Reliability_Summary.csv"
    if path.exists():
        df = read_csv_asset(str(path))
        cols = st.columns(4)
        for col, (_, row) in zip(cols, df.iloc[:4].iterrows()):
            with col:
                add_metric_card(str(row["Measure"]).upper(), str(row["Value"]), str(row["Interpretation"]))
        st.dataframe(df, use_container_width=True, hide_index=True)
    st.markdown(
        '<div class="warning-panel"><b>Measurement limitation</b><br/>The six-item E3 composite is exploratory. These preliminary reliability and factorability checks do not establish full construct validity; the composite must not be described as a clinically validated burnout instrument.</div>',
        unsafe_allow_html=True,
    )


def render_performance() -> None:
    add_page_header("MODEL EVALUATION", "Research Model Performance", "Primary nested-CV results, pooled out-of-fold diagnostics, and supplementary validation evidence.")
    st.markdown("#### Primary nested-CV summary")
    st.caption("Mean ± SD values are across the five outer folds. Pooled out-of-fold metrics are shown separately where relevant.")
    cards = st.columns(3, gap="medium")
    with cards[0]:
        add_metric_card("E1 COMBINED · MEAN R²", "0.1712 ± 0.0992", "MAE 0.7430 ± 0.0526 h · RMSE 0.9609 ± 0.0442 h")
    with cards[1]:
        add_metric_card("E1 PHONE ONLY · FAMILY SELECTION", "0.1136 ± 0.0791", "MAE 0.7659 ± 0.0615 h · RMSE 0.9944 ± 0.0328 h")
    with cards[2]:
        add_metric_card("E1 PHONE ONLY · FIXED CATBOOST", "0.1792 ± 0.1056", "MAE 0.7467 ± 0.0669 h · RMSE 0.9560 ± 0.0507 h")
    cards2 = st.columns(2, gap="medium")
    with cards2[0]:
        add_metric_card("E2 COMBINED · RANDOM FOREST", "ROC-AUC 0.7506", "Accuracy 0.7103 ± 0.0728 · Balanced Acc 0.7063 · Macro-F1 0.7051 ± 0.0749 · Short-sleep F1 0.6668")
    with cards2[1]:
        add_metric_card("E3 COMBINED + C2 · CATBOOST", "R² 0.1198 ± 0.0853", "MAE 0.3079 ± 0.0268 · RMSE 0.4643 ± 0.0394")

    st.markdown("#### Pooled out-of-fold diagnostic plots")
    plot_names = [
        ("E1_Combined_actual_predicted", "E1 Combined · actual vs predicted"),
        ("E3_actual_predicted", "E3 · actual vs predicted"),
        ("E2_confusion_matrix", "E2 · pooled confusion matrix"),
        ("E2_ROC_curve", "E2 · pooled ROC curve"),
        ("E2_precision_recall", "E2 · pooled precision–recall curve"),
    ]
    cols = st.columns(2, gap="large")
    for idx, (name, caption) in enumerate(plot_names):
        path = PERFORMANCE_DIR / ("dark" if DARK_MODE else "light") / f"{name}.png"
        if not path.exists():
            continue
        with cols[idx % 2]:
            st.image(str(path), caption=caption, use_container_width=True)

    st.markdown(
        '<div class="notice"><b>Important E1 distinction</b><br/>The primary Phone Only model-family-selection result is R² = 0.1136 ± 0.0791 (Ridge selected in 3 outer folds and CatBoost in 2). The separate fixed-CatBoost Phone Only nested-CV analysis is R² = 0.1792 ± 0.1056 and is the model used for the Phone Only SHAP analysis. These are different evaluation questions and must not be conflated. E1 Combined selected CatBoost in all five outer folds; E3 also selected CatBoost in all five outer folds.</div>',
        unsafe_allow_html=True,
    )
    display_nested_cv_table()

    tabs = st.tabs(["Repeated CV", "University GroupKFold", "Measurement reliability"])
    with tabs[0]:
        render_repeated_cv()
    with tabs[1]:
        render_groupkfold()
    with tabs[2]:
        render_reliability()

    report_path = METRICS_DIR / "E2_NestedCV_Classification_Report.csv"
    if report_path.exists():
        with st.expander("View E2 pooled out-of-fold classification report"):
            st.dataframe(read_csv_asset(str(report_path)), use_container_width=True, hide_index=True)


def render_about() -> None:
    add_page_header("ABOUT THIS DEMONSTRATION", "Research Scope & Limitations", "A transparent interface for demonstrating the trained models and the analysis already completed in the thesis.")
    c1, c2 = st.columns(2, gap="large")
    with c1:
        st.markdown("### Experiment definitions")
        st.markdown(
            "- **E1:** Predict average sleep duration (C2, hours). Phone Only and Combined feature sets are evaluated.\n"
            "- **E2:** Predict short sleep (C2 < 7 hours) using Combined features; C2 is excluded from predictors.\n"
            "- **E3:** Predict the mean of D1, D2, D3, D5, D6 and D7 using Combined features plus C2."
        )
        st.markdown("### Validation protocol")
        st.markdown(
            "- Primary nested cross-validation: 5 outer folds / 3 inner folds.\n"
            "- Repeated cross-validation: 5 folds, repeated twice.\n"
            "- Supplementary university-wise GroupKFold: 5 groups based on normalized A3 university labels.\n"
            "- Four saved final models have precomputed global SHAP analyses; individual TreeSHAP explanations are calculated for each submitted E1, E2, or E3 input."
        )
    with c2:
        st.markdown("### Feature conversion")
        st.markdown(
            "- B1, B3, B4 and B5 are represented as nights per week.\n"
            "- B2 active phone minutes and B8 daily screen hours use interval midpoints.\n"
            "- B8 'Not sure' is represented as missing and handled by the saved preprocessing pipeline.\n"
            "- B9 bedtime is cyclically encoded using sine and cosine; no-consistent-time is a separate indicator.\n"
            "- A3 is a grouping label only and is never used as a predictor."
        )
        st.markdown("### Dataset profile")
        st.markdown("**466 responses · 41 source columns · 39 normalized university labels.** The final analysis file did not contain Timestamp or E4.")
    st.markdown("### Limitations")
    st.markdown(
        "- Cross-sectional, self-reported survey data.\n"
        "- Model outputs are predictive associations, not causal effects.\n"
        "- Interval midpoints are approximations, not direct phone-usage measurements.\n"
        "- The E3 composite is exploratory and is not a clinically validated burnout instrument.\n"
        "- University-wise GroupKFold is supplementary internal validation, not independent external validation."
    )
    st.markdown(
        '<div class="warning-panel"><b>Not for clinical use</b><br/>SleepLens is an academic machine-learning demonstration. It must not be used to diagnose, screen, or make medical or educational decisions about an individual.</div>',
        unsafe_allow_html=True,
    )


try:
    MODELS = load_models()
except Exception:
    LOGGER.exception("Could not load saved model pipelines")
    st.error("SleepLens could not load the saved research models.")
    st.info("Check that the deployment uses Python 3.13 and the pinned requirements in requirements.txt, especially scikit-learn 1.6.1 and CatBoost 1.2.10.")
    st.stop()

# Top navigation styled to match the supplied warm-cream / blush / sage and forest-green reference.
brand_col, nav_col, theme_col = st.columns([1.35, 6.2, 1.05], gap="small", vertical_alignment="center")
with brand_col:
    st.markdown(
        '<div class="sleep-brand"><div class="sleep-brand-main">🌙 SleepLens</div><div class="sleep-brand-sub">Explainable research</div></div>',
        unsafe_allow_html=True,
    )
with nav_col:
    selected_page = st.segmented_control(
        "Navigate", options=NAV_ITEMS, default=st.session_state["sleep_lens_page"],
        key="sleep_lens_page", label_visibility="collapsed", selection_mode="single",
    )
with theme_col:
    st.toggle("Dark", key="sleep_lens_dark_mode", help="Switch between warm light and forest-green dark themes.")

st.markdown('<div class="sleep-topline"></div>', unsafe_allow_html=True)
page = selected_page or st.session_state["sleep_lens_page"]

with st.sidebar:
    st.markdown("## 🌙 SleepLens")
    st.caption("Explainable student sleep & well-being research")
    st.markdown("---")
    st.markdown("**Research snapshot**")
    st.metric("Student responses", "466")
    st.metric("University labels", "39")
    st.caption("Academic demonstration only · Not a diagnostic tool")
    st.markdown("---")
    st.caption("The application does not save submitted form values or collect personal identifiers.")

if page == "Overview":
    render_overview()
elif page == "E1 Sleep":
    render_e1()
elif page == "E2 Short":
    render_e2()
elif page == "E3 Exhaustion":
    render_e3()
elif page == "SHAP":
    render_shap()
elif page == "Performance":
    render_performance()
else:
    render_about()

st.markdown("---")
st.caption("SleepLens · Explainable Machine Learning Research · Daffodil International University")
