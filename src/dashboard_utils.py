"""
Modular UI helpers, Lucide-style SVG icons, custom SaaS CSS, and cached loaders
for the SalesIQ Streamlit Dashboard.
"""

import os
import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = "models/best_sales_model.pkl"
CLEANED_DATA_PATH = "dataset/Advertising_cleaned.csv"
COMPARISON_PATH = "model_comparison.csv"
CORRELATION_PATH = "eda_correlation.csv"
PREDICTIONS_PATH = "predictions.csv"

# Crisp Lucide-style inline SVG icons (20x20 default)
ICONS = {
    "brand": '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="#60A5FA" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/></svg>',
    "overview": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="7" height="9" x="3" y="3" rx="1"/><rect width="7" height="5" x="14" y="3" rx="1"/><rect width="7" height="9" x="14" y="12" rx="1"/><rect width="7" height="5" x="3" y="16" rx="1"/></svg>',
    "prediction": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 20V10"/><path d="M18 20V4"/><path d="M6 20v-4"/></svg>',
    "performance": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
    "insights": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/></svg>',
    "about": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><path d="M12 16v-4"/><path d="M12 8h.01"/></svg>',
    "tv": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="20" height="15" x="2" y="7" rx="2" ry="2"/><polyline points="17 2 12 7 7 2"/></svg>',
    "radio": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4.9 19.1C1 15.2 1 8.8 4.9 4.9"/><path d="M7.8 16.2c-2.3-2.3-2.3-6.1 0-8.5"/><circle cx="12" cy="12" r="2"/><path d="M16.2 7.8c2.3 2.3 2.3 6.1 0 8.5"/><path d="M19.1 4.9C23 8.8 23 15.2 19.1 19.1"/></svg>',
    "newspaper": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 22h16a2 2 0 0 0 2-2V4a2 2 0 0 0-2-2H8a2 2 0 0 0-2 2v16a2 2 0 0 1-2 2Zm0 0a2 2 0 0 1-2-2v-9c0-1.1.9-2 2-2h2"/><path d="M18 14h-8"/><path d="M15 18h-5"/><path d="M10 6h8v4h-8V6Z"/></svg>',
    "database": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/></svg>',
    "cpu": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect width="16" height="16" x="4" y="4" rx="2"/><rect width="6" height="6" x="9" y="9" rx="1"/><path d="M15 2v2"/><path d="M15 20v2"/><path d="M2 15h2"/><path d="M2 9h2"/><path d="M20 15h2"/><path d="M20 9h2"/><path d="M9 2v2"/><path d="M9 20v2"/></svg>',
    "target": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/></svg>',
    "activity": '<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M22 12h-4l-3 9L9 3l-3 9H2"/></svg>',
}


@st.cache_resource
def load_model(path: str = MODEL_PATH):
    """Load the pre-trained Random Forest model from disk without retraining."""
    if not os.path.exists(path):
        return None
    return joblib.load(path)


@st.cache_data
def load_csv(path: str):
    """Safely load a CSV file if it exists."""
    if not os.path.exists(path):
        return None
    return pd.read_csv(path)


def inject_custom_css():
    """Inject modern SaaS analytics styling."""
    st.markdown(
        """
        <style>
        /* Global Typography & Off-white Canvas */
        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        }
        .stApp {
            background-color: #F8FAFC;
            color: #0F172A;
        }
        .block-container {
            padding-top: 2rem;
            padding-bottom: 2.5rem;
            max-width: 1200px;
        }

        /* Deep Navy Sidebar */
        [data-testid="stSidebar"] {
            background-color: #0F172A;
            border-right: 1px solid #1E293B;
        }
        [data-testid="stSidebar"] * {
            color: #E2E8F0;
        }
        [data-testid="stSidebar"] .stButton > button {
            width: 100%;
            justify-content: flex-start;
            background-color: transparent;
            color: #CBD5E1;
            border: 1px solid transparent;
            border-radius: 8px;
            padding: 0.6rem 0.9rem;
            font-weight: 500;
            text-align: left;
            transition: all 0.18s ease;
        }
        [data-testid="stSidebar"] .stButton > button:hover {
            background-color: #1E293B;
            color: #FFFFFF;
            border-color: #334155;
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: #2563EB;
            color: #FFFFFF;
            border-color: #2563EB;
            font-weight: 600;
            box-shadow: 0 2px 8px rgba(37, 99, 235, 0.35);
        }
        [data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8;
            border-color: #1D4ED8;
        }

        /* Brand Header in Sidebar */
        .sidebar-brand {
            display: flex;
            align-items: center;
            gap: 10px;
            padding: 0.25rem 0.25rem 1.25rem 0.25rem;
            border-bottom: 1px solid #1E293B;
            margin-bottom: 1rem;
        }
        .sidebar-brand-title {
            font-size: 1.25rem;
            font-weight: 700;
            color: #FFFFFF !important;
            letter-spacing: -0.02em;
            margin: 0;
        }
        .sidebar-brand-sub {
            font-size: 0.72rem;
            color: #94A3B8 !important;
            text-transform: uppercase;
            letter-spacing: 0.06em;
        }

        /* Page Header */
        .page-header {
            margin-bottom: 1.5rem;
        }
        .page-title {
            font-size: 1.85rem;
            font-weight: 700;
            color: #0F172A;
            letter-spacing: -0.02em;
            margin-bottom: 0.25rem;
        }
        .page-subtitle {
            font-size: 0.98rem;
            color: #475569;
            margin-top: 0;
        }

        /* SaaS White Cards */
        .saas-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 12px;
            padding: 1.25rem 1.4rem;
            box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
            height: 100%;
        }
        .saas-card:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 16px rgba(15, 23, 42, 0.07);
        }

        /* KPI Card */
        .kpi-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            margin-bottom: 0.65rem;
        }
        .kpi-label {
            font-size: 0.82rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
        }
        .kpi-icon-box {
            width: 34px;
            height: 34px;
            border-radius: 8px;
            background-color: #EFF6FF;
            display: flex;
            align-items: center;
            justify-content: center;
        }
        .kpi-value {
            font-size: 1.65rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.2;
            margin-bottom: 0.25rem;
        }
        .kpi-sub {
            font-size: 0.82rem;
            color: #64748B;
        }

        /* Channel Label Pill */
        .channel-header {
            display: flex;
            align-items: center;
            gap: 8px;
            font-weight: 600;
            font-size: 0.95rem;
            color: #0F172A;
            margin-bottom: 0.35rem;
        }

        /* Prediction Result Card */
        .result-card {
            background-color: #FFFFFF;
            border: 1px solid #BFDBFE;
            border-left: 5px solid #2563EB;
            border-radius: 12px;
            padding: 1.5rem;
            box-shadow: 0 4px 14px rgba(37, 99, 235, 0.08);
            margin-top: 1rem;
        }
        .result-label {
            font-size: 0.85rem;
            font-weight: 600;
            color: #2563EB;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            margin-bottom: 0.35rem;
        }
        .result-value {
            font-size: 2.35rem;
            font-weight: 700;
            color: #0F172A;
            line-height: 1.15;
            margin-bottom: 0.5rem;
        }
        .result-meta {
            font-size: 0.92rem;
            color: #475569;
        }

        /* Primary Action Button Hover */
        .stFormSubmitButton > button, .stButton > button[kind="primary"] {
            background-color: #2563EB;
            color: #FFFFFF;
            border: none;
            border-radius: 8px;
            padding: 0.55rem 1.25rem;
            font-weight: 600;
            transition: background-color 0.18s ease, transform 0.15s ease, box-shadow 0.18s ease;
        }
        .stFormSubmitButton > button:hover, .stButton > button[kind="primary"]:hover {
            background-color: #1D4ED8;
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
        }

        /* Disclaimer Box */
        .disclaimer-box {
            background-color: #F1F5F9;
            border-left: 4px solid #64748B;
            border-radius: 8px;
            padding: 1rem 1.2rem;
            color: #334155;
            font-size: 0.92rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str):
    """Render a consistent SaaS page header."""
    st.markdown(
        f"""
        <div class="page-header">
            <h1 class="page-title">{title}</h1>
            <p class="page-subtitle">{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str, icon_key: str):
    """Render a white KPI card with a Lucide icon."""
    icon_svg = ICONS.get(icon_key, "")
    st.markdown(
        f"""
        <div class="saas-card">
            <div class="kpi-header">
                <span class="kpi-label">{label}</span>
                <div class="kpi-icon-box">{icon_svg}</div>
            </div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
