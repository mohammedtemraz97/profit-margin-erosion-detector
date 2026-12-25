"""Visual foundation for the dashboard: text direction and typography only.

Injects CSS and nothing else. It creates no widgets, computes no values, and
loads no external resources. Fonts are local or system fallbacks only.
"""

import streamlit as st

_ARABIC_FONTS = "'Noto Sans Arabic', 'Segoe UI', Tahoma, Arial, sans-serif"
_LATIN_FONTS = "'Segoe UI', Roboto, Helvetica, Arial, sans-serif"


def inject_theme(lang):
    direction = 'rtl' if lang == 'ar' else 'ltr'
    alignment = 'right' if lang == 'ar' else 'left'
    font = _ARABIC_FONTS if lang == 'ar' else _LATIN_FONTS
    st.markdown(f'''<style>
.stApp, [data-testid="stSidebar"], [data-testid="stMarkdownContainer"], [data-testid="stDataFrame"], [data-testid="stMetric"] {{ direction: {direction}; text-align: {alignment}; }}
.stApp {{ font-family: {font}; }}
h1, h2, h3 {{ font-weight: 500; }}
[data-testid="stMetric"] {{ border: 1px solid rgba(128, 128, 128, 0.25); border-radius: 12px; padding: 0.75rem 1rem; }}
[data-testid="stMetricValue"] {{ direction: ltr; text-align: {alignment}; font-size: clamp(0.95rem, 1.4vw, 1.35rem); }}
[data-testid="stTextInput"] input {{ direction: {direction}; text-align: {alignment}; }}
[data-testid="stPlotlyChart"], .js-plotly-plot {{ direction: ltr; text-align: left; }}
</style>''', unsafe_allow_html=True)
