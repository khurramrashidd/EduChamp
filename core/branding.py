"""Ibtidaa Tech brand constants, SDG colours and page CSS."""
from __future__ import annotations

APP_VERSION = "2.0.0"
APP_NAME = "EduChampion"
COMPANY = "Ibtidaa Tech"
COMPANY_TAGLINE = "From Beginning to Impact"
COMPANY_EMAIL = "ibtidaatech@gmail.com"
COMPANY_SITE = "https://ibtidaatech.com"
DEVELOPER = "Khurram Rashid"
APP_URL = "https://educhamp.streamlit.app"
SOURCE_URL = "https://github.com/khurramrashidd/EduChamp"

BRAND = {
    "primary": "#0F4784",   # Ibtidaa navy (from the company logo)
    "primary_dark": "#0A3361",
    "accent": "#F2A93B",    # Ibtidaa amber
    "green": "#2E8B57",     # positive / low-risk accent
    "bg": "#F6F8FC",        # ibtidaatech.com theme colour
    "card": "#FFFFFF",
    "ink": "#14231F",
    "muted": "#5B6B7A",
    "border": "#E3E8F0",
}

# Official UN SDG colours - used only as accents.
SDG = {
    4: {"color": "#C5192D", "key": "sdg4"},
    9: {"color": "#FD6925", "key": "sdg9"},
    10: {"color": "#DD1367", "key": "sdg10"},
    13: {"color": "#3F7E44", "key": "sdg13"},
}
CORE_SDGS = (4, 10)
SUPPORTING_SDGS = (13, 9)
SDG_URL = "https://sdgs.un.org/goals/goal{n}"


def css(rtl: bool = False) -> str:
    b = BRAND
    rtl_css = """
    [data-testid="stMain"] .stMarkdown, [data-testid="stMain"] h1, [data-testid="stMain"] h2,
    [data-testid="stMain"] h3, [data-testid="stMain"] p, [data-testid="stMain"] li,
    [data-testid="stMain"] [data-testid="stCaptionContainer"], [data-testid="stSidebar"] .stMarkdown,
    [data-testid="stWidgetLabel"], .as-card, .as-hero, .as-footer {
        direction: rtl; text-align: right;
        font-family: 'Noto Nastaliq Urdu', 'Noto Naskh Arabic', 'Jameel Noori Nastaleeq', serif;
        line-height: 2.0;
    }
    """ if rtl else ""
    return f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu:wght@400;600&family=Noto+Sans+Devanagari:wght@400;600&display=swap');
:root {{ --as-primary:{b['primary']}; --as-accent:{b['accent']}; --as-ink:{b['ink']}; }}
.block-container {{ padding-top: 3.2rem; padding-bottom: 1rem; max-width: 1250px; }}
html, body, [class*="css"] {{ font-family: 'Inter', 'Segoe UI', 'Noto Sans Devanagari', sans-serif; }}
.as-header {{
    display:flex; align-items:center; gap:14px; padding:14px 20px; margin-bottom:14px;
    background: linear-gradient(110deg, {b['primary']} 0%, {b['primary_dark']} 70%, #123f2c 100%);
    border-radius:16px; color:#fff; box-shadow:0 6px 20px rgba(15,71,132,.18);
}}
.as-header .t1 {{ font-size:1.45rem; font-weight:700; letter-spacing:.2px; line-height:1.2; }}
.as-header .t2 {{ font-size:.88rem; opacity:.9; }}
.as-header .pill {{
    margin-left:auto; background:{b['accent']}; color:#1b1300; font-weight:600; font-size:.78rem;
    padding:5px 12px; border-radius:999px; white-space:nowrap;
}}
.as-spectrum {{ height:4px; border-radius:4px; margin:-8px 0 16px 0;
    background:linear-gradient(90deg,#6a00ff,#0066ff,#00b3b3,#2ecc40,#ffdc00,#ff851b,#ff4136,#85144b); }}
.as-card {{
    background:{b['card']}; border:1px solid {b['border']}; border-radius:14px; padding:16px 18px;
    box-shadow:0 1px 3px rgba(16,24,40,.05); height:100%;
}}
.as-card h4 {{ margin:0 0 6px 0; color:{b['primary']}; font-size:1.02rem; }}
.as-card p {{ margin:0; color:{b['muted']}; font-size:.92rem; }}
.as-hero {{
    background: radial-gradient(1200px 300px at 0% 0%, #e8f1fb 0%, {b['bg']} 60%);
    border:1px solid {b['border']}; border-radius:18px; padding:26px 28px; margin-bottom:10px;
}}
.as-hero h1 {{ color:{b['primary']}; font-size:1.9rem; line-height:1.25; margin:0 0 10px 0; }}
.as-hero p {{ color:{b['ink']}; font-size:1.02rem; margin:0; }}
.as-sdg {{
    display:inline-flex; align-items:center; gap:8px; padding:6px 12px 6px 6px; margin:3px 6px 3px 0;
    border-radius:999px; background:#fff; border:1px solid {b['border']}; font-size:.86rem;
    color:{b['ink']}; text-decoration:none;
}}
.as-sdg, .as-sdg:hover, .as-sdg * {{ text-decoration:none !important; }}
.as-sdg b {{ color:#fff; border-radius:999px; padding:2px 9px; font-size:.8rem; }}
.as-sdg-card {{ border-left:6px solid var(--c); }}
.as-footer {{
    margin-top:28px; padding:14px 4px 4px 4px; border-top:1px solid {b['border']};
    color:{b['muted']}; font-size:.84rem; text-align:center;
}}
.as-footer a {{ color:{b['primary']}; text-decoration:none; }}
div[data-testid="stMetric"] {{
    background:#fff; border:1px solid {b['border']}; border-radius:12px; padding:10px 14px;
}}
[data-testid="stMetricValue"], [data-testid="stMetricValue"] * {{
    color:{b['primary']}; font-size:1.45rem !important; overflow:visible !important; text-overflow:clip !important; }}
div[data-testid="stMetricLabel"] p {{ font-size:.82rem; }}
{rtl_css}
</style>
"""


LOGO_SVG = """<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">
  <rect x="2" y="2" width="60" height="60" rx="14" fill="#0F4784"/>
  <rect x="13" y="38" width="7" height="14" rx="2" fill="#58B368"/>
  <rect x="24" y="32" width="7" height="20" rx="2" fill="#7CC47F"/>
  <rect x="35" y="26" width="7" height="26" rx="2" fill="#A7D9A0"/>
  <path d="M32 9 L54 18 L32 27 L10 18 Z" fill="#FFFFFF"/>
  <path d="M20 21.5 V27 C20 30 44 30 44 27 V21.5 L32 26.5 Z" fill="#DCE6F2"/>
  <path d="M52 18.5 V28" stroke="#F2A93B" stroke-width="2.2" stroke-linecap="round"/>
  <circle cx="52" cy="30" r="2.6" fill="#F2A93B"/>
  <path d="M49 44 l2.2 4.4 4.8 .7 -3.5 3.4 .8 4.8 -4.3 -2.3 -4.3 2.3 .8 -4.8 -3.5 -3.4 4.8 -.7 Z" fill="#F2A93B"/>
</svg>"""
