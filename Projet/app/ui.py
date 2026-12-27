"""Charte graphique du tableau de bord : CSS, en-têtes, cartes KPI, thème des graphiques."""
from __future__ import annotations

import html

import altair as alt
import streamlit as st

# Palette (bleu nuit + bleu signalisation + couleurs de feu tricolore pour les états)
NAVY = "#0B1220"
PRIMARY = "#2563EB"
INK = "#0F172A"
MUTED = "#64748B"
BORDER = "#E2E8F0"
GREEN, AMBER, RED = "#16A34A", "#D97706", "#DC2626"
CLASS_COLORS = {"voiture": "#2563EB", "moto": "#0EA5E9", "bus": "#F59E0B", "camion": "#7C3AED",
                "triporteur": "#10B981", "vehicule": "#64748B"}
CATEGORICAL = ["#2563EB", "#F59E0B", "#7C3AED", "#0EA5E9", "#10B981", "#EF4444", "#64748B"]

CSS = f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stText, button, input, textarea, select {{
  font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif !important;
}}
#MainMenu, footer, [data-testid="stDecoration"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1400px; }}

/* ---------- barre latérale ---------- */
[data-testid="stSidebar"] {{ background: linear-gradient(180deg, {NAVY} 0%, #111B2E 100%); border-right: 0; }}
[data-testid="stSidebar"] * {{ color: #CBD5E1; }}
[data-testid="stSidebarContent"] {{ display:flex; flex-direction:column; }}
[data-testid="stSidebarHeader"] {{ order:0; }}
[data-testid="stSidebarUserContent"] {{ order:1; padding-bottom: .2rem; padding-top: 0; }}
[data-testid="stSidebarNav"] {{ border-top:1px solid rgba(255,255,255,.08); padding-top:.6rem; margin-top:.2rem; }}
[data-testid="stSidebarNav"] {{ order:2; }}
[data-testid="stSidebarNav"] a {{ border-radius: 10px; margin: 2px 8px; padding: 6px 10px; }}
[data-testid="stSidebarNav"] a:hover {{ background: rgba(255,255,255,.06); }}
[data-testid="stSidebarNav"] a[aria-current="page"] {{ background: rgba(37,99,235,.22); }}
[data-testid="stSidebarNav"] a[aria-current="page"] span {{ color: #FFFFFF !important; font-weight: 600; }}
[data-testid="stSidebarNavSeparator"] {{ border-color: rgba(255,255,255,.08); }}
.brand {{ display:flex; align-items:center; gap:.7rem; padding: .3rem .2rem 1rem .2rem; }}
.brand-logo {{ width:40px; height:40px; border-radius:11px; display:grid; place-items:center;
  background: linear-gradient(135deg, {PRIMARY}, #7C3AED); font-size:1.25rem; box-shadow: 0 6px 18px rgba(37,99,235,.35); }}
.brand-title {{ color:#FFFFFF !important; font-weight:700; font-size:1.02rem; line-height:1.15; }}
.brand-sub {{ color:#94A3B8 !important; font-size:.75rem; }}
.side-status {{ font-size:.78rem; padding:.55rem .7rem; border-radius:10px; background: rgba(255,255,255,.05);
  border:1px solid rgba(255,255,255,.07); margin-top:.4rem; }}
.dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }}

/* ---------- en-tête de page ---------- */
.hero {{ background: linear-gradient(120deg, {NAVY} 0%, #1E3A8A 55%, {PRIMARY} 100%);
  border-radius: 18px; padding: 1.5rem 1.8rem; margin-bottom: 1.4rem; color: #FFFFFF;
  box-shadow: 0 10px 30px rgba(15,23,42,.18); position: relative; overflow: hidden; }}
.hero:after {{ content:""; position:absolute; right:-60px; top:-60px; width:240px; height:240px; border-radius:50%;
  background: radial-gradient(circle, rgba(255,255,255,.16), transparent 70%); }}
.hero .eyebrow {{ text-transform: uppercase; letter-spacing: .12em; font-size: .72rem; color: #BFDBFE; font-weight:600; }}
.hero h1 {{ color:#FFFFFF; font-size: 1.75rem; font-weight: 800; margin: .25rem 0 .35rem 0; padding:0; }}
.hero p {{ color:#DBEAFE; margin:0; font-size:.95rem; max-width: 850px; }}
.chips {{ margin-top:.8rem; display:flex; flex-wrap:wrap; gap:.4rem; }}
.chip {{ font-size:.72rem; font-weight:600; padding:.22rem .6rem; border-radius:999px;
  background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22); color:#FFFFFF; }}

/* ---------- cartes ---------- */
.kpi {{ background:#FFFFFF; border:1px solid {BORDER}; border-radius:14px; padding:1rem 1.1rem;
  box-shadow: 0 1px 2px rgba(15,23,42,.04); height:100%; }}
.kpi-top {{ display:flex; justify-content:space-between; align-items:center; }}
.kpi-label {{ color:{MUTED}; font-size:.78rem; font-weight:600; text-transform:uppercase; letter-spacing:.04em; }}
.kpi-icon {{ width:34px; height:34px; border-radius:10px; display:grid; place-items:center; font-size:1rem; }}
.kpi-value {{ color:{INK}; font-size:1.75rem; font-weight:800; margin-top:.35rem; line-height:1.1; }}
.kpi-help {{ color:{MUTED}; font-size:.78rem; margin-top:.2rem; }}
.section {{ display:flex; align-items:center; gap:.55rem; margin: 1.6rem 0 .7rem 0; }}
.section h3 {{ font-size:1.08rem; font-weight:700; color:{INK}; margin:0; padding:0; }}
.section .bar {{ width:4px; height:20px; border-radius:4px; background:{PRIMARY}; }}
.section .sub {{ color:{MUTED}; font-size:.85rem; }}
.card {{ background:#FFFFFF; border:1px solid {BORDER}; border-radius:14px; padding:1.1rem 1.2rem; }}
.step {{ background:#FFFFFF; border:1px solid {BORDER}; border-radius:14px; padding:1rem; height:100%; }}
.step .n {{ width:28px; height:28px; border-radius:8px; background:#EFF6FF; color:{PRIMARY}; font-weight:800;
  display:grid; place-items:center; font-size:.85rem; margin-bottom:.5rem; }}
.step b {{ color:{INK}; }} .step p {{ color:{MUTED}; font-size:.84rem; margin:.25rem 0 0 0; }}
.badge {{ display:inline-block; font-size:.72rem; font-weight:700; padding:.15rem .55rem; border-radius:999px; }}
.badge-ok {{ background:#DCFCE7; color:#166534; }} .badge-ko {{ background:#FEE2E2; color:#991B1B; }}
.badge-na {{ background:#F1F5F9; color:#475569; }} .badge-info {{ background:#DBEAFE; color:#1E40AF; }}
.src {{ font-size:.8rem; color:{MUTED}; border-left:3px solid {BORDER}; padding:.3rem .6rem; margin:.3rem 0; }}
.src b {{ color:{INK}; }}

/* ---------- widgets ---------- */
div[data-testid="stMetric"] {{ background:#FFFFFF; border:1px solid {BORDER}; border-radius:14px; padding:.8rem 1rem; }}
.stButton > button, .stDownloadButton > button {{ border-radius:10px; font-weight:600; }}
.stButton > button[kind="primary"] {{ box-shadow: 0 6px 16px rgba(37,99,235,.28); }}
[data-testid="stExpander"] {{ background:#FFFFFF; border-radius:12px; border:1px solid {BORDER}; }}
[data-testid="stDataFrame"] {{ border-radius:12px; overflow:hidden; border:1px solid {BORDER}; }}
[data-testid="stChatMessage"] {{ background:#FFFFFF; border:1px solid {BORDER}; border-radius:14px; padding: .8rem 1rem; }}
[data-testid="stFileUploaderDropzone"] {{ border-radius:12px; }}
.stTabs [data-baseweb="tab-list"] {{ gap: .3rem; }}
.stTabs [data-baseweb="tab"] {{ border-radius: 10px 10px 0 0; padding: .4rem 1rem; font-weight:600; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def hero(eyebrow: str, title: str, subtitle: str, chips: list[str] | None = None) -> None:
    c = "".join(f'<span class="chip">{esc(t)}</span>' for t in (chips or []))
    st.markdown(f'<div class="hero"><div class="eyebrow">{esc(eyebrow)}</div><h1>{esc(title)}</h1>'
                f'<p>{esc(subtitle)}</p>{f"<div class=chips>{c}</div>" if c else ""}</div>',
                unsafe_allow_html=True)


def section(title: str, sub: str = "") -> None:
    st.markdown(f'<div class="section"><span class="bar"></span><h3>{esc(title)}</h3>'
                f'<span class="sub">{esc(sub)}</span></div>', unsafe_allow_html=True)


def kpi(col, label: str, value, icon: str = "", help: str = "", tint: str = PRIMARY) -> None:
    col.markdown(
        f'<div class="kpi"><div class="kpi-top"><span class="kpi-label">{esc(label)}</span>'
        f'<span class="kpi-icon" style="background:{tint}1A;color:{tint}">{icon}</span></div>'
        f'<div class="kpi-value">{esc(value)}</div>'
        f'<div class="kpi-help">{esc(help)}</div></div>', unsafe_allow_html=True)


def badge(text: str, kind: str = "info") -> str:
    return f'<span class="badge badge-{kind}">{esc(text)}</span>'


def steps(items: list[tuple[str, str]]) -> None:
    cols = st.columns(len(items))
    for i, (col, (t, d)) in enumerate(zip(cols, items), 1):
        col.markdown(f'<div class="step"><div class="n">{i}</div><b>{esc(t)}</b><p>{esc(d)}</p></div>',
                     unsafe_allow_html=True)


def sidebar_brand(status_html: str = "") -> None:
    with st.sidebar:
        st.markdown('<div class="brand"><div class="brand-logo">🚦</div><div>'
                    '<div class="brand-title">TrafficVision AI</div>'
                    '<div class="brand-sub">Comptage · Vitesse · Feu rouge</div></div></div>',
                    unsafe_allow_html=True)
        if status_html:
            st.markdown(status_html, unsafe_allow_html=True)


def style_chart(chart: alt.TopLevelMixin, height: int | None = None):
    """Applique la charte (police, axes discrets, palette) à un graphique Altair."""
    if height:
        chart = chart.properties(height=height)
    return (chart.configure(font="Inter, system-ui, sans-serif", background="transparent")
            .configure_view(stroke=None)
            .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor="#EEF2F7", domainColor=BORDER,
                            tickColor=BORDER, labelFontSize=11, titleFontSize=11, titleFontWeight=600)
            .configure_legend(labelColor=INK, titleColor=MUTED, orient="bottom", labelFontSize=11)
            .configure_header(labelColor=INK, labelFontWeight=600, labelFontSize=12, titleColor=MUTED)
            .configure_range(category=CATEGORICAL))


def class_scale(classes) -> alt.Scale:
    classes = list(classes)
    return alt.Scale(domain=classes, range=[CLASS_COLORS.get(c, CATEGORICAL[i % len(CATEGORICAL)])
                                            for i, c in enumerate(classes)])
