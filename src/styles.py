"""Tema visual: palet biru-turquoise-ungu-orange-putih, CSS, logo, dan komponen HTML."""

from __future__ import annotations

import base64
import html
from functools import lru_cache
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
LOGO_PATH = ROOT / "assets" / "logo.png"

PALETTE = {
    "blue": "#2563EB", "indigo": "#4338CA", "turquoise": "#14B8A6", "cyan": "#06B6D4",
    "purple": "#7C3AED", "violet": "#A78BFA", "orange": "#F97316", "amber": "#FBBF24",
    "navy": "#0F1B3D", "ink": "#1E293B", "muted": "#64748B", "line": "#E5E9F2", "white": "#FFFFFF",
}
COLORWAY = ["#2563EB", "#14B8A6", "#7C3AED", "#F97316", "#06B6D4", "#A78BFA", "#FBBF24", "#4338CA",
            "#0D9488", "#EA580C", "#6366F1", "#38BDF8"]
SEQ_SCALE = [[0, "#E0F2FE"], [0.35, "#38BDF8"], [0.65, "#7C3AED"], [1, "#F97316"]]

pio.templates["cafebundle"] = go.layout.Template(layout=go.Layout(
    font=dict(family="Plus Jakarta Sans, Segoe UI, Roboto, sans-serif", color=PALETTE["ink"], size=12),
    colorway=COLORWAY, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    xaxis=dict(gridcolor="#EDF1F7", zerolinecolor="#E2E8F0", linecolor="#E2E8F0"),
    yaxis=dict(gridcolor="#EDF1F7", zerolinecolor="#E2E8F0", linecolor="#E2E8F0"),
    legend=dict(orientation="h", y=-0.2, bgcolor="rgba(0,0,0,0)"),
    margin=dict(l=10, r=10, t=40, b=10),
    hoverlabel=dict(bgcolor="white", font_size=12),
))
pio.templates.default = "cafebundle"


def style_fig(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, template="cafebundle")
    if title:
        fig.update_layout(title=dict(text=title, font=dict(size=15, color=PALETTE["navy"]), x=0.01))
    return fig


@lru_cache(maxsize=1)
def logo_uri() -> str:
    """Logo asli di-embed apa adanya (tanpa modifikasi warna/bentuk)."""
    if not LOGO_PATH.is_file():
        return ""
    return "data:image/png;base64," + base64.b64encode(LOGO_PATH.read_bytes()).decode()


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, .stDataFrame, button, input, textarea {
  font-family: 'Plus Jakarta Sans','Segoe UI',Roboto,sans-serif !important; }
.stApp { background: radial-gradient(1200px 500px at 85% -10%, rgba(124,58,237,.10), transparent 60%),
                     radial-gradient(900px 500px at -10% 0%, rgba(20,184,166,.10), transparent 55%), #F4F6FB; }
.block-container { padding-top: 1.4rem; padding-bottom: 3rem; max-width: 1380px; }
header[data-testid="stHeader"] { background: transparent; }

/* ---------- sidebar ---------- */
section[data-testid="stSidebar"] { background: linear-gradient(185deg,#0F1B3D 0%,#1B1F5E 55%,#3B1E7A 100%); }
section[data-testid="stSidebar"] * { color: #E8ECFA; }
section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.14); }
.sb-brand { display:flex; align-items:center; gap:12px; padding:6px 2px 14px 2px; }
.sb-logo { width:64px; height:64px; flex:0 0 64px; background:#fff; border-radius:16px; padding:5px;
           box-shadow:0 8px 22px rgba(0,0,0,.28); display:flex; align-items:center; justify-content:center; }
.sb-logo img { width:100%; height:100%; object-fit:contain; }
.sb-title { font-weight:800; font-size:1.22rem; line-height:1.1; color:#fff; letter-spacing:.2px; }
.sb-title span { color:#2DD4BF; }
.sb-sub { font-size:.68rem; color:#B8C2E8; margin-top:3px; line-height:1.25; }
.sb-label { font-size:.68rem; letter-spacing:1.4px; text-transform:uppercase; color:#8F9BD0; margin:14px 0 4px; font-weight:700; }
.st-key-nav div[role="radiogroup"] { gap:3px; }
.st-key-nav [data-testid="stRadioOption"] { padding:9px 12px; border-radius:11px; width:100%;
   transition: all .18s ease; border:1px solid transparent; cursor:pointer; }
.st-key-nav [data-testid="stRadioOption"]:hover { background: rgba(255,255,255,.09); }
.st-key-nav [data-testid="stRadioOption"] > div > div:first-child { display:none; }
.st-key-nav [data-testid="stRadioOption"][data-selected="true"] {
   background: linear-gradient(90deg,#7C3AED,#2563EB); border-color: rgba(255,255,255,.25);
   box-shadow: 0 6px 18px rgba(124,58,237,.45); }
.st-key-nav [data-testid="stRadioOption"] p { font-weight:600; font-size:.9rem; margin:0; color:#fff; }
section[data-testid="stSidebar"] [data-testid="stDateInputField"] * { color:#0F1B3D !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * { color:#334155 !important; }
section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button { background:#fff; }
section[data-testid="stSidebar"] .stExpander { border:1px solid rgba(255,255,255,.14); border-radius:12px; background: rgba(255,255,255,.04); }

/* ---------- hero ---------- */
.hero { position:relative; overflow:hidden; border-radius:24px; padding:26px 30px; margin-bottom:22px; color:#fff;
  background: linear-gradient(120deg,#1D4ED8 0%,#6D28D9 52%,#0D9488 120%);
  box-shadow:0 18px 44px rgba(76,29,149,.28); display:flex; gap:22px; align-items:center; flex-wrap:wrap; }
.hero:before { content:''; position:absolute; right:-80px; top:-90px; width:300px; height:300px; border-radius:50%;
  background: radial-gradient(circle, rgba(249,115,22,.55), transparent 65%); }
.hero:after { content:''; position:absolute; right:140px; bottom:-120px; width:260px; height:260px; border-radius:50%;
  background: radial-gradient(circle, rgba(45,212,191,.40), transparent 65%); }
.hero-logo { width:96px; height:96px; flex:0 0 96px; background:#fff; border-radius:24px; padding:8px; z-index:1;
  box-shadow:0 10px 28px rgba(0,0,0,.25); display:flex; align-items:center; justify-content:center; }
.hero-logo img { width:100%; height:100%; object-fit:contain; }
.hero-body { z-index:1; flex:1 1 420px; min-width:260px; }
.hero-tag { display:inline-block; font-size:.7rem; font-weight:700; letter-spacing:1.4px; text-transform:uppercase;
  background:rgba(255,255,255,.18); border:1px solid rgba(255,255,255,.3); padding:4px 12px; border-radius:999px; }
.hero h1 { color:#fff !important; font-size:clamp(1.05rem,1.9vw,1.55rem); line-height:1.3; font-weight:800; margin:10px 0 6px;
  padding:0; letter-spacing:-.2px; }
.hero p { margin:0; font-size:.88rem; color:#E3E9FF; }
.hero-chips { margin-top:12px; display:flex; flex-wrap:wrap; gap:8px; }
.chip { font-size:.74rem; font-weight:600; padding:5px 11px; border-radius:999px; background:rgba(255,255,255,.16);
  border:1px solid rgba(255,255,255,.28); }

/* ---------- section ---------- */
.sec { display:flex; align-items:center; gap:10px; margin:26px 0 12px; }
.sec .bar { width:6px; height:26px; border-radius:6px; background:linear-gradient(180deg,#F97316,#7C3AED); }
.sec h3 { margin:0; font-size:1.18rem; font-weight:800; color:#0F1B3D; padding:0; }
.sec small { color:#64748B; font-weight:500; margin-left:4px; }
.page-title { font-size:1.55rem; font-weight:800; color:#0F1B3D; margin:0 0 2px 0; }
.page-sub { color:#64748B; margin-bottom:14px; font-size:.92rem; }

/* ---------- KPI ---------- */
.kpi-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(190px,1fr)); gap:14px; margin-bottom:6px; }
.kpi-grid.fixed { grid-template-columns:repeat(var(--cols),minmax(0,1fr)); }
.kpi { background:#fff; border-radius:18px; padding:16px 18px; border:1px solid #E5E9F2; position:relative; overflow:hidden;
  box-shadow:0 6px 20px rgba(15,27,61,.06); transition:transform .18s ease, box-shadow .18s ease; }
.kpi:hover { transform:translateY(-3px); box-shadow:0 14px 30px rgba(15,27,61,.12); }
.kpi:before { content:''; position:absolute; left:0; top:0; height:100%; width:5px; background:var(--c); }
.kpi .ic { position:absolute; right:14px; top:12px; font-size:1.5rem; opacity:.9; }
.kpi .lb { font-size:.72rem; font-weight:700; letter-spacing:.9px; text-transform:uppercase; color:#64748B; }
.kpi .vl { font-size:1.65rem; font-weight:800; color:#0F1B3D; margin-top:4px; line-height:1.15; }
.kpi .sb { font-size:.75rem; color:#64748B; margin-top:3px; }

/* ---------- cards ---------- */
.card { background:#fff; border:1px solid #E5E9F2; border-radius:18px; padding:18px 20px; box-shadow:0 6px 20px rgba(15,27,61,.05); }
.bundle-grid { display:grid; grid-template-columns:repeat(auto-fit,minmax(300px,1fr)); gap:16px; }
.bcard { background:#fff; border-radius:20px; padding:18px 20px; border:1px solid #E5E9F2; position:relative; overflow:hidden;
  box-shadow:0 8px 24px rgba(15,27,61,.07); }
.bcard:before { content:''; position:absolute; inset:0 0 auto 0; height:6px; background:var(--c); }
.bcard .rk { font-size:.72rem; font-weight:800; letter-spacing:1px; color:var(--c); text-transform:uppercase; }
.bcard h4 { margin:6px 0 8px; font-size:1.02rem; font-weight:800; color:#0F1B3D; line-height:1.3; }
.badge { display:inline-block; font-size:.68rem; font-weight:700; padding:3px 10px; border-radius:999px; color:#fff; background:var(--c); }
.mrow { display:flex; gap:8px; margin:12px 0; flex-wrap:wrap; }
.m { flex:1 1 70px; background:#F4F6FB; border-radius:12px; padding:8px 10px; text-align:center; }
.m b { display:block; font-size:1rem; color:#0F1B3D; } .m span { font-size:.66rem; color:#64748B; text-transform:uppercase; letter-spacing:.6px; }
.bcard .pr { font-size:.85rem; color:#334155; } .bcard .pr s { color:#94A3B8; } .bcard .pr strong { color:#EA580C; font-size:1.05rem; }
.bcard .st { font-size:.8rem; color:#475569; margin-top:8px; line-height:1.45; }
.insight { background:linear-gradient(135deg,#EEF2FF,#F0FDFA); border:1px solid #DDE3F7; border-left:5px solid #7C3AED;
  border-radius:14px; padding:14px 18px; color:#1E293B; font-size:.92rem; line-height:1.55; }
.pill { display:inline-block; font-size:.74rem; font-weight:600; padding:4px 11px; border-radius:999px; margin:2px 6px 2px 0;
  background:#EEF2FF; color:#4338CA; border:1px solid #DDE3F7; }
.pill.o { background:#FFF3E8; color:#C2410C; border-color:#FED7AA; } .pill.t { background:#E6FBF7; color:#0F766E; border-color:#B6F0E4; }
.step { display:flex; gap:12px; align-items:flex-start; padding:10px 0; }
.step .n { flex:0 0 32px; height:32px; border-radius:50%; background:linear-gradient(135deg,#7C3AED,#2563EB); color:#fff;
  font-weight:800; display:flex; align-items:center; justify-content:center; font-size:.85rem; }
.step b { color:#0F1B3D; } .step span { color:#64748B; font-size:.85rem; display:block; }

/* ---------- widgets ---------- */
div[data-testid="stTabs"] button[role="tab"] { font-weight:700; }
div[data-testid="stTabs"] button[aria-selected="true"] { color:#7C3AED; }
div[data-testid="stPlotlyChart"], div[data-testid="stDataFrame"] { background:#fff; border-radius:16px; border:1px solid #E5E9F2;
  padding:6px; box-shadow:0 6px 18px rgba(15,27,61,.04); }
.stDownloadButton button, .stButton button { border-radius:12px; font-weight:700; border:1px solid #DDE3F7; }
.stDownloadButton button { background:linear-gradient(90deg,#7C3AED,#2563EB); color:#fff; border:none; }
.stDownloadButton button:hover { filter:brightness(1.08); color:#fff; }
div[data-testid="stChatMessage"] { background:#fff; border:1px solid #E5E9F2; border-radius:16px; box-shadow:0 4px 14px rgba(15,27,61,.04); }

@media (max-width: 1100px) { .kpi-grid.fixed { grid-template-columns:repeat(2,minmax(0,1fr)); } }
@media (max-width: 520px) { .kpi-grid.fixed { grid-template-columns:1fr; } }
@media (max-width: 768px) {
  .block-container { padding-left:.8rem; padding-right:.8rem; }
  .hero { padding:18px; } .hero-logo { width:72px; height:72px; flex-basis:72px; }
  .kpi .vl { font-size:1.35rem; }
}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x))


def sidebar_brand() -> None:
    img = f'<img src="{logo_uri()}" alt="Logo Universitas Teknokrat Indonesia"/>' if logo_uri() else ""
    st.sidebar.markdown(
        f'<div class="sb-brand"><div class="sb-logo">{img}</div><div><div class="sb-title">Cafe<span>Bundle</span></div>'
        f'<div class="sb-sub">Universitas Teknokrat Indonesia<br/>FP-Growth Market Basket</div></div></div>',
        unsafe_allow_html=True)


def sidebar_label(text: str) -> None:
    st.sidebar.markdown(f'<div class="sb-label">{esc(text)}</div>', unsafe_allow_html=True)


def hero(title: str, subtitle: str, chips: list[str]) -> None:
    img = f'<img src="{logo_uri()}" alt="Logo Universitas Teknokrat Indonesia"/>' if logo_uri() else ""
    chip_html = "".join(f'<span class="chip">{esc(c)}</span>' for c in chips)
    st.markdown(
        f'<div class="hero"><div class="hero-logo">{img}</div><div class="hero-body">'
        f'<span class="hero-tag">Business Intelligence · Data Mining</span><h1>{esc(title)}</h1>'
        f'<p>{esc(subtitle)}</p><div class="hero-chips">{chip_html}</div></div></div>', unsafe_allow_html=True)


def page_header(title: str, subtitle: str) -> None:
    st.markdown(f'<div class="page-title">{esc(title)}</div><div class="page-sub">{esc(subtitle)}</div>', unsafe_allow_html=True)


def section(title: str, hint: str = "") -> None:
    h = f"<small>{esc(hint)}</small>" if hint else ""
    st.markdown(f'<div class="sec"><div class="bar"></div><h3>{esc(title)}{h}</h3></div>', unsafe_allow_html=True)


def kpi_grid(items: list[tuple], cols: int | None = None) -> None:
    """items: (ikon, label, nilai, subteks, warna); cols = jumlah kolom tetap (opsional, responsif)."""
    cells = "".join(
        f'<div class="kpi" style="--c:{c}"><span class="ic">{ic}</span><div class="lb">{esc(lb)}</div>'
        f'<div class="vl">{esc(vl)}</div><div class="sb">{esc(sb)}</div></div>' for ic, lb, vl, sb, c in items)
    cls, style = ("kpi-grid fixed", f' style="--cols:{cols}"') if cols else ("kpi-grid", "")
    st.markdown(f'<div class="{cls}"{style}>{cells}</div>', unsafe_allow_html=True)


def insight(text_html: str) -> None:
    st.markdown(f'<div class="insight">{text_html}</div>', unsafe_allow_html=True)
