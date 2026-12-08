"""CafeBundle — FP-Growth Market Basket Analysis · Cafe Pantai Raden Intan · Universitas Teknokrat Indonesia."""

from __future__ import annotations

import pandas as pd
import streamlit as st

st.set_page_config(page_title="CafeBundle · FP-Growth", page_icon="☕", layout="wide", initial_sidebar_state="expanded")

# Dashboard memakai parameter width="stretch" yang butuh Streamlit >= 1.50.
try:
    _v = tuple(int(x) for x in st.__version__.split(".")[:2])
except ValueError:
    _v = (99, 0)
if _v < (1, 50):
    st.error(f"Streamlit {st.__version__} terlalu lama. Jalankan: pip install -U \"streamlit>=1.50\" lalu start ulang.")
    st.stop()

import importlib.util as _iu
_missing = [m for m in ("plotly", "openpyxl", "xlsxwriter", "reportlab", "numpy") if _iu.find_spec(m) is None]
if _missing:
    st.error("Paket belum terpasang: " + ", ".join(_missing) + ". Jalankan di PowerShell: pip install -r requirements.txt, lalu start ulang.")
    st.stop()

from src.data import apply_filters, load_dataset  # noqa: E402
from src.mining import AnalysisContext, build_bundles, mine_itemsets, mine_rules  # noqa: E402
from src.pages_a import data_transaksi, eksplorasi, overview  # noqa: E402
from src.pages_b import (bundling, chatbot_page, fp_tree_page, frequent_itemsets, kombinasi, laporan,  # noqa: E402
                         rules_page)
from src.styles import inject_css, sidebar_brand, sidebar_label  # noqa: E402

PAGES = {
    "📊  Overview": overview,
    "🗃️  Data Transaksi": data_transaksi,
    "🔍  Eksplorasi Data": eksplorasi,
    "🧩  Frequent Itemsets": frequent_itemsets,
    "🌳  Visualisasi FP-Tree": fp_tree_page,
    "📐  Association Rules": rules_page,
    "🔗  Analisis Kombinasi Menu": kombinasi,
    "🎁  Rekomendasi Bundling": bundling,
    "🤖  AI Chatbot": chatbot_page,
    "📑  Laporan": laporan,
}
NEEDS_BUNDLE = {"📊  Overview", "🗃️  Data Transaksi", "🔍  Eksplorasi Data", "📑  Laporan"}

inject_css()
sidebar_brand()

sidebar_label("Navigasi")
page = st.sidebar.radio("Navigasi", list(PAGES), label_visibility="collapsed", key="nav")

# ---------------- sumber data ----------------
sidebar_label("Sumber Data")
with st.sidebar.expander("Dataset Excel", expanded=False):
    up = st.file_uploader("Ganti dataset (opsional, format kolom sama)", type=["xlsx"])
    st.caption("Default: data/Dataset_Penjualan_CafeBundle.xlsx")
try:
    bundle = load_dataset(up.getvalue() if up else None)
except Exception as e:  # noqa: BLE001
    st.error(f"Gagal memuat dataset: {e}")
    st.stop()
source_name = up.name if up else "Dataset_Penjualan_CafeBundle.xlsx"

# ---------------- filter ----------------
sidebar_label("Filter Data")
dmin, dmax = bundle.report["tgl_min"].date(), bundle.report["tgl_max"].date()
rng = st.sidebar.date_input("Periode transaksi", value=(dmin, dmax), min_value=dmin, max_value=dmax, format="DD/MM/YYYY")
start, end = (rng[0], rng[1]) if isinstance(rng, (tuple, list)) and len(rng) == 2 else (dmin, dmax)
all_cats = sorted(bundle.menu_info["Kategori"].unique())
cats = st.sidebar.multiselect("Kategori menu", all_cats, default=all_cats)
mode_label = st.sidebar.radio("Cakupan kategori", ["Transaksi yang memuat kategori", "Hanya item pada kategori"], horizontal=False,
                              help="Opsi pertama mempertahankan seluruh isi keranjang; opsi kedua membuang item di luar kategori terpilih.")
mode = "items" if mode_label.startswith("Hanya") else "tx"

# ---------------- parameter ----------------
sidebar_label("Parameter FP-Growth")
with st.sidebar.expander("Support, confidence & lift", expanded=True):
    min_sup = st.slider("Minimum support (%)", 0.10, 10.0, 0.50, 0.05, help="Proporsi minimum transaksi yang memuat itemset.") / 100
    max_len = st.slider("Maks. panjang itemset", 2, 5, 3)
    min_conf = st.slider("Minimum confidence (%)", 5, 100, 10, 5) / 100
    min_lift = st.slider("Minimum lift", 0.5, 5.0, 1.0, 0.1)
with st.sidebar.expander("Strategi Bundling (diskon usulan)"):
    d_hi = st.slider("Prioritas Tinggi (%)", 0, 30, 10)
    d_mid = st.slider("Prioritas Sedang (%)", 0, 30, 7)
    d_lo = st.slider("Uji Coba (%)", 0, 30, 5)
discounts = {"Tinggi": float(d_hi), "Sedang": float(d_mid), "Uji Coba": float(d_lo)}

if not cats:
    st.warning("Pilih minimal satu kategori menu pada sidebar.")
    st.stop()

fd = apply_filters(bundle, start, end, cats, mode)
if fd.n_tx == 0:
    st.warning("Tidak ada transaksi pada filter ini. Ubah periode atau kategori.")
    st.stop()

itemsets = mine_itemsets(fd.basket, min_sup, max_len)
rules = mine_rules(itemsets, fd.n_tx, min_conf, min_lift)
bundles = build_bundles(rules, bundle.menu_info, discounts)
ctx = AnalysisContext(fd, bundle.menu_info, min_sup, max_len, min_conf, min_lift, itemsets, rules, bundles, discounts, source_name)

st.sidebar.markdown("---")
st.sidebar.caption(f"✅ {fd.n_tx:,} transaksi · {len(itemsets)} itemsets · {len(rules)} rules".replace(",", "."))
st.sidebar.caption("© Universitas Teknokrat Indonesia")

fn = PAGES[page]
if page in NEEDS_BUNDLE:
    fn(ctx, bundle)
else:
    fn(ctx)
