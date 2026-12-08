"""Komponen HTML bersama (kartu bundling)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from .data import rupiah
from .styles import esc

PRIORITY_COLOR = {"Tinggi": "#F97316", "Sedang": "#7C3AED", "Uji Coba": "#14B8A6"}


def bundle_cards(df: pd.DataFrame, n: int = 6) -> None:
    cards = []
    for _, x in df.head(n).iterrows():
        c = PRIORITY_COLOR.get(x["Prioritas"], "#2563EB")
        cards.append(
            f'<div class="bcard" style="--c:{c}"><div class="rk">#{int(x["Peringkat"])} · Prioritas {esc(x["Prioritas"])}</div>'
            f'<h4>{esc(x["Menu Paket"])}</h4><span class="badge">{esc(x["Nama Paket"].split(":")[0])}</span>'
            f'<div class="mrow"><div class="m"><b>{int(x["Jumlah Transaksi"])}</b><span>Transaksi</span></div>'
            f'<div class="m"><b>{x["Confidence"]*100:.0f}%</b><span>Confidence</span></div>'
            f'<div class="m"><b>{x["Lift"]:.1f}</b><span>Lift</span></div></div>'
            f'<div class="pr"><s>{rupiah(x["Harga Normal"])}</s> → <strong>{rupiah(x["Harga Paket"])}</strong> '
            f'<span style="color:#64748B">(hemat {x["Diskon (%)"]:.0f}%)</span></div>'
            f'<div class="st">{esc(x["Strategi Promosi"])}</div></div>')
    st.markdown(f'<div class="bundle-grid">{"".join(cards)}</div>', unsafe_allow_html=True)
