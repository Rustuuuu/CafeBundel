"""Pemuatan dataset, preprocessing, parsing menu & kuantitas, dan pembentukan transaction-item matrix."""

from __future__ import annotations

import io
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATASET = ROOT / "data" / "Dataset_Penjualan_CafeBundle.xlsx"

REQUIRED_COLUMNS = ["Nomor", "Tanggal", "Nama Pembeli", "Kategori", "Nama Menu & Jumlah", "Total Harga"]
ITEM_RE = re.compile(r"\s*(.+?)\s*\((\d+)\)\s*(?:,|$)")
DAY_NAMES = ["Senin", "Selasa", "Rabu", "Kamis", "Jumat", "Sabtu", "Minggu"]
MONTH_NAMES = {1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "Mei", 6: "Jun",
               7: "Jul", 8: "Agu", 9: "Sep", 10: "Okt", 11: "Nov", 12: "Des"}


def rupiah(value: float) -> str:
    """Format angka menjadi Rupiah (titik sebagai pemisah ribuan)."""
    try:
        return "Rp " + f"{int(round(float(value))):,}".replace(",", ".")
    except (TypeError, ValueError):
        return "-"


def parse_items(text: str) -> list[tuple[str, int]]:
    """Ubah 'Pempek (1), Americano (Hot) (2)' -> [('Pempek', 1), ('Americano (Hot)', 2)]."""
    merged: dict[str, int] = {}
    for m in ITEM_RE.finditer(str(text).strip()):
        name, qty = m.group(1).strip(), int(m.group(2))
        merged[name] = merged.get(name, 0) + qty
    return list(merged.items())


@dataclass
class DatasetBundle:
    raw: pd.DataFrame
    tx: pd.DataFrame
    lines: pd.DataFrame
    menu_info: pd.DataFrame
    report: dict = field(default_factory=dict)


@st.cache_data(show_spinner="Memuat dan memproses dataset…")
def load_dataset(source: bytes | str | None = None) -> DatasetBundle:
    """Baca Excel -> bersihkan -> parsing menu & jumlah -> tabel baris item (long format)."""
    if source is None:
        raw = pd.read_excel(DEFAULT_DATASET)
    elif isinstance(source, bytes):
        raw = pd.read_excel(io.BytesIO(source))
    else:
        raw = pd.read_excel(source)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing_cols:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing_cols)}")

    report: dict = {"baris_awal": len(raw)}
    df = raw[REQUIRED_COLUMNS].copy()
    df["Tanggal"] = pd.to_datetime(df["Tanggal"], errors="coerce")
    df["Total Harga"] = pd.to_numeric(df["Total Harga"], errors="coerce")
    for col in ["Nama Pembeli", "Kategori", "Nama Menu & Jumlah"]:
        df[col] = df[col].astype("string").str.strip()

    report["missing"] = {c: int(df[c].isna().sum()) for c in REQUIRED_COLUMNS}
    report["duplikat_nomor"] = int(df["Nomor"].duplicated().sum())
    report["duplikat_baris"] = int(df.drop(columns="Nomor").duplicated().sum())
    df = df.dropna(subset=["Nomor", "Tanggal", "Nama Menu & Jumlah"]).drop_duplicates("Nomor")
    df["Nomor"] = df["Nomor"].astype(int)
    df = df.sort_values("Nomor").reset_index(drop=True)

    # ---- parsing menu & kuantitas ----
    parsed = df["Nama Menu & Jumlah"].map(parse_items)
    rebuilt = parsed.map(lambda it: ", ".join(f"{n} ({q})" for n, q in it))
    mismatch = rebuilt != df["Nama Menu & Jumlah"].str.replace(r"\s+", " ", regex=True)
    report["parsing_gagal"] = int((parsed.map(len) == 0).sum())
    report["parsing_tidak_cocok"] = int(mismatch.sum())
    keep = parsed.map(len) > 0
    df = df[keep].reset_index(drop=True)
    parsed = parsed[keep].reset_index(drop=True)

    # ---- pemetaan menu -> kategori (dari pasangan urutan Kategori & Menu bila jumlahnya sama) ----
    votes: dict[str, Counter] = defaultdict(Counter)
    for items, cats in zip(parsed, df["Kategori"].fillna("").str.split(r",\s*")):
        if len(items) == len(cats):
            for (name, _), cat in zip(items, cats):
                votes[name][cat] += 1
    menu_cat = {m: c.most_common(1)[0][0] for m, c in votes.items()}
    all_menus = sorted({n for items in parsed for n, _ in items})
    for m in all_menus:
        menu_cat.setdefault(m, "Lainnya")

    # ---- harga satuan: diturunkan dari Total Harga via least squares (diverifikasi) ----
    menu_idx = {m: i for i, m in enumerate(all_menus)}
    Q = np.zeros((len(df), len(all_menus)))
    for r, items in enumerate(parsed):
        for n, q in items:
            Q[r, menu_idx[n]] = q
    y = df["Total Harga"].to_numpy(dtype=float)
    ok_rows = ~np.isnan(y)
    sol, *_ = np.linalg.lstsq(Q[ok_rows], y[ok_rows], rcond=None)
    prices = np.round(sol)
    resid = np.abs(Q[ok_rows] @ prices - y[ok_rows])
    exact = float((resid < 1).mean()) if resid.size else 0.0
    report["harga_satuan_valid_pct"] = exact * 100
    if exact < 0.999:  # tidak konsisten -> jangan pakai harga turunan
        prices = np.full(len(all_menus), np.nan)
    price_map = dict(zip(all_menus, prices))

    # ---- long format ----
    recs = []
    for nomor, tgl, items in zip(df["Nomor"], df["Tanggal"], parsed):
        for n, q in items:
            recs.append((nomor, tgl, n, menu_cat[n], q, price_map[n]))
    lines = pd.DataFrame(recs, columns=["Nomor", "Tanggal", "Menu", "Kategori", "Qty", "Harga Satuan"])
    lines["Subtotal"] = lines["Qty"] * lines["Harga Satuan"]
    lines["Hari"] = pd.Categorical(lines["Tanggal"].dt.dayofweek.map(dict(enumerate(DAY_NAMES))),
                                   categories=DAY_NAMES, ordered=True)

    df["Items"] = [[n for n, _ in it] for it in parsed]
    df["Jumlah Menu"] = df["Items"].map(len)
    df["Total Qty"] = [sum(q for _, q in it) for it in parsed]
    df["Hari"] = pd.Categorical(df["Tanggal"].dt.dayofweek.map(dict(enumerate(DAY_NAMES))),
                                categories=DAY_NAMES, ordered=True)

    menu_info = (lines.groupby(["Menu", "Kategori"], as_index=False)
                 .agg(Harga=("Harga Satuan", "first"), Transaksi=("Nomor", "nunique"), Qty=("Qty", "sum")))
    report.update(
        baris_akhir=len(df), menu_unik=len(all_menus), kategori_unik=int(menu_info["Kategori"].nunique()),
        tgl_min=df["Tanggal"].min(), tgl_max=df["Tanggal"].max(),
        total_harga_cocok=bool(exact >= 0.999),
    )
    return DatasetBundle(raw=raw, tx=df, lines=lines, menu_info=menu_info, report=report)


@dataclass
class FilteredData:
    lines: pd.DataFrame
    tx: pd.DataFrame
    basket: pd.DataFrame  # transaction-item matrix (bool), index = Nomor
    start: pd.Timestamp
    end: pd.Timestamp
    categories: list[str]
    mode: str

    @property
    def n_tx(self) -> int:
        return len(self.basket)


def apply_filters(b: DatasetBundle, start, end, categories: list[str], mode: str) -> FilteredData:
    """Filter periode & kategori lalu bentuk transaction-item matrix (Nomor x Menu)."""
    lines = b.lines[(b.lines["Tanggal"] >= pd.Timestamp(start)) & (b.lines["Tanggal"] <= pd.Timestamp(end))]
    in_cat = lines["Kategori"].isin(categories)
    if mode == "items":   # hanya item pada kategori terpilih
        lines = lines[in_cat]
    else:                 # transaksi yang memuat minimal satu kategori terpilih
        ids = lines.loc[in_cat, "Nomor"].unique()
        lines = lines[lines["Nomor"].isin(ids)]
    lines = lines.reset_index(drop=True)

    agg = lines.groupby("Nomor").agg(**{
        "Jumlah Menu": ("Menu", "nunique"), "Total Qty": ("Qty", "sum"), "Total Harga Terfilter": ("Subtotal", "sum"),
    })
    static = b.tx[["Nomor", "Tanggal", "Hari", "Nama Pembeli", "Kategori", "Nama Menu & Jumlah", "Total Harga"]]
    tx = static.merge(agg, left_on="Nomor", right_index=True, how="inner").reset_index(drop=True)
    if lines.empty:
        basket = pd.DataFrame(dtype=bool)
    else:
        basket = pd.crosstab(lines["Nomor"], lines["Menu"]).gt(0)
        basket.columns.name = None
    return FilteredData(lines, tx, basket, pd.Timestamp(start), pd.Timestamp(end), list(categories), mode)
