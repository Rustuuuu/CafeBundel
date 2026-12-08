"""Halaman: Overview, Data Transaksi, Eksplorasi Data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from .components import bundle_cards
from .data import DatasetBundle, rupiah
from .mining import AnalysisContext, pair_matrix
from .styles import COLORWAY, PALETTE, SEQ_SCALE, hero, insight, kpi_grid, page_header, section, style_fig

TITLE = ("CafeBundle: Penerapan Algoritma FP-Growth untuk Menemukan Pola Kombinasi Pembelian Menu "
         "sebagai Rekomendasi Bundling pada Cafe Pantai Raden Intan")


def chart(fig, key: str | None = None):
    st.plotly_chart(fig, width="stretch", key=key, config={"displaylogo": False})


def overview(ctx: AnalysisContext, b: DatasetBundle) -> None:
    fd = ctx.fd
    L, tx = fd.lines, fd.tx
    hero(TITLE, "Dashboard Business Intelligence & Data Mining · Cafe Pantai Raden Intan · Universitas Teknokrat Indonesia",
         [f"{fd.n_tx:,} transaksi".replace(",", "."), f"{L['Menu'].nunique()} menu unik", f"{L['Kategori'].nunique()} kategori",
          f"{fd.start:%d %b %Y} – {fd.end:%d %b %Y}"])
    rev = L["Subtotal"].sum()
    kpi_grid([
        ("🧾", "Total Transaksi", f"{fd.n_tx:,}".replace(",", "."), "ID transaksi = Nomor", PALETTE["blue"]),
        ("🍽️", "Menu Unik", L["Menu"].nunique(), f"{L['Kategori'].nunique()} kategori menu", PALETTE["turquoise"]),
        ("💰", "Total Omzet", rupiah(rev), f"Rata-rata {rupiah(rev / max(fd.n_tx, 1))}/transaksi", PALETTE["orange"]),
        ("🛍️", "Item Terjual", f"{int(L['Qty'].sum()):,}".replace(",", "."), f"{tx['Jumlah Menu'].mean():.2f} menu berbeda/transaksi", PALETTE["purple"]),
        ("🔗", "Frequent Itemsets", len(ctx.itemsets), f"min support {ctx.min_support * 100:.2f}%", PALETTE["indigo"]),
        ("📐", "Association Rules", len(ctx.rules), f"conf ≥ {ctx.min_conf * 100:.0f}%, lift ≥ {ctx.min_lift:.1f}", PALETTE["cyan"]),
    ], cols=3)

    section("Tren & Komposisi Penjualan")
    c1, c2 = st.columns([1.6, 1])
    with c1:
        daily = tx.groupby("Tanggal").size().rename("Transaksi").reset_index()
        daily["Rata-rata 7 hari"] = daily["Transaksi"].rolling(7, min_periods=1).mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=daily["Tanggal"], y=daily["Transaksi"], name="Transaksi harian", mode="lines",
                                 line=dict(color=PALETTE["blue"], width=1.6), fill="tozeroy", fillcolor="rgba(37,99,235,.10)"))
        fig.add_trace(go.Scatter(x=daily["Tanggal"], y=daily["Rata-rata 7 hari"], name="Rata-rata 7 hari",
                                 line=dict(color=PALETTE["orange"], width=3)))
        chart(style_fig(fig, 360, "Jumlah transaksi per hari"), "ov_daily")
    with c2:
        cat = L.groupby("Kategori")["Qty"].sum().reset_index()
        fig = px.pie(cat, names="Kategori", values="Qty", hole=0.58, color_discrete_sequence=COLORWAY)
        fig.update_traces(textinfo="percent", textfont_size=11, marker=dict(line=dict(color="white", width=2)))
        chart(style_fig(fig, 360, "Komposisi kuantitas per kategori"), "ov_cat")

    c3, c4 = st.columns([1.3, 1])
    with c3:
        top = L.groupby("Menu")["Nomor"].nunique().sort_values(ascending=False).head(10).reset_index(name="Transaksi")
        fig = px.bar(top[::-1], x="Transaksi", y="Menu", orientation="h", color="Transaksi", color_continuous_scale=SEQ_SCALE)
        fig.update_coloraxes(showscale=False)
        chart(style_fig(fig, 380, "10 menu paling sering dibeli"), "ov_top")
    with c4:
        bs = tx["Jumlah Menu"].value_counts().sort_index().reset_index()
        bs.columns = ["Menu berbeda per transaksi", "Transaksi"]
        fig = px.bar(bs, x="Menu berbeda per transaksi", y="Transaksi", text="Transaksi", color_discrete_sequence=[PALETTE["turquoise"]])
        fig.update_traces(textposition="outside")
        fig.update_xaxes(type="category")
        chart(style_fig(fig, 380, "Ukuran keranjang belanja"), "ov_basket")

    section("Ringkasan Hasil FP-Growth", "mengikuti parameter pada sidebar")
    if ctx.rules.empty:
        insight("Belum ada aturan asosiasi yang lolos ambang. Turunkan <b>minimum support</b> atau <b>minimum confidence</b> pada sidebar.")
    else:
        r0 = ctx.rules.iloc[0]
        hi = int((ctx.bundles["Prioritas"] == "Tinggi").sum())
        insight(f"Aturan dengan <b>lift tertinggi</b>: <b>{r0['Aturan']}</b> — lift <b>{r0['Lift']:.2f}</b>, confidence "
                f"<b>{r0['Confidence'] * 100:.1f}%</b>, muncul pada <b>{int(r0['Jumlah Transaksi'])}</b> transaksi. "
                f"Terdapat <b>{hi}</b> rekomendasi bundling berprioritas tinggi dari {len(ctx.bundles)} kandidat.")
        st.write("")
        bundle_cards(ctx.bundles, 3)

    section("Alur Metodologi")
    steps = [("Data Understanding & Preprocessing", "Validasi 3.000 transaksi, tipe data, duplikat, nilai kosong."),
             ("Parsing Menu & Kuantitas", "Kolom 'Nama Menu & Jumlah' dipecah menjadi menu + qty."),
             ("Transaction-Item Matrix", "Nomor = ID transaksi, setiap menu = item (boolean)."),
             ("FP-Growth", "Frequent itemsets berdasarkan minimum support."),
             ("Association Rules", "Support, confidence, lift, conviction."),
             ("Rekomendasi Bundling", "Skor & strategi promosi dari aturan terbaik.")]
    cols = st.columns(3)
    for i, (t, d) in enumerate(steps):
        with cols[i % 3]:
            st.markdown(f'<div class="step"><div class="n">{i + 1}</div><div><b>{t}</b><span>{d}</span></div></div>', unsafe_allow_html=True)


def data_transaksi(ctx: AnalysisContext, b: DatasetBundle) -> None:
    fd = ctx.fd
    page_header("Data Transaksi", "Data asli Excel setelah preprocessing, hasil parsing menu & kuantitas, dan transaction-item matrix.")
    t1, t2, t3, t4 = st.tabs(["📋 Data Terfilter", "🧩 Hasil Parsing", "🧮 Transaction-Item Matrix", "✅ Kualitas Data"])
    with t1:
        q = st.text_input("Cari (nama pembeli, kategori, atau menu)", placeholder="mis. Pempek / Siregar / Juice")
        d = fd.tx[["Nomor", "Tanggal", "Hari", "Nama Pembeli", "Kategori", "Nama Menu & Jumlah", "Total Harga"]].copy()
        if q:
            mask = d[["Nama Pembeli", "Kategori", "Nama Menu & Jumlah"]].astype(str).apply(lambda s: s.str.contains(q, case=False, regex=False)).any(axis=1)
            d = d[mask]
        st.caption(f"Menampilkan {len(d):,} dari {fd.n_tx:,} transaksi aktif.".replace(",", "."))
        st.dataframe(d, width="stretch", height=480, hide_index=True, column_config={
            "Tanggal": st.column_config.DateColumn(format="DD MMM YYYY"),
            "Total Harga": st.column_config.NumberColumn(format="Rp %d")})
    with t2:
        st.caption("Setiap baris transaksi dipecah menjadi satu baris per menu (long format) beserta kategori, qty, harga satuan, dan subtotal.")
        st.dataframe(fd.lines.assign(Hari=fd.lines["Hari"].astype(str)), width="stretch", height=460, hide_index=True, column_config={
            "Tanggal": st.column_config.DateColumn(format="DD MMM YYYY"),
            "Harga Satuan": st.column_config.NumberColumn(format="Rp %d"), "Subtotal": st.column_config.NumberColumn(format="Rp %d")})
    with t3:
        m = fd.basket
        density = m.to_numpy().mean() * 100
        kpi_grid([("🧱", "Baris (Transaksi)", f"{m.shape[0]:,}".replace(",", "."), "index = Nomor", PALETTE["blue"]),
                  ("🏷️", "Kolom (Menu/Item)", m.shape[1], "nilai True/False", PALETTE["turquoise"]),
                  ("🔢", "Sel Terisi", f"{int(m.to_numpy().sum()):,}".replace(",", "."), f"densitas {density:.2f}%", PALETTE["orange"])])
        st.write("")
        default = list(m.sum().sort_values(ascending=False).head(10).index)
        cols = st.multiselect("Kolom menu yang ditampilkan", list(m.columns), default=default)
        n = st.slider("Jumlah baris contoh", 10, 200, 50, 10)
        view = m[cols].head(n).astype(int) if cols else m.head(n).astype(int)
        st.dataframe(view, width="stretch", height=420)
    with t4:
        rp = b.report
        kpi_grid([("📥", "Baris Awal", rp["baris_awal"], "dibaca dari Excel", PALETTE["blue"]),
                  ("✅", "Baris Valid", rp["baris_akhir"], "setelah pembersihan", PALETTE["turquoise"]),
                  ("🧬", "Parsing Cocok", f"{100 - rp['parsing_tidak_cocok'] / max(rp['baris_awal'], 1) * 100:.1f}%", f"{rp['parsing_tidak_cocok']} baris tidak cocok", PALETTE["purple"]),
                  ("💵", "Harga Satuan Valid", f"{rp['harga_satuan_valid_pct']:.1f}%", "rekonstruksi Total Harga", PALETTE["orange"])])
        st.write("")
        c1, c2 = st.columns(2)
        with c1:
            section("Pemeriksaan")
            chk = pd.DataFrame({"Pemeriksaan": ["Nilai kosong (total semua kolom)", "Duplikat Nomor", "Duplikat baris (selain Nomor)",
                                                "Baris gagal parsing", "Baris parsing tidak identik", "Total Harga dapat direkonstruksi"],
                                "Hasil": [str(x) for x in (sum(rp["missing"].values()), rp["duplikat_nomor"], rp["duplikat_baris"], rp["parsing_gagal"],
                                                          rp["parsing_tidak_cocok"], "Ya" if rp["total_harga_cocok"] else "Tidak")]})
            st.dataframe(chk, width="stretch", hide_index=True)
            st.caption("Harga satuan menu tidak ada di dataset; nilainya diturunkan dengan regresi least squares dari Total Harga seluruh transaksi lalu diverifikasi (galat = 0).")
        with c2:
            section("Daftar Menu, Kategori & Harga Satuan")
            st.dataframe(b.menu_info.sort_values(["Kategori", "Menu"]), width="stretch", hide_index=True, height=300,
                         column_config={"Harga": st.column_config.NumberColumn(format="Rp %d")})


def eksplorasi(ctx: AnalysisContext, b: DatasetBundle) -> None:
    fd = ctx.fd
    L, tx = fd.lines, fd.tx
    page_header("Eksplorasi Data", "Telusuri pola penjualan menu, kategori, waktu, nilai transaksi, dan keterkaitan antar menu.")
    t1, t2, t3, t4, t5 = st.tabs(["🍽️ Menu", "🗂️ Kategori", "📅 Waktu", "💳 Nilai & Keranjang", "🔥 Co-occurrence"])
    with t1:
        c1, c2 = st.columns([1, 3])
        metric = c1.radio("Ukuran", ["Jumlah Transaksi", "Total Qty", "Omzet"], index=0)
        topn = c1.slider("Tampilkan Top-N", 5, 30, 15)
        g = L.groupby("Menu").agg(**{"Jumlah Transaksi": ("Nomor", "nunique"), "Total Qty": ("Qty", "sum"), "Omzet": ("Subtotal", "sum")}).reset_index()
        g = g.merge(b.menu_info[["Menu", "Kategori"]], on="Menu")
        t = g.sort_values(metric, ascending=False).head(topn)[::-1]
        fig = px.bar(t, x=metric, y="Menu", color="Kategori", orientation="h", color_discrete_sequence=COLORWAY)
        with c2:
            chart(style_fig(fig, 120 + 24 * len(t), f"Top {topn} menu berdasarkan {metric.lower()}"), "ex_menu")
        tm = L.groupby(["Kategori", "Menu"])["Qty"].sum().reset_index()
        fig = px.treemap(tm, path=["Kategori", "Menu"], values="Qty", color="Qty", color_continuous_scale=SEQ_SCALE)
        fig.update_coloraxes(showscale=False)
        chart(style_fig(fig, 420, "Treemap kuantitas: kategori → menu"), "ex_tree")
    with t2:
        g = L.groupby("Kategori").agg(Transaksi=("Nomor", "nunique"), Qty=("Qty", "sum"), Omzet=("Subtotal", "sum"), Menu=("Menu", "nunique")).reset_index()
        c1, c2 = st.columns(2)
        with c1:
            fig = px.bar(g.sort_values("Omzet"), x="Omzet", y="Kategori", orientation="h", color="Omzet", color_continuous_scale=SEQ_SCALE)
            fig.update_coloraxes(showscale=False)
            chart(style_fig(fig, 400, "Omzet per kategori"), "ex_cat_rev")
        with c2:
            fig = px.scatter(g, x="Qty", y="Omzet", size="Transaksi", color="Kategori", text="Kategori", color_discrete_sequence=COLORWAY, size_max=55)
            fig.update_traces(textposition="top center")
            fig.update_layout(showlegend=False)
            chart(style_fig(fig, 400, "Qty vs omzet (ukuran = jumlah transaksi)"), "ex_cat_sc")
        st.dataframe(g.sort_values("Omzet", ascending=False), width="stretch", hide_index=True,
                     column_config={"Omzet": st.column_config.NumberColumn(format="Rp %d")})
    with t3:
        c1, c2 = st.columns(2)
        with c1:
            d = tx.groupby("Hari", observed=False).size().reset_index(name="Transaksi")
            fig = px.bar(d, x="Hari", y="Transaksi", color="Transaksi", color_continuous_scale=SEQ_SCALE, text="Transaksi")
            fig.update_coloraxes(showscale=False)
            fig.update_traces(textposition="outside")
            chart(style_fig(fig, 360, "Transaksi per hari dalam seminggu"), "ex_dow")
        with c2:
            w = tx.set_index("Tanggal").resample("W").size().reset_index(name="Transaksi")
            fig = px.line(w, x="Tanggal", y="Transaksi", markers=True, color_discrete_sequence=[PALETTE["purple"]])
            chart(style_fig(fig, 360, "Transaksi per minggu"), "ex_week")
        hm = L.pivot_table(index="Kategori", columns="Hari", values="Qty", aggfunc="sum", observed=False).fillna(0)
        fig = px.imshow(hm, aspect="auto", color_continuous_scale=SEQ_SCALE, text_auto=True)
        chart(style_fig(fig, 380, "Heatmap kuantitas: kategori × hari"), "ex_hm")
    with t4:
        c1, c2 = st.columns(2)
        with c1:
            fig = px.histogram(tx, x="Total Harga Terfilter", nbins=40, color_discrete_sequence=[PALETTE["orange"]])
            fig.update_layout(bargap=0.05, xaxis_title="Total harga transaksi (Rp)", yaxis_title="Transaksi")
            chart(style_fig(fig, 380, "Distribusi nilai transaksi"), "ex_hist")
        with c2:
            fig = px.box(tx, x="Jumlah Menu", y="Total Harga Terfilter", color="Jumlah Menu", color_discrete_sequence=COLORWAY)
            fig.update_layout(showlegend=False, yaxis_title="Total harga (Rp)", xaxis_title="Menu berbeda per transaksi")
            chart(style_fig(fig, 380, "Nilai transaksi menurut ukuran keranjang"), "ex_box")
        s = tx["Total Harga Terfilter"].describe()
        kpi_grid([("📉", "Minimum", rupiah(s["min"]), "", PALETTE["cyan"]), ("📊", "Median", rupiah(tx["Total Harga Terfilter"].median()), "", PALETTE["blue"]),
                  ("📈", "Rata-rata", rupiah(s["mean"]), "", PALETTE["purple"]), ("🔝", "Maksimum", rupiah(s["max"]), "", PALETTE["orange"])])
    with t5:
        n = st.slider("Jumlah menu teratas", 8, 30, 18)
        top = fd.basket.sum().sort_values(ascending=False).head(n).index
        co = pair_matrix(fd.basket[top]).astype(float)
        co = co.mask(np.eye(len(co), dtype=bool))
        fig = px.imshow(co, aspect="auto", color_continuous_scale=SEQ_SCALE, labels=dict(color="Transaksi bersama"))
        chart(style_fig(fig, 560, "Matriks co-occurrence (jumlah transaksi yang memuat kedua menu)"), "ex_co")
