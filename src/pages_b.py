"""Halaman: Frequent Itemsets, FP-Tree, Association Rules, Kombinasi Menu, Bundling, Chatbot, Laporan."""

from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from . import chatbot as bot
from .components import PRIORITY_COLOR, bundle_cards
from .data import DatasetBundle, rupiah
from .exports import (build_summary, bundles_export, itemsets_export, parameter_table, tables, to_csv, to_excel,
                      to_pdf, to_zip_csv)
from .fptree import (build_fp_tree, conditional_pattern_base, count_nodes, default_threshold, header_table,
                     icicle_figure, tree_figure)
from .mining import AnalysisContext, combo_stats, item_stats, pair_table, rules_for_export
from .pages_a import chart
from .styles import COLORWAY, PALETTE, SEQ_SCALE, insight, kpi_grid, page_header, section, style_fig


def param_pills(ctx: AnalysisContext, which: str = "all") -> None:
    pills = [f'<span class="pill">Min support {ctx.min_support * 100:.2f}%</span>',
             f'<span class="pill t">Maks. panjang {ctx.max_len}</span>']
    if which in ("rules", "all"):
        pills += [f'<span class="pill o">Min confidence {ctx.min_conf * 100:.0f}%</span>', f'<span class="pill o">Min lift {ctx.min_lift:.2f}</span>']
    pills.append(f'<span class="pill">{ctx.fd.n_tx:,} transaksi</span>'.replace(",", "."))
    st.markdown("".join(pills) + '<span style="font-size:.8rem;color:#64748B"> · ubah di sidebar → Parameter FP-Growth</span>', unsafe_allow_html=True)


# ------------------------------------------------------------------ Frequent Itemsets
def frequent_itemsets(ctx: AnalysisContext) -> None:
    f = ctx.itemsets
    page_header("Frequent Itemsets", "Kombinasi menu yang memenuhi minimum support, dihitung dengan FP-Growth (implementasi internal).")
    param_pills(ctx, "items")
    if f.empty:
        st.warning("Tidak ada itemset pada parameter ini. Turunkan minimum support di sidebar.")
        return
    sizes = f["Panjang"].value_counts().sort_index()
    kpi_grid([("🧩", "Total Itemsets", len(f), "semua panjang", PALETTE["blue"]),
              ("1️⃣", "1-Itemset", int(sizes.get(1, 0)), "menu tunggal", PALETTE["turquoise"]),
              ("2️⃣", "2-Itemset", int(sizes.get(2, 0)), "pasangan menu", PALETTE["purple"]),
              ("3️⃣", "≥3-Itemset", int(sizes[sizes.index >= 3].sum()), "kombinasi ≥ 3 menu", PALETTE["orange"]),
              ("🎯", "Support Tertinggi", f"{f['support'].max() * 100:.2f}%", f["Itemset"].iloc[0][:28], PALETTE["indigo"])], cols=5)
    st.write("")
    c1, c2, c3 = st.columns([1.2, 1.4, 1])
    lens = c1.multiselect("Panjang itemset", sorted(f["Panjang"].unique()), default=[l for l in sorted(f["Panjang"].unique()) if l >= 2] or sorted(f["Panjang"].unique()))
    kw = c2.text_input("Cari menu dalam itemset", placeholder="mis. Pempek")
    topn = c3.slider("Top-N grafik", 5, 30, 15)
    v = f[f["Panjang"].isin(lens)] if lens else f
    if kw:
        v = v[v["Itemset"].str.contains(kw, case=False, regex=False)]
    g1, g2 = st.columns([1.7, 1])
    with g1:
        t = v.head(topn)[::-1]
        if t.empty:
            st.info("Tidak ada itemset yang cocok dengan filter.")
        else:
            fig = px.bar(t, x="support", y="Itemset", orientation="h", color="Panjang", text=t["Jumlah Transaksi"].astype(str) + " trx",
                         color_continuous_scale=SEQ_SCALE)
            fig.update_layout(xaxis_tickformat=".1%", xaxis_title="Support")
            fig.update_coloraxes(showscale=False)
            chart(style_fig(fig, 130 + 26 * len(t), f"Top {len(t)} itemsets berdasarkan support"), "fi_bar")
    with g2:
        d = sizes.reset_index()
        d.columns = ["Panjang", "Jumlah"]
        fig = px.bar(d, x="Panjang", y="Jumlah", text="Jumlah", color_discrete_sequence=[PALETTE["purple"]])
        fig.update_xaxes(type="category")
        fig.update_traces(textposition="outside")
        chart(style_fig(fig, 380, "Sebaran panjang itemset"), "fi_len")
    section("Tabel Frequent Itemsets", f"{len(v)} baris")
    show = pd.DataFrame({"Itemset": v["Itemset"], "Panjang": v["Panjang"], "Jumlah Transaksi": v["Jumlah Transaksi"], "Support (%)": v["support"] * 100})
    st.dataframe(show, width="stretch", hide_index=True, height=420, column_config={
        "Support (%)": st.column_config.ProgressColumn(format="%.2f%%", min_value=0, max_value=float(max(show["Support (%)"].max(), 0.01)))})
    st.download_button("⬇️ Unduh CSV Frequent Itemsets", to_csv(itemsets_export(ctx)), "frequent_itemsets.csv", "text/csv")
    with st.expander("ℹ️ Bagaimana FP-Growth bekerja?"):
        st.markdown("1. Hitung support tiap menu dan buang yang < minimum support.\n2. Urutkan menu tiap transaksi dari paling sering.\n"
                    "3. Bangun **FP-Tree** (lihat halaman Visualisasi FP-Tree).\n4. Untuk tiap menu, ambil *conditional pattern base* dan bangun conditional FP-Tree secara rekursif.\n"
                    "5. Gabungkan pola yang support-nya ≥ minimum support → frequent itemsets. Tidak ada pembuatan kandidat seperti Apriori, sehingga lebih efisien.")


# ------------------------------------------------------------------ FP-Tree
def fp_tree_page(ctx: AnalysisContext) -> None:
    page_header("Visualisasi FP-Tree", "Pohon prefix terkompresi dari seluruh transaksi (item diurutkan berdasarkan support menurun).")
    param_pills(ctx, "items")
    tree = build_fp_tree(ctx.fd.basket, ctx.min_support)
    if not tree.order:
        st.warning("Tidak ada item yang memenuhi minimum support.")
        return
    kpi_grid([("🌳", "Total Node", tree.n_nodes, "tanpa root", PALETTE["turquoise"]),
              ("🏷️", "Item Frequent", len(tree.order), "masuk FP-Tree", PALETTE["blue"]),
              ("🥇", "Item Teratas", tree.order[0], f"{tree.item_count[tree.order[0]]} transaksi", PALETTE["orange"])])
    st.write("")
    c1, c2 = st.columns(2)
    depth = c2.slider("Kedalaman maksimum", 1, 6, 3)
    min_node = c1.slider("Tampilkan node dengan count ≥", 2, 60, default_threshold(tree, depth), key=f"fp_min_{depth}",
                         help="Naikkan agar diagram lebih ringkas; struktur pohon penuh tetap dipakai FP-Growth.")
    st.caption(f"{count_nodes(tree, min_node, depth)} dari {tree.n_nodes} node ditampilkan pada pengaturan ini.")
    t1, t2, t3, t4 = st.tabs(["🌲 Node-Link", "🧊 Icicle", "📑 Header Table", "🧷 Conditional Pattern Base"])
    with t1:
        fig, n = tree_figure(tree, min_node, depth)
        if n > 120:
            st.info(f"{n} node ditampilkan — naikkan ambang count agar lebih terbaca.")
        chart(style_fig(fig, fig.layout.height, f"FP-Tree ({n} node ditampilkan)"), "fp_tree")
        st.caption("Format label: item (count). Ukuran node ∝ count. Arahkan kursor untuk melihat jalur prefix.")
    with t2:
        chart(style_fig(icicle_figure(tree, min_node, depth), 560, "Icicle FP-Tree"), "fp_icicle")
    with t3:
        ht = header_table(tree)
        st.dataframe(ht, width="stretch", hide_index=True, height=440)
        st.caption("Header table menyimpan item beserta jumlah transaksi dan banyaknya node pada pohon yang ditautkan (node-link).")
    with t4:
        item = st.selectbox("Pilih item", tree.order)
        cpb = conditional_pattern_base(tree, item)
        st.markdown(f"**Conditional pattern base untuk _{item}_** — prefix path yang berakhir pada node {item}:")
        if cpb.empty:
            st.info("Item ini hanya muncul sebagai node pertama (tidak punya prefix).")
        else:
            st.dataframe(cpb, width="stretch", hide_index=True)
            items_cnt = {}
            for _, r in cpb.iterrows():
                for p in r["Prefix Path"].split(" → "):
                    items_cnt[p] = items_cnt.get(p, 0) + int(r["Count"])
            ci = pd.DataFrame(sorted(items_cnt.items(), key=lambda x: -x[1]), columns=["Item pada prefix", "Count gabungan"])
            ci["Lolos min support"] = ci["Count gabungan"] >= int(np.ceil(ctx.min_support * ctx.fd.n_tx))
            st.markdown("**Jumlah count gabungan item pada prefix** (item yang lolos akan membentuk conditional FP-tree):")
            st.dataframe(ci, width="stretch", hide_index=True)


# ------------------------------------------------------------------ Association Rules
def _spring_layout(nodes: list, edges: list, seed: int = 7, iterations: int = 120) -> dict:
    """Tata letak force-directed (Fruchterman-Reingold) murni numpy, tanpa networkx."""
    n = len(nodes)
    if n == 1:
        return {nodes[0]: (0.0, 0.0)}
    idx = {v: i for i, v in enumerate(nodes)}
    rng = np.random.default_rng(seed)
    pos = rng.random((n, 2)) - 0.5
    k = 1.2 / max(np.sqrt(n), 1)
    E = [(idx[u], idx[v]) for u, v in edges]
    t = 0.1
    for _ in range(iterations):
        delta = pos[:, None, :] - pos[None, :, :]
        dist = np.maximum(np.linalg.norm(delta, axis=-1), 0.01)
        disp = (delta * (k * k / dist ** 2)[..., None]).sum(axis=1)
        for i, j in E:
            d = pos[i] - pos[j]
            L = max(np.linalg.norm(d), 0.01)
            f = d * (L / k)
            disp[i] -= f
            disp[j] += f
        length = np.maximum(np.linalg.norm(disp, axis=1), 0.01)
        pos += disp * (np.minimum(length, t) / length)[:, None]
        t = max(t - 0.1 / (iterations + 1), 0.0)
    pos -= (pos.min(axis=0) + pos.max(axis=0)) / 2
    span = np.abs(pos).max() or 1.0
    pos = pos / span
    return {v: (float(pos[i, 0]), float(pos[i, 1])) for v, i in idx.items()}


def network_figure(rules: pd.DataFrame, menu_info: pd.DataFrame, item_sup: pd.Series) -> go.Figure:
    edge_data: dict = {}
    for _, r in rules.iterrows():
        for a in r["antecedents"]:
            for c in r["consequents"]:
                old = edge_data.get((a, c))
                edge_data[(a, c)] = {"lift": max(old["lift"], r["Lift"]) if old else r["Lift"], "conf": r["Confidence"]}
    nodes = sorted({x for e in edge_data for x in e})
    pos = _spring_layout(nodes, list(edge_data))
    G = type("G", (), {"nodes": nodes, "edges": staticmethod(lambda data=True: [(u, v, d) for (u, v), d in edge_data.items()])})
    cat = menu_info.set_index("Menu")["Kategori"].to_dict()
    cats = sorted(set(cat.get(n, "Lainnya") for n in nodes))
    cmap = {c: COLORWAY[i % len(COLORWAY)] for i, c in enumerate(cats)}
    fig = go.Figure()
    lifts = [d["lift"] for _, _, d in G.edges(data=True)] or [1]
    lo, hi = min(lifts), max(lifts)
    for u, v, d in G.edges(data=True):
        wd = 1 + 4 * (d["lift"] - lo) / (hi - lo) if hi > lo else 2
        fig.add_trace(go.Scatter(x=[pos[u][0], pos[v][0]], y=[pos[u][1], pos[v][1]], mode="lines",
                                 line=dict(width=wd, color="rgba(100,116,139,.45)"), hoverinfo="text",
                                 text=f"{u} → {v}<br>lift {d['lift']:.2f} · conf {d['conf'] * 100:.1f}%", showlegend=False))
        fig.add_annotation(x=pos[v][0], y=pos[v][1], ax=pos[u][0], ay=pos[u][1], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.1, arrowwidth=1, arrowcolor="rgba(100,116,139,.7)", standoff=12, text="")
    for c in cats:
        ns = [n for n in nodes if cat.get(n, "Lainnya") == c]
        fig.add_trace(go.Scatter(x=[pos[n][0] for n in ns], y=[pos[n][1] for n in ns], mode="markers+text", name=c,
                                 text=ns, textposition="top center", textfont=dict(size=10),
                                 marker=dict(size=[14 + 260 * float(item_sup.get(n, 0.01)) for n in ns], color=cmap[c], line=dict(color="white", width=2)),
                                 hovertext=[f"<b>{n}</b><br>Kategori: {c}<br>Support: {float(item_sup.get(n, 0)) * 100:.2f}%" for n in ns], hoverinfo="text"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(legend=dict(orientation="h", y=-0.02))
    return fig


def rules_page(ctx: AnalysisContext) -> None:
    r = ctx.rules
    page_header("Association Rules", "Aturan A → B beserta support, confidence, lift, dan conviction.")
    param_pills(ctx, "rules")
    if r.empty:
        st.warning("Tidak ada aturan yang lolos ambang. Turunkan minimum support / confidence / lift di sidebar.")
        return
    kpi_grid([("📐", "Total Aturan", len(r), "lolos ambang", PALETTE["blue"]),
              ("🚀", "Lift Tertinggi", f"{r['Lift'].max():.2f}", r.iloc[0]["Aturan"][:30], PALETTE["orange"]),
              ("🎯", "Confidence Rata-rata", f"{r['Confidence'].mean() * 100:.1f}%", f"maks {r['Confidence'].max() * 100:.1f}%", PALETTE["purple"]),
              ("🔗", "Lift ≥ 1,2", int((r["Lift"] >= 1.2).sum()), "asosiasi cukup kuat", PALETTE["turquoise"])])
    st.write("")
    menus = sorted({m for s in r["antecedents"] for m in s} | {m for s in r["consequents"] for m in s})
    f1, f2, f3, f4 = st.columns([2, 1.2, 1.2, 1.2])
    sel = f1.multiselect("Filter menu", menus, placeholder="Semua menu")
    pos = f2.selectbox("Posisi menu", ["Mana saja", "Antecedent", "Consequent"])
    minc = f3.slider("Min. jumlah transaksi", 1, int(max(r["Jumlah Transaksi"].max(), 2)), 1)
    sortby = f4.selectbox("Urutkan", ["Lift", "Confidence", "Support", "Jumlah Transaksi", "Conviction"])
    v = r
    if sel:
        def hit(row):
            a, c = row["antecedents"], row["consequents"]
            return any((m in a) if pos == "Antecedent" else (m in c) if pos == "Consequent" else (m in a or m in c) for m in sel)
        v = v[v.apply(hit, axis=1)]
    v = v[v["Jumlah Transaksi"] >= minc].sort_values(sortby, ascending=False)
    t1, t2, t3, t4, t5 = st.tabs(["📋 Tabel Aturan", "🔵 Support–Confidence", "🕸️ Network Graph", "🔥 Heatmap Lift", "🏆 Top Aturan"])
    with t1:
        show = v.drop(columns=["antecedents", "consequents", "Aturan"]).assign(Support=lambda d: d["Support"] * 100, Confidence=lambda d: d["Confidence"] * 100)
        st.caption(f"{len(show)} aturan ditampilkan. Conviction ∞ berarti confidence = 100%.")
        st.dataframe(show, width="stretch", hide_index=True, height=460, column_config={
            "Support": st.column_config.NumberColumn("Support (%)", format="%.3f"), "Confidence": st.column_config.ProgressColumn("Confidence (%)", format="%.1f%%", min_value=0, max_value=100),
            "Lift": st.column_config.NumberColumn(format="%.2f"), "Leverage": st.column_config.NumberColumn(format="%.4f"), "Conviction": st.column_config.NumberColumn(format="%.2f")})
        st.download_button("⬇️ Unduh CSV Association Rules", to_csv(rules_for_export(v)), "association_rules.csv", "text/csv")
    with t2:
        if v.empty:
            st.info("Tidak ada aturan pada filter ini.")
        else:
            d = v.assign(Conf=v["Confidence"] * 100, Sup=v["Support"] * 100)
            fig = px.scatter(d, x="Sup", y="Conf", color="Lift", size="Jumlah Transaksi", hover_name="Aturan", color_continuous_scale=SEQ_SCALE,
                             hover_data={"Sup": ":.3f", "Conf": ":.1f", "Lift": ":.2f", "Jumlah Transaksi": True}, size_max=26)
            fig.update_layout(xaxis_title="Support (%)", yaxis_title="Confidence (%)")
            chart(style_fig(fig, 500, "Peta aturan: support vs confidence (warna = lift, ukuran = jumlah transaksi)"), "ru_sc")
    with t3:
        n = st.slider("Jumlah aturan pada jaringan (urut lift)", 5, 60, 25)
        sub = v.head(n)
        if sub.empty:
            st.info("Tidak ada aturan pada filter ini.")
        else:
            sup = ctx.fd.basket.mean()
            chart(style_fig(network_figure(sub, ctx.menu_info, sup), 620, "Jaringan menu: panah antecedent → consequent, tebal garis ∝ lift"), "ru_net")
    with t4:
        sub = v.head(40)
        if sub.empty:
            st.info("Tidak ada aturan pada filter ini.")
        else:
            pv = sub.pivot_table(index="Antecedent", columns="Consequent", values="Lift", aggfunc="max")
            fig = px.imshow(pv, aspect="auto", color_continuous_scale=SEQ_SCALE, labels=dict(color="Lift"))
            chart(style_fig(fig, 150 + 22 * len(pv), "Heatmap lift: antecedent × consequent (40 aturan teratas)"), "ru_hm")
    with t5:
        if v.empty:
            st.info("Tidak ada aturan pada filter ini.")
        else:
            c1, c2 = st.columns(2)
            for col, metric, color in ((c1, "Lift", PALETTE["orange"]), (c2, "Confidence", PALETTE["turquoise"])):
                t = v.sort_values(metric, ascending=False).head(10)[::-1]
                fig = px.bar(t, x=metric, y="Aturan", orientation="h", color_discrete_sequence=[color])
                fig.update_layout(yaxis=dict(tickfont=dict(size=9)))
                with col:
                    chart(style_fig(fig, 460, f"10 aturan teratas menurut {metric.lower()}"), f"ru_top_{metric}")
    with st.expander("📖 Cara membaca metrik"):
        st.markdown("\n\n".join(bot.DEFINITIONS[k] for k in ["support", "confidence", "lift", "conviction"]))


# ------------------------------------------------------------------ Analisis Kombinasi Menu
def kombinasi(ctx: AnalysisContext) -> None:
    fd = ctx.fd
    B = fd.basket
    page_header("Analisis Kombinasi Menu", "Eksplorasi langsung pasangan dan kombinasi menu pada keranjang belanja (tanpa menunggu ambang rules).")
    t1, t2, t3, t4 = st.tabs(["🔝 Pasangan Teratas", "🔎 Cari Pasangan Menu", "🧪 Uji Kombinasi", "🗂️ Kombinasi Kategori"])
    with t1:
        minc = st.slider("Minimum transaksi bersama", 1, 40, 8)
        pt = pair_table(B, minc)
        if pt.empty:
            st.info("Tidak ada pasangan pada ambang ini.")
        else:
            top = pt.head(15).assign(Pasangan=lambda d: d["Menu A"] + " + " + d["Menu B"])[::-1]
            fig = px.bar(top, x="Jumlah Transaksi", y="Pasangan", orientation="h", color="Lift", color_continuous_scale=SEQ_SCALE)
            chart(style_fig(fig, 480, "15 pasangan menu paling sering dibeli bersama (warna = lift)"), "ko_pair")
            st.dataframe(pt.assign(Support=pt["Support"] * 100, **{"Conf A→B": pt["Conf A→B"] * 100, "Conf B→A": pt["Conf B→A"] * 100}), width="stretch",
                         hide_index=True, height=360, column_config={
                             "Support": st.column_config.NumberColumn("Support (%)", format="%.3f"), "Conf A→B": st.column_config.NumberColumn("Conf A→B (%)", format="%.1f"),
                             "Conf B→A": st.column_config.NumberColumn("Conf B→A (%)", format="%.1f"), "Lift": st.column_config.NumberColumn(format="%.2f")})
            st.download_button("⬇️ Unduh CSV pasangan menu", to_csv(pt.round(5)), "pasangan_menu.csv", "text/csv")
    with t2:
        menu = st.selectbox("Pilih menu", list(item_stats(B)["Menu"]))
        n = len(B)
        cnt = int(B[menu].sum())
        co = B.loc[B[menu]].sum().drop(menu)
        allc = B.sum().drop(menu)
        d = pd.DataFrame({"Menu": co.index, "Bersama": co.values, "Confidence": co.values / max(cnt, 1), "Lift": (co.values / max(cnt, 1)) / (allc.values / n)})
        d = d.sort_values("Bersama", ascending=False)
        kpi_grid([("🍽️", menu, cnt, f"transaksi ({cnt / n * 100:.2f}%)", PALETTE["blue"]),
                  ("🤝", "Mitra Terbanyak", d.iloc[0]["Menu"], f"{int(d.iloc[0]['Bersama'])} transaksi", PALETTE["orange"])])
        st.write("")
        c1, c2 = st.columns([1.4, 1])
        with c1:
            t = d.head(12)[::-1]
            fig = px.bar(t, x="Bersama", y="Menu", orientation="h", color="Lift", color_continuous_scale=SEQ_SCALE)
            chart(style_fig(fig, 440, f"Menu yang dibeli bersama {menu}"), "ko_partner")
        with c2:
            st.dataframe(d.assign(Confidence=d["Confidence"] * 100), width="stretch", hide_index=True, height=440,
                         column_config={"Confidence": st.column_config.NumberColumn("Conf (%)", format="%.1f"), "Lift": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Lift > 1: dibeli bersama lebih sering daripada kebetulan. Perhatikan jumlah transaksi bersama; nilai kecil kurang andal.")
    with t3:
        pick = st.multiselect("Pilih 2–4 menu", list(B.columns), max_selections=4, default=list(item_stats(B)["Menu"].head(2)))
        if len(pick) < 2:
            st.info("Pilih minimal dua menu.")
        else:
            s = combo_stats(B, pick)
            kpi_grid([("🧺", "Transaksi Bersama", s["count"], f"support {s['support'] * 100:.3f}%", PALETTE["blue"]),
                      ("📈", "Lift", f"{s['lift']:.2f}", "tinggi = kuat" if s["lift"] > 1 else "≤ 1 = lemah", PALETTE["orange"])] +
                     [("🎯", f"P({k} | lainnya)", f"{v * 100:.1f}%", "confidence", PALETTE["purple"]) for k, v in s["conf_to"].items()][:2])
            st.write("")
            ind = pd.DataFrame({"Menu": list(s["individual"].keys()) + ["Kombinasi"], "Transaksi": list(s["individual"].values()) + [s["count"]]})
            fig = px.bar(ind, x="Menu", y="Transaksi", color="Menu", text="Transaksi", color_discrete_sequence=COLORWAY)
            fig.update_layout(showlegend=False)
            fig.update_traces(textposition="outside")
            chart(style_fig(fig, 360, "Transaksi individual vs kombinasi"), "ko_combo")
            if s["count"] == 0:
                insight("Kombinasi ini <b>tidak pernah</b> muncul pada data aktif.")
            elif s["lift"] > 1.2:
                insight(f"Kombinasi muncul <b>{s['count']}</b> kali dengan lift <b>{s['lift']:.2f}</b> — dibeli bersama lebih sering daripada kebetulan; <b>layak dipertimbangkan sebagai bundling</b>.")
            else:
                insight(f"Lift <b>{s['lift']:.2f}</b>: hubungan lemah atau negatif — kurang ideal untuk bundling.")
    with t4:
        L = fd.lines
        cm = pd.crosstab(L["Nomor"], L["Kategori"]).gt(0).astype(int)
        co = pd.DataFrame(cm.T.to_numpy() @ cm.to_numpy(), index=cm.columns, columns=cm.columns).astype(float)
        diag = np.diag(co.to_numpy()).copy()
        co = co.mask(np.eye(len(co), dtype=bool))
        fig = px.imshow(co, aspect="auto", color_continuous_scale=SEQ_SCALE, text_auto=True, labels=dict(color="Transaksi"))
        chart(style_fig(fig, 480, "Co-occurrence antar kategori (transaksi yang memuat kedua kategori)"), "ko_cat")
        rows = []
        N = len(cm)
        for i, a in enumerate(co.index):
            for j, bb in enumerate(co.columns):
                if i < j:
                    c = co.iloc[i, j]
                    rows.append((a, bb, int(c), c / N, (c / N) / ((diag[i] / N) * (diag[j] / N))))
        ct = pd.DataFrame(rows, columns=["Kategori A", "Kategori B", "Transaksi", "Support", "Lift"]).sort_values("Lift", ascending=False)
        st.dataframe(ct.assign(Support=ct["Support"] * 100), width="stretch", hide_index=True, height=300,
                     column_config={"Support": st.column_config.NumberColumn("Support (%)", format="%.2f"), "Lift": st.column_config.NumberColumn(format="%.2f")})


# ------------------------------------------------------------------ Rekomendasi Bundling
def bundling(ctx: AnalysisContext) -> None:
    b = ctx.bundles
    page_header("Rekomendasi Bundling", "Paket menu usulan dari aturan asosiasi, dengan skor, prioritas, harga paket, dan strategi promosi.")
    param_pills(ctx, "rules")
    if b.empty:
        st.warning("Belum ada rekomendasi bundling. Longgarkan parameter pada sidebar.")
        return
    cnt = b["Prioritas"].value_counts()
    kpi_grid([("🎁", "Kandidat Paket", len(b), "satu per itemset unik", PALETTE["blue"]),
              ("🔥", "Prioritas Tinggi", int(cnt.get("Tinggi", 0)), "paket tetap & promosi utama", PALETTE["orange"]),
              ("⚡", "Prioritas Sedang", int(cnt.get("Sedang", 0)), "promo terbatas", PALETTE["purple"]),
              ("🧪", "Uji Coba", int(cnt.get("Uji Coba", 0)), "perlu validasi", PALETTE["turquoise"])])
    insight("<b>Skor (0–100)</b> = 40% lift + 30% confidence + 30% support (frekuensi pembelian), dinormalisasi min–max pada seluruh kandidat. "
            "<b>Prioritas Tinggi</b>: skor di 25% teratas, ≥10 transaksi, lift ≥ 1,2. <b>Sedang</b>: skor di atas persentil ke-35. "
            "<b>Uji Coba</b>: sisanya atau &lt; 5 transaksi. Diskon dapat diatur di sidebar → Strategi Bundling.")
    st.write("")
    f1, f2, f3 = st.columns([1.4, 1.4, 1])
    pr = f1.multiselect("Prioritas", ["Tinggi", "Sedang", "Uji Coba"], default=["Tinggi", "Sedang", "Uji Coba"])
    kw = f2.text_input("Cari menu", placeholder="mis. Americano")
    nshow = f3.slider("Kartu ditampilkan", 3, 12, 6)
    v = b[b["Prioritas"].isin(pr)]
    if kw:
        v = v[v["Menu Paket"].str.contains(kw, case=False, regex=False)]
    if v.empty:
        st.info("Tidak ada paket pada filter ini.")
        return
    section("Paket Rekomendasi Teratas")
    bundle_cards(v, nshow)
    section("Analisis Visual")
    c1, c2 = st.columns(2)
    with c1:
        t = v.head(15)[::-1]
        fig = px.bar(t, x="Skor", y="Menu Paket", orientation="h", color="Prioritas", color_discrete_map=PRIORITY_COLOR)
        fig.update_layout(yaxis=dict(tickfont=dict(size=9)))
        chart(style_fig(fig, 480, "Skor 15 paket teratas"), "bu_score")
    with c2:
        fig = px.scatter(v, x="Jumlah Transaksi", y="Lift", size="Skor", color="Prioritas", color_discrete_map=PRIORITY_COLOR, hover_name="Menu Paket", size_max=28)
        chart(style_fig(fig, 480, "Frekuensi vs lift (ukuran = skor)"), "bu_sc")
    section("Tabel Lengkap Rekomendasi")
    st.dataframe(v.drop(columns=["Nama Paket"]).assign(Support=v["Support"] * 100, Confidence=v["Confidence"] * 100), width="stretch", hide_index=True, height=420,
                 column_config={"Support": st.column_config.NumberColumn("Support (%)", format="%.3f"), "Confidence": st.column_config.NumberColumn("Confidence (%)", format="%.1f"),
                                "Lift": st.column_config.NumberColumn(format="%.2f"), "Skor": st.column_config.ProgressColumn(format="%.1f", min_value=0, max_value=100),
                                "Harga Normal": st.column_config.NumberColumn(format="Rp %d"), "Harga Paket": st.column_config.NumberColumn(format="Rp %d"),
                                "Estimasi Omzet Paket": st.column_config.NumberColumn(format="Rp %d")})
    st.caption("Estimasi omzet paket = jumlah transaksi historis kombinasi × harga paket (simulasi; antar-paket dapat tumpang tindih sehingga tidak dijumlahkan).")
    st.download_button("⬇️ Unduh CSV Rekomendasi Bundling", to_csv(bundles_export(ctx)), "rekomendasi_bundling.csv", "text/csv")


# ------------------------------------------------------------------ AI Chatbot
def chatbot_page(ctx: AnalysisContext) -> None:
    page_header("AI Chatbot CafeBundle", "Tanyakan apa saja tentang dataset, frequent itemsets, association rules, dan rekomendasi bundling. Jawaban dihitung dari hasil aktual.")
    ss = st.session_state
    ss.setdefault("chat", [])
    ss.setdefault("chat_mem", {})
    use_llm = False
    if bot.llm_available():
        use_llm = st.toggle("Mode LLM (Claude) — tetap dibatasi pada fakta analisis", value=False)
    insight("💡 Chatbot memakai <b>data & parameter yang sedang aktif</b> (filter periode/kategori dan ambang di sidebar). Jika informasi tidak tersedia, chatbot akan menyatakannya, bukan mengarang.")
    st.write("")
    cols = st.columns(3)
    for i, s in enumerate(bot.SUGGESTIONS):
        if cols[i % 3].button(s, key=f"sg{i}", width="stretch"):
            ss["pending_q"] = s
    c1, _ = st.columns([1, 5])
    if c1.button("🗑️ Bersihkan"):
        ss["chat"], ss["chat_mem"] = [], {}
        st.rerun()
    for m in ss["chat"]:
        with st.chat_message(m["role"], avatar="🧑‍💻" if m["role"] == "user" else "🤖"):
            st.markdown(m["content"], unsafe_allow_html=True)
    prompt = st.chat_input("Tulis pertanyaan, mis. “apa yang sering dibeli bersama Pempek?”") or ss.pop("pending_q", None)
    if prompt:
        with st.chat_message("user", avatar="🧑‍💻"):
            st.markdown(prompt)
        local = bot.answer(prompt, ctx, ss["chat_mem"])
        reply = local
        if use_llm:
            with st.spinner("Menyusun jawaban…"):
                reply = bot.llm_answer(prompt, ctx, ss["chat"], local) or local
        with st.chat_message("assistant", avatar="🤖"):
            st.markdown(reply, unsafe_allow_html=True)
        ss["chat"] += [{"role": "user", "content": prompt}, {"role": "assistant", "content": reply}]


# ------------------------------------------------------------------ Laporan
@st.cache_data(show_spinner="Menyusun file ekspor…")
def _build_exports(_ctx: AnalysisContext, key: str) -> dict:
    summary = build_summary(_ctx)
    return {"xlsx": to_excel(_ctx), "pdf": to_pdf(_ctx, summary), "zip": to_zip_csv(_ctx), "summary": summary}


def ctx_key(ctx: AnalysisContext) -> str:
    fd = ctx.fd
    raw = f"{fd.start}|{fd.end}|{sorted(fd.categories)}|{fd.mode}|{fd.n_tx}|{ctx.min_support}|{ctx.max_len}|{ctx.min_conf}|{ctx.min_lift}|{sorted(ctx.discounts.items())}|{ctx.source_name}"
    return hashlib.md5(raw.encode()).hexdigest()


def laporan(ctx: AnalysisContext, b: DatasetBundle) -> None:
    page_header("Laporan & Ekspor", "Ringkasan hasil analisis dan unduhan Excel, PDF, serta CSV.")
    ex = _build_exports(ctx, ctx_key(ctx))
    section("Ringkasan Eksekutif")
    insight("<br>".join(ex["summary"].split("\n")))
    st.write("")
    c1, c2 = st.columns([1, 1.4])
    with c1:
        section("Parameter Analisis")
        st.dataframe(parameter_table(ctx), width="stretch", hide_index=True)
    with c2:
        section("Unduh Hasil")
        d1, d2, d3 = st.columns(3)
        d1.download_button("📊 Excel (.xlsx)", ex["xlsx"], "laporan_cafebundle.xlsx", "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", width="stretch")
        d2.download_button("📄 PDF (.pdf)", ex["pdf"], "laporan_cafebundle.pdf", "application/pdf", width="stretch")
        d3.download_button("🗜️ Semua CSV (.zip)", ex["zip"], "csv_cafebundle.zip", "application/zip", width="stretch")
        tb = tables(ctx)
        pick = st.selectbox("Atau unduh satu tabel sebagai CSV", list(tb.keys()))
        st.download_button(f"⬇️ CSV — {pick}", to_csv(tb[pick]), pick.lower().replace(" ", "_") + ".csv", "text/csv")
        st.caption("Excel berisi sheet: Parameter, Data Transaksi, Frequent Itemsets, Association Rules, Rekomendasi Bundling, Statistik Menu.")
    section("Pratinjau Tabel")
    t1, t2, t3 = st.tabs(["Frequent Itemsets", "Association Rules", "Rekomendasi Bundling"])
    with t1:
        st.dataframe(itemsets_export(ctx), width="stretch", hide_index=True, height=300)
    with t2:
        st.dataframe(rules_for_export(ctx.rules).astype({"Conviction": str}) if not ctx.rules.empty else rules_for_export(ctx.rules),
                     width="stretch", hide_index=True, height=300)
    with t3:
        st.dataframe(bundles_export(ctx), width="stretch", hide_index=True, height=300)
