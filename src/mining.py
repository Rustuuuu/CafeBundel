"""FP-Growth, association rules, analisis kombinasi, dan rekomendasi bundling."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
import streamlit as st

from .data import FilteredData


def fmt_set(s) -> str:
    return " + ".join(sorted(s))


class _Node:
    __slots__ = ("item", "count", "parent", "children")

    def __init__(self, item, parent):
        self.item, self.count, self.parent, self.children = item, 0, parent, {}


def _fp_growth(patterns: list[tuple[list, int]], min_count: int, max_len: int, suffix: tuple, out: dict) -> None:
    """FP-Growth rekursif: bangun FP-Tree dari (pola, count), lalu telusuri conditional pattern base tiap item."""
    counts: dict = {}
    for items, c in patterns:
        for it in items:
            counts[it] = counts.get(it, 0) + c
    freq = {i: c for i, c in counts.items() if c >= min_count}
    if not freq:
        return
    rank = {i: r for r, i in enumerate(sorted(freq, key=lambda i: (-freq[i], str(i))))}
    root = _Node(None, None)
    header: dict = {i: [] for i in freq}
    for items, c in patterns:
        node = root
        for it in sorted((i for i in items if i in rank), key=rank.__getitem__):
            child = node.children.get(it)
            if child is None:
                child = node.children[it] = _Node(it, node)
                header[it].append(child)
            child.count += c
            node = child
    for it in sorted(freq, key=rank.__getitem__, reverse=True):
        new_suffix = suffix + (it,)
        out[frozenset(new_suffix)] = freq[it]
        if len(new_suffix) >= max_len:
            continue
        cond = []
        for node in header[it]:
            path, p = [], node.parent
            while p is not None and p.item is not None:
                path.append(p.item)
                p = p.parent
            if path:
                cond.append((path, node.count))
        if cond:
            _fp_growth(cond, min_count, max_len, new_suffix, out)


@st.cache_data(show_spinner="Menjalankan FP-Growth…")
def mine_itemsets(basket: pd.DataFrame, min_support: float, max_len: int) -> pd.DataFrame:
    """Frequent itemsets via FP-Growth (implementasi internal, tanpa dependensi mlxtend)."""
    cols = ["support", "itemsets", "Panjang", "Jumlah Transaksi", "Itemset"]
    if basket.empty:
        return pd.DataFrame(columns=cols)
    n = len(basket)
    min_count = max(1, math.ceil(min_support * n - 1e-9))
    names = list(basket.columns)
    arr = basket.to_numpy(dtype=bool)
    patterns = [([names[j] for j in np.flatnonzero(row)], 1) for row in arr]
    found: dict = {}
    _fp_growth(patterns, min_count, max_len, (), found)
    if not found:
        return pd.DataFrame(columns=cols)
    f = pd.DataFrame({"support": [c / n for c in found.values()], "itemsets": list(found.keys())})
    f["Panjang"] = f["itemsets"].map(len)
    f["Jumlah Transaksi"] = [int(c) for c in found.values()]
    f["Itemset"] = f["itemsets"].map(fmt_set)
    return f.sort_values(["support", "Panjang", "Itemset"], ascending=[False, True, True]).reset_index(drop=True)


@st.cache_data(show_spinner="Membentuk association rules…")
def mine_rules(itemsets: pd.DataFrame, n_tx: int, min_conf: float, min_lift: float) -> pd.DataFrame:
    """Association rules + support, confidence, lift, leverage, conviction."""
    cols = ["Aturan", "Antecedent", "Consequent", "Jumlah Transaksi", "Support", "Confidence", "Lift",
            "Leverage", "Conviction", "antecedents", "consequents"]
    if itemsets.empty or (itemsets["Panjang"] > 1).sum() == 0:
        return pd.DataFrame(columns=cols)
    sup = dict(zip(itemsets["itemsets"], itemsets["support"]))
    recs = []
    for iset, s_ac in zip(itemsets["itemsets"], itemsets["support"]):
        if len(iset) < 2:
            continue
        for k in range(1, len(iset)):
            for a in combinations(sorted(iset), k):
                A = frozenset(a)
                C = iset - A
                s_a, s_c = sup.get(A), sup.get(C)
                if not s_a or not s_c:
                    continue
                conf = s_ac / s_a
                lift = conf / s_c
                if conf + 1e-12 < min_conf or lift + 1e-12 < min_lift:
                    continue
                conv = float("inf") if conf >= 1 - 1e-12 else (1 - s_c) / (1 - conf)
                recs.append((A, C, s_ac, conf, lift, s_ac - s_a * s_c, conv))
    if not recs:
        return pd.DataFrame(columns=cols)
    r = pd.DataFrame(recs, columns=["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"])
    out = pd.DataFrame({
        "Antecedent": r["antecedents"].map(fmt_set),
        "Consequent": r["consequents"].map(fmt_set),
        "Jumlah Transaksi": (r["support"] * n_tx).round().astype(int),
        "Support": r["support"], "Confidence": r["confidence"], "Lift": r["lift"],
        "Leverage": r["leverage"], "Conviction": r["conviction"],
        "antecedents": r["antecedents"], "consequents": r["consequents"],
    })
    out.insert(0, "Aturan", out["Antecedent"] + "  →  " + out["Consequent"])
    return out.sort_values(["Lift", "Confidence"], ascending=False).reset_index(drop=True)


def rules_for_display(rules: pd.DataFrame) -> pd.DataFrame:
    d = rules.drop(columns=["antecedents", "consequents"], errors="ignore").copy()
    return d


def rules_for_export(rules: pd.DataFrame) -> pd.DataFrame:
    d = rules_for_display(rules)
    if "Conviction" in d:
        d["Conviction"] = d["Conviction"].map(lambda v: "∞" if np.isinf(v) else round(float(v), 4))
    for c in ["Support", "Confidence", "Lift", "Leverage"]:
        if c in d:
            d[c] = d[c].round(5)
    return d


# ---------------------------------------------------------------- kombinasi langsung dari basket
def item_stats(basket: pd.DataFrame) -> pd.DataFrame:
    n = max(len(basket), 1)
    cnt = basket.sum().astype(int)
    return pd.DataFrame({"Menu": cnt.index, "Jumlah Transaksi": cnt.values, "Support": cnt.values / n}) \
        .sort_values("Jumlah Transaksi", ascending=False).reset_index(drop=True)


def pair_matrix(basket: pd.DataFrame) -> pd.DataFrame:
    """Matriks co-occurrence (jumlah transaksi yang memuat kedua menu)."""
    X = basket.to_numpy(dtype=np.int32)
    return pd.DataFrame(X.T @ X, index=basket.columns, columns=basket.columns)


def pair_table(basket: pd.DataFrame, min_count: int = 1) -> pd.DataFrame:
    n = len(basket)
    co = pair_matrix(basket)
    cnt = np.diag(co.to_numpy()).copy()
    names = list(co.columns)
    rows = []
    M = co.to_numpy()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            c = int(M[i, j])
            if c >= min_count:
                sup = c / n
                rows.append((names[i], names[j], c, sup, c / cnt[i] if cnt[i] else 0, c / cnt[j] if cnt[j] else 0,
                             sup / ((cnt[i] / n) * (cnt[j] / n)) if cnt[i] and cnt[j] else 0))
    return pd.DataFrame(rows, columns=["Menu A", "Menu B", "Jumlah Transaksi", "Support", "Conf A→B", "Conf B→A", "Lift"]) \
        .sort_values(["Jumlah Transaksi", "Lift"], ascending=False).reset_index(drop=True)


def combo_stats(basket: pd.DataFrame, items: list[str]) -> dict:
    """Statistik langsung untuk kombinasi menu apa pun (bukan hanya yang lolos threshold)."""
    n = len(basket)
    if not items or n == 0 or any(i not in basket.columns for i in items):
        return {}
    both = basket[items].all(axis=1)
    c = int(both.sum())
    indiv = {i: int(basket[i].sum()) for i in items}
    exp = np.prod([indiv[i] / n for i in items])
    out = {"items": items, "count": c, "support": c / n, "individual": indiv,
           "lift": (c / n) / exp if exp > 0 else float("nan"), "n": n}
    if len(items) >= 2:
        confs = {}
        for t in items:
            others = [i for i in items if i != t]
            ac = int(basket[others].all(axis=1).sum())
            confs[t] = c / ac if ac else float("nan")
        out["conf_to"] = confs  # P(t | semua lainnya)
    return out


# ---------------------------------------------------------------- bundling
PRIORITY_ORDER = ["Tinggi", "Sedang", "Uji Coba"]


def _theme_name(cats: set[str]) -> str:
    drinks = {"Hot Coffee", "Iced Coffee", "Iced Tea", "Juice", "Non Coffee", "Soft Drink"}
    if "Makanan Berat" in cats:
        return "Paket Kenyang"
    if "Snack" in cats and cats & drinks:
        return "Paket Teman Santai"
    if len(cats & drinks) >= 2 and len(cats) >= 2:
        return "Paket Duo Minuman"
    if cats <= {"Hot Coffee", "Iced Coffee"}:
        return "Paket Pecinta Kopi"
    return "Paket Kombinasi"


def build_bundles(rules: pd.DataFrame, menu_info: pd.DataFrame, discounts: dict[str, float]) -> pd.DataFrame:
    """Satu rekomendasi per itemset (aturan terbaik), diberi skor, prioritas, harga paket, dan strategi."""
    cols = ["Peringkat", "Nama Paket", "Menu Paket", "Pemicu (Antecedent)", "Tambahan (Consequent)", "Kategori",
            "Jumlah Transaksi", "Support", "Confidence", "Lift", "Skor", "Prioritas", "Harga Normal",
            "Diskon (%)", "Harga Paket", "Estimasi Omzet Paket", "Strategi Promosi"]
    if rules.empty:
        return pd.DataFrame(columns=cols)

    r = rules.copy()
    r["items"] = [frozenset(a | c) for a, c in zip(r["antecedents"], r["consequents"])]

    def norm(s: pd.Series) -> pd.Series:
        rng = s.max() - s.min()
        return (s - s.min()) / rng if rng > 0 else pd.Series(0.5, index=s.index)

    # skor 0-100: lift 40%, confidence 30%, support (frekuensi pembelian) 30%
    r["Skor"] = 100 * (0.4 * norm(r["Lift"]) + 0.3 * norm(r["Confidence"]) + 0.3 * norm(r["Support"]))
    best = r.sort_values(["Skor", "Lift"], ascending=False).drop_duplicates("items").reset_index(drop=True)

    cat_map = menu_info.set_index("Menu")["Kategori"].to_dict()
    price_map = menu_info.set_index("Menu")["Harga"].to_dict()

    # Prioritas: persentil skor (25% teratas = Tinggi, 40% berikutnya = Sedang) dengan batas pengaman:
    # kombinasi < 5 transaksi atau lift < 1 selalu "Uji Coba".
    q_hi, q_mid = best["Skor"].quantile(0.75), best["Skor"].quantile(0.35)

    def priority(row) -> str:
        if row["Jumlah Transaksi"] < 5 or row["Lift"] < 1.0:
            return "Uji Coba"
        if row["Skor"] >= q_hi and row["Jumlah Transaksi"] >= 10 and row["Lift"] >= 1.2:
            return "Tinggi"
        if row["Skor"] >= q_mid:
            return "Sedang"
        return "Uji Coba"

    best["Prioritas"] = best.apply(priority, axis=1)
    rows = []
    for _, x in best.iterrows():
        items = sorted(x["items"])
        cats = {cat_map.get(i, "Lainnya") for i in items}
        normal = float(sum(price_map.get(i, np.nan) for i in items))
        disc = discounts.get(x["Prioritas"], 0.0)
        pkg = round(normal * (1 - disc / 100) / 500) * 500 if not np.isnan(normal) else np.nan
        trig = x["Antecedent"]
        if x["Prioritas"] == "Tinggi":
            strat = (f"Jadikan paket tetap di menu & materi promosi utama; tawarkan di kasir saat pelanggan memesan {trig}.")
        elif x["Prioritas"] == "Sedang":
            strat = (f"Promo terbatas 2–4 minggu; upsell {x['Consequent']} ketika {trig} dipesan, lalu evaluasi kenaikan penjualan.")
        else:
            strat = "Uji coba kecil (rekomendasi barista/kasir) karena frekuensi atau lift masih rendah; pantau sebelum dijadikan paket."
        rows.append({
            "Nama Paket": f"{_theme_name(cats)}: {' + '.join(items)}",
            "Menu Paket": " + ".join(items), "Pemicu (Antecedent)": trig, "Tambahan (Consequent)": x["Consequent"],
            "Kategori": ", ".join(sorted(cats)), "Jumlah Transaksi": int(x["Jumlah Transaksi"]),
            "Support": x["Support"], "Confidence": x["Confidence"], "Lift": x["Lift"], "Skor": x["Skor"],
            "Prioritas": x["Prioritas"], "Harga Normal": normal, "Diskon (%)": disc, "Harga Paket": pkg,
            "Estimasi Omzet Paket": pkg * x["Jumlah Transaksi"] if not np.isnan(pkg) else np.nan,
            "Strategi Promosi": strat,
        })
    out = pd.DataFrame(rows)
    out["_p"] = out["Prioritas"].map({p: i for i, p in enumerate(PRIORITY_ORDER)})
    out = out.sort_values(["_p", "Skor"], ascending=[True, False]).drop(columns="_p").reset_index(drop=True)
    out.insert(0, "Peringkat", np.arange(1, len(out) + 1))
    return out[cols]


@dataclass
class AnalysisContext:
    """Seluruh hasil analisis aktif; dipakai halaman, chatbot, dan laporan."""
    fd: FilteredData
    menu_info: pd.DataFrame
    min_support: float
    max_len: int
    min_conf: float
    min_lift: float
    itemsets: pd.DataFrame
    rules: pd.DataFrame
    bundles: pd.DataFrame
    discounts: dict = field(default_factory=dict)
    source_name: str = "Dataset_Penjualan_CafeBundle.xlsx"
