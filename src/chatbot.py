"""AI Chatbot berbasis hasil analisis aktual (dataset, FP-Growth, rules, bundling).

Seluruh angka dihitung langsung dari konteks analisis; bila data tidak tersedia, chatbot menyatakannya.
Mode LLM (opsional) hanya aktif jika ANTHROPIC_API_KEY tersedia dan tetap dibatasi pada fakta konteks.
"""

from __future__ import annotations

import difflib
import os
import re

import numpy as np
import pandas as pd

from .data import rupiah
from .mining import AnalysisContext, combo_stats, item_stats, pair_table

SUGGESTIONS = [
    "Ringkas dataset yang sedang dianalisis",
    "Menu apa yang paling sering dibeli?",
    "Tampilkan 5 aturan asosiasi dengan lift tertinggi",
    "Apa rekomendasi bundling terbaik?",
    "Apa yang sering dibeli bersama Americano (Iced)?",
    "Jelaskan arti lift dan conviction",
]

DEFINITIONS = {
    "support": "**Support** = proporsi transaksi yang memuat itemset. Contoh: support 0,5% berarti kombinasi muncul pada 5 dari 1.000 transaksi. Mengukur *seberapa sering* kombinasi dibeli.",
    "confidence": "**Confidence** (A → B) = P(B | A), yaitu peluang B dibeli ketika A sudah dibeli. Mengukur *seberapa andal* aturan, tetapi bisa tinggi hanya karena B memang populer.",
    "lift": "**Lift** = confidence ÷ support(B). Lift > 1 berarti A dan B dibeli bersama lebih sering daripada kebetulan; lift = 1 independen; lift < 1 saling menjauhi. Semakin besar, semakin kuat hubungan.",
    "conviction": "**Conviction** = (1 − support(B)) ÷ (1 − confidence). Nilai > 1 berarti aturan lebih baik daripada tebakan acak; ∞ berarti aturan tidak pernah gagal pada data (confidence = 100%).",
    "leverage": "**Leverage** = support(A,B) − support(A)·support(B). Selisih frekuensi gabungan aktual dengan yang diharapkan jika independen; > 0 berarti ada asosiasi positif.",
    "fp-growth": "**FP-Growth** menemukan frequent itemsets tanpa membuat kandidat: (1) hitung support tiap item, (2) urutkan item dari paling sering, (3) bangun FP-Tree terkompresi, (4) telusuri conditional pattern base tiap item untuk mendapat pola yang memenuhi minimum support.",
    "fp-tree": "**FP-Tree** adalah struktur pohon prefix yang memampatkan seluruh transaksi; node menyimpan item & count, dan header table menautkan semua node dengan item yang sama (node-link).",
    "itemset": "**Frequent itemset** adalah kombinasi menu yang support-nya ≥ minimum support yang Anda atur.",
    "rule": "**Association rule** berbentuk A → B: pelanggan yang membeli A cenderung membeli B. Dinilai dengan support, confidence, lift, dan conviction.",
    "bundling": "**Bundling** adalah paket menu bertema yang dijual dengan harga khusus. Di aplikasi ini rekomendasi dibuat dari aturan asosiasi dan diberi skor (lift 40%, confidence 30%, support 30%).",
}


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", str(s).lower())).strip()


def find_menus(q: str, menus: list[str]) -> list[str]:
    nq = f" {_norm(q)} "
    found, rest = [], nq
    for m in sorted(menus, key=lambda x: -len(_norm(x))):
        nm = f" {_norm(m)} "
        if nm in rest:
            found.append(m)
            rest = rest.replace(nm, " ", 1)
    if found:
        return found
    for m in menus:  # nama dasar tanpa (Hot)/(Iced)
        base = _norm(re.sub(r"\(.*?\)", "", m))
        if base and f" {base} " in nq:
            found.append(m)
    if found:
        return found
    words = [w for w in _norm(q).split() if len(w) > 3]
    names = {_norm(m): m for m in menus}
    for w in words:
        close = difflib.get_close_matches(w, [n.split()[0] for n in names], n=1, cutoff=0.84)
        if close:
            found += [m for n, m in names.items() if n.split()[0] == close[0]]
    return list(dict.fromkeys(found))


def _n_requested(q: str, default: int = 5) -> int:
    m = re.search(r"\b(\d{1,2})\b", q)
    return max(1, min(int(m.group(1)), 15)) if m else default


def _pct(x: float, d: int = 2) -> str:
    return f"{x * 100:.{d}f}%".replace(".", ",")


def _num(x: float, d: int = 2) -> str:
    return "∞" if np.isinf(x) else f"{x:.{d}f}".replace(".", ",")


def _i(n) -> str:
    return f"{int(n):,}".replace(",", ".")


def _md_table(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join(["---"] * len(headers)) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _params(ctx: AnalysisContext) -> str:
    return (f"min support {_pct(ctx.min_support)}, min confidence {_pct(ctx.min_conf, 0)}, min lift {_num(ctx.min_lift)}, "
            f"maks. panjang itemset {ctx.max_len}")


def _src(ctx: AnalysisContext, what: str) -> str:
    return f"\n\n<sub>Sumber: {what} · {_i(ctx.fd.n_tx)} transaksi aktif · {_params(ctx)}</sub>"


# ------------------------------------------------------------------ jawaban per topik
def a_overview(ctx: AnalysisContext) -> str:
    fd, L = ctx.fd, ctx.fd.lines
    n = fd.n_tx
    rev = L["Subtotal"].sum()
    return (f"**Ringkasan dataset aktif**\n\n"
            f"- Periode: **{fd.start:%d %b %Y} – {fd.end:%d %b %Y}**\n"
            f"- Transaksi: **{_i(n)}** · Menu unik: **{L['Menu'].nunique()}** · Kategori: **{L['Kategori'].nunique()}**\n"
            f"- Total item terjual: **{_i(L['Qty'].sum())}** · Rata-rata menu berbeda per transaksi: **{_num(fd.tx['Jumlah Menu'].mean())}**\n"
            f"- Omzet (dari Total Harga): **{rupiah(rev)}** · Rata-rata per transaksi: **{rupiah(rev / max(n, 1))}**\n"
            f"- Frequent itemsets: **{len(ctx.itemsets)}** · Association rules: **{len(ctx.rules)}** · Rekomendasi bundling: **{len(ctx.bundles)}**"
            ) + _src(ctx, "dataset Excel & hasil FP-Growth")


def a_top_menu(ctx: AnalysisContext, q: str) -> str:
    n = _n_requested(q)
    L = ctx.fd.lines
    g = L.groupby("Menu").agg(tx=("Nomor", "nunique"), qty=("Qty", "sum")).sort_values("tx", ascending=False)
    rows = [[i + 1, m, int(r.tx), _pct(r.tx / ctx.fd.n_tx), int(r.qty)] for i, (m, r) in enumerate(g.head(n).iterrows())]
    tq = g.sort_values("qty", ascending=False).index[0]
    return (f"**{n} menu paling sering muncul di transaksi:**\n\n" + _md_table(["#", "Menu", "Transaksi", "Support", "Total Qty"], rows)
            + f"\n\nMenu dengan kuantitas terjual terbanyak: **{tq}** ({int(g.loc[tq, 'qty'])} porsi).") + _src(ctx, "data transaksi terfilter")


def a_categories(ctx: AnalysisContext) -> str:
    g = ctx.fd.lines.groupby("Kategori").agg(tx=("Nomor", "nunique"), qty=("Qty", "sum"), rev=("Subtotal", "sum")) \
        .sort_values("qty", ascending=False)
    rows = [[k, int(r.tx), int(r.qty), rupiah(r.rev)] for k, r in g.iterrows()]
    return "**Kinerja per kategori (urut kuantitas):**\n\n" + _md_table(["Kategori", "Transaksi", "Qty", "Omzet"], rows) + _src(ctx, "data transaksi terfilter")


def a_itemsets(ctx: AnalysisContext, q: str) -> str:
    f = ctx.itemsets
    if f.empty:
        return "Belum ada frequent itemset pada parameter saat ini. Turunkan *minimum support* di sidebar." + _src(ctx, "FP-Growth")
    n = _n_requested(q)
    multi = f[f["Panjang"] >= 2]
    sizes = f["Panjang"].value_counts().sort_index()
    size_txt = ", ".join(f"{int(k)}-item: {int(v)}" for k, v in sizes.items())
    show = multi if ("kombinasi" in q.lower() or "pola" in q.lower() or "bersama" in q.lower()) and not multi.empty else f
    rows = [[i + 1, r["Itemset"], int(r["Jumlah Transaksi"]), _pct(r["support"])] for i, (_, r) in enumerate(show.head(n).iterrows())]
    return (f"FP-Growth menemukan **{len(f)} frequent itemsets** ({size_txt}).\n\n**Teratas berdasarkan support:**\n\n"
            + _md_table(["#", "Itemset", "Transaksi", "Support"], rows)) + _src(ctx, "FP-Growth (implementasi internal)")


def a_rules(ctx: AnalysisContext, q: str) -> str:
    r = ctx.rules
    if r.empty:
        return ("Belum ada aturan asosiasi yang lolos ambang saat ini. Coba turunkan *minimum confidence*, *minimum lift*, "
                "atau *minimum support*.") + _src(ctx, "association rules")
    n = _n_requested(q)
    ql = q.lower()
    key = "Confidence" if "confidence" in ql else "Support" if "support" in ql else "Lift"
    t = r.sort_values([key, "Lift"], ascending=False).head(n)
    rows = [[i + 1, x["Aturan"], int(x["Jumlah Transaksi"]), _pct(x["Support"]), _pct(x["Confidence"], 1), _num(x["Lift"]), _num(x["Conviction"])]
            for i, (_, x) in enumerate(t.iterrows())]
    note = ""
    if r["Jumlah Transaksi"].min() < 10:
        note = "\n\n⚠️ Beberapa aturan didukung < 10 transaksi; perlakukan sebagai indikasi awal, bukan kepastian."
    return (f"Terdapat **{len(r)} aturan** lolos ambang. **{n} teratas menurut {key.lower()}:**\n\n"
            + _md_table(["#", "Aturan (A → B)", "Transaksi", "Support", "Confidence", "Lift", "Conviction"], rows) + note) + _src(ctx, "association rules")


def a_bundles(ctx: AnalysisContext, q: str) -> str:
    b = ctx.bundles
    if b.empty:
        return "Belum ada rekomendasi bundling karena tidak ada aturan yang lolos ambang. Longgarkan parameter di sidebar." + _src(ctx, "rekomendasi bundling")
    n = min(_n_requested(q, 3), 10)
    parts = [f"**{n} rekomendasi bundling teratas** (dari {len(b)} kandidat; " + ", ".join(f"{k}: {v}" for k, v in b["Prioritas"].value_counts().items()) + "):"]
    for _, x in b.head(n).iterrows():
        parts.append(f"\n**{int(x['Peringkat'])}. {x['Menu Paket']}** · prioritas *{x['Prioritas']}*\n"
                     f"- Frekuensi: {int(x['Jumlah Transaksi'])} transaksi (support {_pct(x['Support'])}), confidence {_pct(x['Confidence'], 1)}, lift {_num(x['Lift'])}, skor {_num(x['Skor'], 1)}\n"
                     f"- Harga normal {rupiah(x['Harga Normal'])} → harga paket usulan **{rupiah(x['Harga Paket'])}** (diskon {x['Diskon (%)']:.0f}%)\n"
                     f"- Strategi: {x['Strategi Promosi']}")
    return "\n".join(parts) + _src(ctx, "rekomendasi bundling dari association rules")


def a_menu(ctx: AnalysisContext, menus: list[str]) -> str:
    basket = ctx.fd.basket
    m = menus[0]
    if m not in basket.columns:
        return f"Menu **{m}** tidak ada pada data aktif (mungkin tersaring oleh filter periode/kategori)." + _src(ctx, "data terfilter")
    n = len(basket)
    cnt = int(basket[m].sum())
    co = basket.loc[basket[m]].sum().drop(m)
    allc = basket.sum()
    df = pd.DataFrame({"co": co, "conf": co / max(cnt, 1), "lift": (co / max(cnt, 1)) / (allc.drop(m) / n)})
    top_co = df.sort_values("co", ascending=False).head(3)
    top_lift = df[df["co"] >= 5].sort_values("lift", ascending=False).head(3)
    info = ctx.menu_info.set_index("Menu").loc[m]
    out = [f"**{m}** ({info['Kategori']}, {rupiah(info['Harga'])}) dibeli pada **{cnt}** transaksi (support {_pct(cnt / n)})."]
    out.append("\n**Paling sering dibeli bersama (jumlah transaksi):**\n" + _md_table(
        ["Menu", "Bersama", "Confidence", "Lift"], [[i, int(r.co), _pct(r.conf, 1), _num(r.lift)] for i, r in top_co.iterrows()]))
    if not top_lift.empty:
        out.append("\n**Hubungan terkuat (lift, min. 5 transaksi bersama):**\n" + _md_table(
            ["Menu", "Bersama", "Confidence", "Lift"], [[i, int(r.co), _pct(r.conf, 1), _num(r.lift)] for i, r in top_lift.iterrows()]))
    rr = ctx.rules[[m in (a | c) for a, c in zip(ctx.rules["antecedents"], ctx.rules["consequents"])]] if not ctx.rules.empty else ctx.rules
    if not rr.empty:
        t = rr.sort_values("Lift", ascending=False).head(3)
        out.append("\n**Aturan asosiasi terkait:**\n" + "\n".join(
            f"- {x['Aturan']} — confidence {_pct(x['Confidence'], 1)}, lift {_num(x['Lift'])}" for _, x in t.iterrows()))
    bb = ctx.bundles[ctx.bundles["Menu Paket"].str.contains(re.escape(m))] if not ctx.bundles.empty else ctx.bundles
    if not bb.empty:
        x = bb.iloc[0]
        out.append(f"\n**Bundling terbaik berisi {m}:** {x['Menu Paket']} (prioritas {x['Prioritas']}, harga paket {rupiah(x['Harga Paket'])}).")
    else:
        out.append(f"\nTidak ada bundling yang memuat {m} pada ambang saat ini.")
    return "\n".join(out) + _src(ctx, "data terfilter, association rules, bundling")


def a_combo(ctx: AnalysisContext, menus: list[str]) -> str:
    st = combo_stats(ctx.fd.basket, menus)
    if not st:
        return "Salah satu menu tidak ada pada data aktif." + _src(ctx, "data terfilter")
    txt = (f"**Kombinasi {' + '.join(menus)}** muncul pada **{st['count']}** transaksi "
           f"(support {_pct(st['support'])}), lift **{_num(st['lift'])}**.\n\n")
    txt += "Penjualan individual: " + "; ".join(f"{k} = {v} transaksi" for k, v in st["individual"].items()) + ".\n\n"
    if len(menus) == 2:
        a, b = menus
        txt += f"- Confidence {a} → {b}: **{_pct(st['conf_to'][b], 1)}**\n- Confidence {b} → {a}: **{_pct(st['conf_to'][a], 1)}**\n\n"
    if st["count"] == 0:
        txt += "Kombinasi ini **tidak pernah** muncul pada data aktif."
    elif st["lift"] > 1.2:
        txt += "Lift > 1: kombinasi ini dibeli bersama **lebih sering** dari yang diharapkan secara kebetulan → kandidat bundling."
    elif st["lift"] < 0.8:
        txt += "Lift < 1: kedua menu cenderung **jarang** dibeli bersama → kurang cocok dibundel."
    else:
        txt += "Lift ≈ 1: hubungan lemah (mendekati kebetulan)."
    if st["count"] < 5:
        txt += "\n\n⚠️ Jumlah transaksi sangat kecil, simpulan kurang andal."
    return txt + _src(ctx, "perhitungan langsung pada transaction-item matrix")


def a_weekday(ctx: AnalysisContext) -> str:
    g = ctx.fd.tx.groupby("Hari", observed=True).size()
    top = g.idxmax()
    rows = [[d, int(v), _pct(v / g.sum(), 1)] for d, v in g.items()]
    return f"Hari tersibuk: **{top}** ({int(g.max())} transaksi).\n\n" + _md_table(["Hari", "Transaksi", "Porsi"], rows) + _src(ctx, "data transaksi terfilter")


def a_params(ctx: AnalysisContext) -> str:
    return ("**Parameter analisis aktif:**\n"
            f"- Minimum support: **{_pct(ctx.min_support)}** (≈ {int(np.ceil(ctx.min_support * ctx.fd.n_tx))} transaksi)\n"
            f"- Minimum confidence: **{_pct(ctx.min_conf, 0)}** · Minimum lift: **{_num(ctx.min_lift)}** · Maks. panjang itemset: **{ctx.max_len}**\n"
            f"- Periode: {ctx.fd.start:%d %b %Y} – {ctx.fd.end:%d %b %Y} · Kategori: {', '.join(ctx.fd.categories)}\n"
            f"- Diskon bundling: " + ", ".join(f"{k} {v:.0f}%" for k, v in ctx.discounts.items())
            + "\n\nParameter dapat diubah pada sidebar; jawaban chatbot mengikuti perubahan tersebut.")


def a_insights(ctx: AnalysisContext) -> str:
    if ctx.rules.empty:
        return "Belum ada aturan yang lolos ambang sehingga belum ada temuan pola. Longgarkan parameter." + _src(ctx, "association rules")
    r = ctx.rules
    best = r.iloc[0]
    strong = int((r["Lift"] >= 1.2).sum())
    pos = int((r["Lift"] > 1).sum())
    hi = ctx.bundles[ctx.bundles["Prioritas"] == "Tinggi"] if not ctx.bundles.empty else ctx.bundles
    txt = (f"**Temuan utama**\n- {pos} dari {len(r)} aturan memiliki lift > 1 (asosiasi positif); {strong} di antaranya lift ≥ 1,2.\n"
           f"- Aturan lift tertinggi: **{best['Aturan']}** (lift {_num(best['Lift'])}, confidence {_pct(best['Confidence'], 1)}, {int(best['Jumlah Transaksi'])} transaksi).\n"
           f"- Rekomendasi bundling prioritas tinggi: **{len(hi)}** paket.\n")
    if ctx.itemsets["Panjang"].max() >= 2:
        txt += "- Support kombinasi umumnya kecil karena menu sangat beragam (44 menu), jadi minimum support yang rendah diperlukan.\n"
    txt += "\n⚠️ Lift sangat tinggi pada kombinasi dengan transaksi sedikit perlu divalidasi melalui uji coba promosi."
    return txt + _src(ctx, "association rules & bundling")


def a_help() -> str:
    return ("Saya **CafeBundle AI**. Saya menjawab berdasarkan dataset & hasil FP-Growth yang sedang aktif, tanpa mengarang data. Contoh pertanyaan:\n"
            "- *Ringkas dataset* / *berapa transaksi dan omzet?*\n- *Menu terlaris* / *kategori terlaris*\n"
            "- *Frequent itemsets teratas* / *10 aturan dengan confidence tertinggi*\n- *Apa yang sering dibeli bersama Pempek?*\n"
            "- *Apakah Pempek dan Americano (Hot) cocok dibundel?*\n- *Rekomendasi bundling terbaik* / *strategi promosi*\n"
            "- *Jelaskan support, confidence, lift, conviction, FP-Growth*\n- *Parameter aktif* / *hari tersibuk* / *temuan utama*")


def a_fallback(ctx: AnalysisContext) -> str:
    return ("Maaf, saya belum menemukan jawaban untuk pertanyaan itu pada hasil analisis. Saya hanya menjawab dari dataset, frequent itemsets, "
            "association rules, dan rekomendasi bundling.\n\n" + a_help())


def answer(q: str, ctx: AnalysisContext, memory: dict) -> str:
    ql = q.lower().strip()
    menus_all = sorted(ctx.menu_info["Menu"])
    menus = find_menus(q, menus_all)

    if re.fullmatch(r"(halo|hai|hi|hello|selamat.*|bantuan|help|apa yang bisa.*)\W*", ql):
        return a_help()

    # definisi metrik
    if re.search(r"\b(apa itu|apa arti|arti|jelaskan|pengertian|definisi|maksud|cara membaca|rumus)\b", ql):
        hits = [v for k, v in DEFINITIONS.items() if k in ql or (k == "fp-growth" and "fp growth" in ql) or (k == "fp-tree" and "fp tree" in ql)
                or (k == "rule" and "aturan" in ql) or (k == "itemset" and "frequent" in ql)]
        if hits:
            return "\n\n".join(hits)

    # kombinasi dua menu atau lebih
    if len(menus) >= 2 and not re.search(r"\b(top|teratas|terbaik)\b", ql):
        memory["last_menu"] = menus[0]
        return a_combo(ctx, menus[:4])

    if len(menus) == 1:
        memory["last_menu"] = menus[0]
        return a_menu(ctx, menus)

    # pertanyaan lanjutan merujuk menu terakhir
    if memory.get("last_menu") and re.search(r"\b(menu (itu|tadi)|nya|tersebut|yang tadi)\b", ql) and re.search(r"(bersama|lift|bundl|paket|aturan|rule|kombinasi)", ql):
        return a_menu(ctx, [memory["last_menu"]])

    if re.search(r"(bundl|paket|promo|strategi|diskon|rekomendasi)", ql):
        return a_bundles(ctx, q)
    if re.search(r"(aturan|rule|association|asosiasi|confidence tertinggi|lift tertinggi|terkuat|conviction)", ql):
        return a_rules(ctx, q)
    if re.search(r"(frequent|itemset|pola|kombinasi|bersama)", ql):
        return a_itemsets(ctx, q)
    if re.search(r"(parameter|threshold|ambang|minimum|pengaturan|filter aktif)", ql):
        return a_params(ctx)
    if re.search(r"(kategori)", ql):
        return a_categories(ctx)
    if re.search(r"(terlaris|paling (laku|sering|banyak)|populer|top menu|best seller|terbanyak|favorit)", ql):
        return a_top_menu(ctx, q)
    if re.search(r"(hari|ramai|sibuk|weekday|weekend)", ql):
        return a_weekday(ctx)
    if re.search(r"(temuan|insight|kesimpulan|simpulan|valid|kuat|andal|interpretasi|menarik)", ql):
        return a_insights(ctx)
    if re.search(r"(dataset|data|ringkas|jumlah|berapa|periode|omzet|pendapatan|total|rata)", ql):
        return a_overview(ctx)
    return a_fallback(ctx)


# ------------------------------------------------------------------ mode LLM opsional
def llm_available() -> bool:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
        return True
    except Exception:
        return False


def build_llm_context(ctx: AnalysisContext) -> str:
    it = ctx.itemsets.head(15)[["Itemset", "Jumlah Transaksi", "support"]].to_string(index=False)
    ru = ctx.rules.head(15)[["Aturan", "Jumlah Transaksi", "Support", "Confidence", "Lift", "Conviction"]].to_string(index=False)
    bu = ctx.bundles.head(10)[["Menu Paket", "Prioritas", "Jumlah Transaksi", "Confidence", "Lift", "Harga Paket"]].to_string(index=False)
    return (f"RINGKASAN: {a_overview(ctx)}\nPARAMETER: {_params(ctx)}\nFREQUENT ITEMSETS:\n{it}\nRULES:\n{ru}\nBUNDLING:\n{bu}")


def llm_answer(q: str, ctx: AnalysisContext, history: list[dict], local: str) -> str | None:
    try:
        import anthropic
        client = anthropic.Anthropic()
        system = ("Anda asisten analisis data CafeBundle (Cafe Pantai Raden Intan). Jawab dalam Bahasa Indonesia HANYA berdasarkan konteks "
                  "dan fakta terhitung di bawah. Jangan mengarang angka, menu, atau aturan. Jika informasi tidak ada, katakan tidak tersedia. "
                  "Sebutkan caveat bila jumlah transaksi kecil.\n\n" + build_llm_context(ctx) + f"\n\nFAKTA TERHITUNG UNTUK PERTANYAAN INI:\n{local}")
        msgs = [{"role": m["role"], "content": m["content"]} for m in history[-6:]] + [{"role": "user", "content": q}]
        resp = client.messages.create(model="claude-sonnet-5-5", max_tokens=900, system=system, messages=msgs)
        return "".join(b.text for b in resp.content if getattr(b, "type", "") == "text") or None
    except Exception:
        return None
