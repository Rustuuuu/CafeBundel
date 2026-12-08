"""Ekspor hasil analisis ke Excel, CSV, dan PDF."""

from __future__ import annotations

import io
import zipfile
from datetime import datetime

import numpy as np
import pandas as pd
from reportlab.graphics.charts.barcharts import HorizontalBarChart
from reportlab.graphics.shapes import Drawing
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from .data import rupiah
from .mining import AnalysisContext, item_stats, rules_for_export
from .styles import LOGO_PATH

TITLE = ("CafeBundle: Penerapan Algoritma FP-Growth untuk Menemukan Pola Kombinasi Pembelian Menu "
         "sebagai Rekomendasi Bundling pada Cafe Pantai Raden Intan")


def itemsets_export(ctx: AnalysisContext) -> pd.DataFrame:
    f = ctx.itemsets
    if f.empty:
        return pd.DataFrame(columns=["Itemset", "Panjang", "Jumlah Transaksi", "Support"])
    return pd.DataFrame({"Itemset": f["Itemset"], "Panjang": f["Panjang"], "Jumlah Transaksi": f["Jumlah Transaksi"],
                         "Support": f["support"].round(5)})


def data_export(ctx: AnalysisContext) -> pd.DataFrame:
    d = ctx.fd.tx.drop(columns=["Total Harga Terfilter"], errors="ignore").copy()
    d["Tanggal"] = d["Tanggal"].dt.strftime("%Y-%m-%d")
    d["Hari"] = d["Hari"].astype(str)
    return d


def bundles_export(ctx: AnalysisContext) -> pd.DataFrame:
    b = ctx.bundles.copy()
    for c in ["Support", "Confidence"]:
        if c in b:
            b[c] = b[c].round(5)
    for c in ["Lift", "Skor"]:
        if c in b:
            b[c] = b[c].round(3)
    return b


def parameter_table(ctx: AnalysisContext) -> pd.DataFrame:
    fd = ctx.fd
    return pd.DataFrame({"Parameter": ["Dataset", "Periode", "Kategori", "Mode filter kategori", "Jumlah transaksi", "Minimum support",
                                       "Minimum confidence", "Minimum lift", "Maks. panjang itemset", "Diskon bundling"],
                         "Nilai": [str(x) for x in [ctx.source_name, f"{fd.start:%Y-%m-%d} s.d. {fd.end:%Y-%m-%d}", ", ".join(fd.categories),
                                   "Hanya item pada kategori" if fd.mode == "items" else "Transaksi yang memuat kategori", fd.n_tx,
                                   f"{ctx.min_support * 100:.2f}%", f"{ctx.min_conf * 100:.0f}%", ctx.min_lift, ctx.max_len,
                                   ", ".join(f"{k}: {v:.0f}%" for k, v in ctx.discounts.items())]]})


def tables(ctx: AnalysisContext) -> dict[str, pd.DataFrame]:
    return {
        "Data Transaksi": data_export(ctx), "Frequent Itemsets": itemsets_export(ctx),
        "Association Rules": rules_for_export(ctx.rules), "Rekomendasi Bundling": bundles_export(ctx),
    }


def to_excel(ctx: AnalysisContext) -> bytes:
    buf = io.BytesIO()
    sheets = {"Parameter": parameter_table(ctx), **tables(ctx),
              "Statistik Menu": item_stats(ctx.fd.basket).assign(Support=lambda d: d["Support"].round(5))}
    with pd.ExcelWriter(buf, engine="xlsxwriter", engine_kwargs={"options": {"nan_inf_to_errors": True}}) as xw:
        wb = xw.book
        head = wb.add_format({"bold": True, "font_color": "white", "bg_color": "#4338CA", "border": 1, "valign": "vcenter", "text_wrap": True})
        for name, df in sheets.items():
            df = df.copy()
            for c in df.columns:
                if df[c].dtype.kind in "fc":
                    df[c] = df[c].replace([np.inf, -np.inf], np.nan)
            df.to_excel(xw, sheet_name=name[:31], index=False)
            ws = xw.sheets[name[:31]]
            for i, c in enumerate(df.columns):
                ws.write(0, i, c, head)
                width = min(60, max(len(str(c)) + 3, int(df[c].astype(str).str.len().quantile(0.9)) + 2 if len(df) else 10))
                ws.set_column(i, i, width)
            ws.freeze_panes(1, 0)
            if len(df):
                ws.autofilter(0, 0, len(df), len(df.columns) - 1)
    return buf.getvalue()


def to_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8-sig")


def to_zip_csv(ctx: AnalysisContext) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, df in tables(ctx).items():
            z.writestr(name.lower().replace(" ", "_") + ".csv", to_csv(df))
    return buf.getvalue()


# ------------------------------------------------------------------ PDF
def _bar(title: str, labels: list[str], values: list[float], color) -> list:
    n = len(labels)
    d = Drawing(480, 18 * n + 40)
    ch = HorizontalBarChart()
    ch.x, ch.y, ch.width, ch.height = 170, 10, 290, 18 * n + 14
    ch.data = [values[::-1]]
    ch.categoryAxis.categoryNames = [l[:34] for l in labels[::-1]]
    ch.categoryAxis.labels.fontSize = 7
    ch.valueAxis.labels.fontSize = 7
    ch.bars[0].fillColor = color
    ch.barWidth = 9
    d.add(ch)
    return [Paragraph(f"<b>{title}</b>", getSampleStyleSheet()["Normal"]), d]


def _table(df: pd.DataFrame, widths: list[float] | None = None, font: int = 7) -> Table:
    data = [list(df.columns)] + [[str(x) for x in r] for r in df.itertuples(index=False)]
    st = ParagraphStyle("c", fontSize=font, leading=font + 2)
    data = [[Paragraph(f"<b>{c}</b>", ParagraphStyle("h", fontSize=font, leading=font + 2, textColor=colors.white)) for c in data[0]]] + \
           [[Paragraph(c, st) for c in r] for r in data[1:]]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#4338CA")),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F1F5FF")]),
                           ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#CBD5E1")), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def to_pdf(ctx: AnalysisContext, summary_text: str) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm,
                            title="Laporan CafeBundle", author="CafeBundle")
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], fontSize=15, leading=19, textColor=colors.HexColor("#0F1B3D"))
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], fontSize=12, textColor=colors.HexColor("#4338CA"), spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["BodyText"], fontSize=9, leading=13)
    fd = ctx.fd
    el: list = []
    if LOGO_PATH.is_file():
        el.append(Image(str(LOGO_PATH), width=2.6 * cm, height=2.6 * cm))
    el += [Spacer(1, 6), Paragraph(TITLE, h1),
           Paragraph(f"Universitas Teknokrat Indonesia · Dibuat {datetime.now():%d %B %Y %H:%M}", ParagraphStyle("s", parent=body, alignment=1, textColor=colors.grey)),
           Spacer(1, 8), Paragraph("1. Parameter & Dataset", h2), _table(parameter_table(ctx), [4.5 * cm, 13 * cm], 8)]
    L = fd.lines
    kp = pd.DataFrame({"Indikator": ["Transaksi", "Menu unik", "Kategori", "Total item", "Omzet", "Frequent itemsets", "Association rules", "Rekomendasi bundling"],
                       "Nilai": [f"{fd.n_tx:,}".replace(",", "."), L["Menu"].nunique(), L["Kategori"].nunique(), int(L["Qty"].sum()), rupiah(L["Subtotal"].sum()),
                                 len(ctx.itemsets), len(ctx.rules), len(ctx.bundles)]})
    el += [Spacer(1, 6), _table(kp, [6 * cm, 6 * cm], 8), Paragraph("2. Ringkasan Temuan", h2)]
    for line in summary_text.split("\n"):
        if line.strip():
            el.append(Paragraph(line.replace("**", "").replace("*", ""), body))
    top = item_stats(fd.basket).head(10)
    el += [Paragraph("3. Menu Paling Sering Dibeli", h2)] + _bar("Jumlah transaksi per menu (10 teratas)", list(top["Menu"]), list(top["Jumlah Transaksi"]), colors.HexColor("#14B8A6"))
    multi = ctx.itemsets[ctx.itemsets["Panjang"] >= 2].head(10)
    el.append(Paragraph("4. Frequent Itemsets (FP-Growth)", h2))
    if multi.empty:
        el.append(Paragraph("Tidak ada itemset ≥ 2 item pada parameter ini.", body))
    else:
        el += _bar("Support (%) itemset 10 teratas", list(multi["Itemset"]), [round(v * 100, 3) for v in multi["support"]], colors.HexColor("#7C3AED"))
        el.append(_table(pd.DataFrame({"Itemset": multi["Itemset"], "Transaksi": multi["Jumlah Transaksi"], "Support": multi["support"].map(lambda v: f"{v*100:.2f}%")}),
                         [11 * cm, 3 * cm, 3.5 * cm], 8))
    el.append(PageBreak())
    el.append(Paragraph("5. Association Rules (15 teratas menurut lift)", h2))
    if ctx.rules.empty:
        el.append(Paragraph("Tidak ada aturan yang lolos ambang.", body))
    else:
        r = ctx.rules.head(15)
        el.append(_table(pd.DataFrame({"Aturan": r["Aturan"], "Trans.": r["Jumlah Transaksi"], "Support": r["Support"].map(lambda v: f"{v*100:.2f}%"),
                                       "Conf.": r["Confidence"].map(lambda v: f"{v*100:.1f}%"), "Lift": r["Lift"].map(lambda v: f"{v:.2f}"),
                                       "Conv.": r["Conviction"].map(lambda v: "∞" if np.isinf(v) else f"{v:.2f}")}),
                         [8.2 * cm, 1.3 * cm, 1.7 * cm, 1.7 * cm, 1.4 * cm, 1.4 * cm], 7))
    el.append(Paragraph("6. Rekomendasi Bundling (10 teratas)", h2))
    if ctx.bundles.empty:
        el.append(Paragraph("Belum ada rekomendasi bundling.", body))
    else:
        b = ctx.bundles.head(10)
        el.append(_table(pd.DataFrame({"#": b["Peringkat"], "Paket": b["Menu Paket"], "Prioritas": b["Prioritas"], "Trans.": b["Jumlah Transaksi"],
                                       "Lift": b["Lift"].map(lambda v: f"{v:.1f}"), "Harga Paket": b["Harga Paket"].map(rupiah)}),
                         [0.8 * cm, 8 * cm, 1.9 * cm, 1.4 * cm, 1.3 * cm, 2.6 * cm], 7))
        el.append(Spacer(1, 6))
        for _, x in b.head(5).iterrows():
            el.append(Paragraph(f"<b>{int(x['Peringkat'])}. {x['Menu Paket']}</b> — {x['Strategi Promosi']}", body))
    el += [Paragraph("7. Catatan Metodologi", h2),
           Paragraph("Transaction-item matrix dibentuk dari kolom Nomor (ID transaksi) dan Nama Menu & Jumlah (parsing). Frequent itemsets dihitung dengan FP-Growth (implementasi internal). "
                     "Harga satuan diturunkan dari Total Harga dan diverifikasi konsisten dengan seluruh transaksi. Diskon bundling adalah simulasi usulan yang dapat disesuaikan; "
                     "keputusan akhir perlu validasi uji coba promosi.", body)]
    doc.build(el)
    return buf.getvalue()


def build_summary(ctx: AnalysisContext) -> str:
    fd = ctx.fd
    lines = [f"Analisis memakai {fd.n_tx:,}".replace(",", ".") + f" transaksi ({fd.start:%d %b %Y} – {fd.end:%d %b %Y}) dengan minimum support {ctx.min_support*100:.2f}%, "
             f"minimum confidence {ctx.min_conf*100:.0f}% dan minimum lift {ctx.min_lift:.2f}."]
    lines.append(f"FP-Growth menemukan {len(ctx.itemsets)} frequent itemsets, menghasilkan {len(ctx.rules)} association rules dan {len(ctx.bundles)} kandidat bundling.")
    top = item_stats(fd.basket).head(3)
    if len(top):
        lines.append("Menu paling sering dibeli: " + ", ".join(f"{r.Menu} ({r._2} transaksi)" for r in top.itertuples()) + ".")
    if not ctx.rules.empty:
        b = ctx.rules.iloc[0]
        lines.append(f"Aturan dengan lift tertinggi: {b['Aturan']} (lift {b['Lift']:.2f}, confidence {b['Confidence']*100:.1f}%, {int(b['Jumlah Transaksi'])} transaksi).")
    if not ctx.bundles.empty:
        hi = int((ctx.bundles["Prioritas"] == "Tinggi").sum())
        t = ctx.bundles.iloc[0]
        lines.append(f"Terdapat {hi} bundling berprioritas tinggi; peringkat pertama: {t['Menu Paket']} dengan harga paket usulan {rupiah(t['Harga Paket'])}.")
    lines.append("Catatan: kombinasi dengan jumlah transaksi kecil perlu divalidasi melalui uji coba promosi sebelum dijadikan paket permanen.")
    return "\n".join(lines)
