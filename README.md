# CafeBundle — FP-Growth Market Basket Dashboard

Penerapan Algoritma FP-Growth untuk Menemukan Pola Kombinasi Pembelian Menu sebagai Rekomendasi Bundling pada Cafe Pantai Raden Intan.

## Menjalankan
Butuh Python 3.10+ (diuji pada 3.12).
```bash
python -m venv .venv
.venv\Scripts\activate        # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
python -m streamlit run app.py
```
Browser terbuka otomatis di http://localhost:8501.
Dataset default: `data/Dataset_Penjualan_CafeBundle.xlsx` (dapat diganti lewat sidebar → Sumber Data, kolom harus sama). Logo: `assets/logo.png`.

## Struktur
- `app.py` — navigasi, filter (periode, kategori), parameter FP-Growth, orkestrasi
- `src/data.py` — load, preprocessing, parsing menu & qty, transaction-item matrix
- `src/mining.py` — FP-Growth (implementasi internal), association rules (support, confidence, lift, leverage, conviction), skor & bundling
- `src/fptree.py` — FP-Tree, header table, conditional pattern base, visualisasi
- `src/chatbot.py` — chatbot berbasis hasil aktual (opsional mode LLM jika `ANTHROPIC_API_KEY` + paket `anthropic`)
- `src/exports.py` — ekspor Excel, CSV (zip), PDF
- `src/pages_a.py`, `src/pages_b.py`, `src/components.py`, `src/styles.py` — halaman & tema

## Catatan metodologi
- ID transaksi = `Nomor`; item = menu hasil parsing `Nama Menu & Jumlah` (matrix boolean).
- Harga satuan tidak ada di dataset: diturunkan dari `Total Harga` (least squares) dan diverifikasi cocok 100% pada seluruh transaksi.
- Skor bundling = 40% lift + 30% confidence + 30% support (min–max); diskon bundling adalah simulasi yang dapat diatur di sidebar.
- Pola dengan jumlah transaksi kecil perlu divalidasi lewat uji coba promosi.
