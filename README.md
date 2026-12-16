# 🛵 From Data to Insight: Analisis Operasional Pengantaran Zomato

Analisis faktor-faktor yang memengaruhi lama pengantaran (`Time_taken (min)`) pada **Zomato Delivery Operations Analytics Dataset**, lengkap dengan dashboard interaktif Streamlit. Proyek mengikuti kerangka **CRISP-DM**: Business Understanding → Data Understanding → Data Preparation → EDA → Modeling → Evaluation → Deployment.

**Penulis:** Rahmad Febriansyah

## Pertanyaan bisnis

1. Faktor operasional apa yang paling memperlambat pengantaran? (lalu lintas, cuaca, antaran ganda, festival, jenis kota)
2. Kapan permintaan memuncak, dan apakah waktu antar ikut memburuk pada jam tersebut?
3. Apakah karakteristik kurir dan kendaraan (rating, umur, kondisi kendaraan) berpengaruh?
4. Kombinasi kondisi apa yang paling berisiko menghasilkan pengantaran lambat (> 40 menit)?

## Struktur proyek

```
.
├── app.py              # Dashboard Streamlit
├── notebook.ipynb      # Analisis lengkap (cleaning, EDA, modeling, insight)
├── requirements.txt    # Dependensi Python
├── data/
│   └── Zomato Dataset.csv   # Data mentah
└── README.md
```

## Cara menjalankan

```bash
# 1. Buat dan aktifkan virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux

# 2. Install dependensi
pip install -r requirements.txt

# 3. Jalankan dashboard
streamlit run app.py
```

Dashboard akan terbuka di `http://localhost:8501`.

> Dashboard membaca data mentah `data/Zomato Dataset.csv` (atau `data/Zomato_Dataset.csv`) dan menjalankan pipeline cleaning yang sama dengan notebook, jadi notebook tidak perlu dijalankan terlebih dahulu.

## Isi dashboard

| Tab | Isi |
|---|---|
| **Faktor operasional** | Selisih rata-rata waktu antar per faktor; rata-rata per lalu lintas, antaran ganda, cuaca, festival, jenis kota, dan jenis pesanan |
| **Pola waktu** | Volume order dan rata-rata waktu antar per jam, komposisi lalu lintas per jam, pola per hari |
| **Kurir & kendaraan** | Pengaruh rating, umur, kondisi kendaraan, dan jarak; ringkasan per jenis kendaraan |
| **Kombinasi berisiko** | Heatmap % order > 40 menit (cuaca × lalu lintas), tabel kombinasi paling berisiko, rekomendasi operasional |
| **Data** | Tabel data bersih, unduhan CSV hasil filter, ringkasan langkah cleaning |

Filter di sidebar (tanggal, kota, lalu lintas, cuaca, kendaraan, festival, antaran ganda) berlaku untuk semua tab, termasuk KPI di bagian atas.

## Data cleaning

| Masalah | Tindakan |
|---|---|
| Data dummy (rating 6 / umur 15) | Dihapus |
| Koordinat restoran negatif | Diubah ke nilai absolut |
| Koordinat 0 (tidak tercatat) | Jarak = NaN, baris dipertahankan |
| Jam dalam format pecahan hari Excel | Dikonversi ke menit |
| Missing value | Median per kurir / modus |
| Ejaan `Metropolitian` | Diganti `Metropolitan` |

Fitur baru: `distance_km` (Haversine), `prep_time`, `order_hour`, `day_name`, `is_weekend`, `is_late` (> 40 menit).

## Insight utama

- **Antaran ganda** adalah faktor terkuat yang dapat dikendalikan: 22,9 menit (0 antaran) → 47,8 menit (3 antaran).
- **Lalu lintas × cuaca** saling memperkuat: lalu lintas *Jam* rata-rata 31,2 menit vs 21,4 menit untuk *Low*. Ditambah cuaca Cloudy/Fog, ±35% order terlambat.
- **Jam 19.00–21.00** adalah titik kritis. Penyebabnya lalu lintas, bukan volume order.
- **Festival** dan wilayah **Semi-Urban** sangat lambat, tetapi sampelnya kecil.
- **Rating kurir** rendah dan **kondisi kendaraan** buruk berkaitan dengan pengantaran yang lebih lama.
- Model **Random Forest** menjelaskan ±82% variasi waktu antar (R² = 0,818; MAE = 3,16 menit).

## Keterbatasan

Data hanya mencakup ±2 bulan (Feb–Apr 2022). Jarak dihitung sebagai garis lurus, bukan rute jalan. Sekitar 8% baris tidak memiliki koordinat yang valid.
