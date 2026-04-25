# AirCluster — K-Means Clustering Penumpang Pesawat

Aplikasi web Flask untuk clustering penumpang pesawat berdasarkan kepuasan dan kualitas layanan menggunakan algoritma K-Means.

## Struktur Proyek
```
flask_kmeans/
├── app.py                    # Backend Flask utama
├── airline_passengers.csv    # Dataset default
├── requirements.txt          # Dependensi Python
├── templates/
│   ├── base.html             # Template dasar (navbar, footer)
│   ├── index.html            # Halaman beranda & upload
│   ├── preview.html          # Preview data & analisis K optimal
│   ├── result.html           # Hasil clustering & visualisasi
│   └── about.html            # Tentang aplikasi
└── README.md
```

## Cara Menjalankan Lokal

1. **Install dependensi:**
```bash
pip install -r requirements.txt
```

2. **Jalankan aplikasi:**
```bash
python app.py
```

3. **Buka browser:** `http://127.0.0.1:5000`

## Fitur Aplikasi

- ✅ Upload dataset CSV atau gunakan dataset bawaan
- ✅ Preprocessing otomatis (hapus duplikat, missing values, normalisasi)
- ✅ Analisis K optimal: Elbow Method & Silhouette Score
- ✅ Clustering K-Means dengan K yang dapat dikustomisasi (2-8)
- ✅ Visualisasi: Scatter Plot, Bar Chart Distribusi, Radar Chart
- ✅ Tabel rata-rata fitur per cluster
- ✅ Interpretasi otomatis setiap cluster
- ✅ UI responsif dengan Bootstrap 5

## Dataset

**Airline Passenger Satisfaction** (Kaggle)
- ~25.976 data penumpang pesawat
- 14 fitur layanan: wifi, makanan, kursi, entertainment, dll.
- Sumber: https://www.kaggle.com/datasets/teejmahal20/airline-passenger-satisfaction

## Deployment (Render.com)

1. Push ke GitHub
2. Buat akun di [render.com](https://render.com)
3. New Web Service → Connect GitHub repo
4. Build Command: `pip install -r requirements.txt`
5. Start Command: `gunicorn app:app`

## Teknologi

| Teknologi | Fungsi |
|-----------|--------|
| Flask | Web framework backend |
| Scikit-learn | Algoritma K-Means & preprocessing |
| Pandas & NumPy | Pemrosesan data |
| Matplotlib & Seaborn | Visualisasi grafik |
| Bootstrap 5 | UI/UX frontend |

## Referensi

- Modul Praktikum Kecerdasan Buatan BAB 6 — Universitas Bale Bandung
- Scikit-learn Documentation: https://scikit-learn.org/stable/modules/clustering.html#k-means
