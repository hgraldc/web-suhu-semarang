# Prediksi suhu maksimum Semarang

Aplikasi Streamlit untuk proyek Deep Learning MLP vs LSTM. Model di aplikasi adalah LSTM seed 2026 dari Run All Kaggle, yang terpilih berdasarkan MAE validasi. Aplikasi juga menampilkan perkiraan baseline menggunakan suhu pada tanggal terakhir dalam riwayat.

## Menjalankan di Windows

Ekstrak ZIP, lalu buka PowerShell dari folder yang berisi app.py. Gunakan Python 3.11, 3.12, atau 3.13.

    py -m venv .venv
    .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py

Buka alamat lokal yang ditampilkan di PowerShell. Port bawaan Streamlit adalah 8501.

## Cara memakai

- **Terbaru.** Aplikasi meminta 30 hari riwayat dari Open-Meteo dan menyiapkan 14 hari terakhir sesuai aturan notebook. Tanggal hari ini dan target besok dihitung dalam WIB. Suhu maksimum hari ini berupa estimasi Open-Meteo dan dapat berubah sebelum hari berakhir. Aplikasi mengecek ulang data setiap 15 menit selama halaman terbuka. Tombol **Perbarui data** mengambil ulang tanpa menunggu jadwal. Mode ini perlu internet.
- **Demo historis.** Pilih tanggal akhir riwayat dari arsip stasiun. Aplikasi menampilkan prediksi untuk tanggal sesudahnya dan suhu aktual jika tersedia. Mode ini bisa berjalan tanpa internet setelah dependensi terpasang.

Pada kedua mode, urutan input adalah hari terlama hingga terbaru. Aplikasi mengisi maksimal dua hari berturut-turut dengan suhu terakhir yang tersedia. Hari terakhir input memerlukan nilai dari sumber. Jendela yang masih kosong memunculkan pesan untuk memilih tanggal lain atau memperbarui data.

## Asal data dan batas penggunaan

Arsip pelatihan dan demo berasal dari Stasiun Klimatologi Jawa Tengah sebagaimana dicantumkan pengunggah Kaggle. Paket menyertakan kalender dan kolom Tx dari hasil notebook, dengan penanda nilai kosong dan imputasi. Label lisensi pada metadata Kaggle adalah Open Database untuk basis data dan Database Contents untuk isinya. [Dataset Semarang Daily Climate Data 2020–2023](https://www.kaggle.com/datasets/kingki19/semarang-daily-climate-data-2020-2023)

Riwayat terbaru menggunakan variabel suhu maksimum harian Open-Meteo ECMWF IFS pada sekitar Semarang Barat dengan koordinat permintaan −6,985 dan 110,381. Angka tersebut berasal dari model cuaca berbasis grid. Performa checkpoint pada sumber ini belum diuji terhadap pengamatan stasiun. [Dokumentasi Open-Meteo Forecast API](https://open-meteo.com/en/docs)

Evaluasi Kaggle mencakup 141 target uji. MAE baseline 1,012 °C, MLP rata-rata 1,078 °C, dan LSTM rata-rata 1,312 °C. RMSE rata-rata terendah diperoleh MLP sebesar 1,402 °C. MAE checkpoint LSTM yang dipakai aplikasi sebesar 1,293 °C. Aplikasi memakai checkpoint hasil seleksi validasi sebagai demonstrasi inferensi.

## Uji yang bisa diulang

    .\.venv\Scripts\python.exe -m unittest discover -s tests -v

Tes menggunakan data yang sudah dibundel. Dua tanggal valid dicocokkan dengan hasil Kaggle. Tanggal dengan riwayat tidak cukup diuji untuk memastikan aplikasi menolak input tersebut. Ringkasannya tercantum di UJI_FUNGSIONAL.md.
