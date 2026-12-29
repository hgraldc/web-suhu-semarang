# Bukti uji fungsional

Pengujian lokal menggunakan checkpoint LSTM seed 2026 dan data dari Run All Kaggle. Pemeriksaan antarmuka dijalankan dengan Streamlit AppTest. Nilai inferensi dibandingkan dengan keluaran Kaggle sebelum dibulatkan untuk tampilan.

| Skenario | Masukan | Hasil yang diharapkan | Hasil aktual | Status |
| --- | --- | --- | --- | --- |
| Demo historis 1 | Akhir riwayat 25 Mei 2023 | Target 26 Mei. Prediksi Kaggle 34,09549 °C. | Tampilan prediksi 34,10 °C. Suhu aktual 34,00 °C. | Lulus |
| Demo historis 2 | Akhir riwayat 30 Desember 2023 | Target 31 Desember. Prediksi Kaggle 33,54347 °C. | Tampilan prediksi 33,54 °C. Suhu aktual 33,40 °C. | Lulus |
| Tanggal tanpa cukup riwayat | Akhir riwayat 5 Januari 2020 | Pesan yang meminta pengguna memilih tanggal lain. | Antarmuka menampilkan pesan bahwa riwayat 14 hari belum lengkap. | Lulus |
| Sumber terbaru | Buka mode Terbaru pada 24 Desember 2026 WIB | Ambil riwayat dari API dan tampilkan target 25 Desember. | API aktif mengembalikan data. LSTM menampilkan 32,04 °C dan baseline 31,50 °C. | Lulus |
| Penyegaran manual | Dua respons uji dengan suhu terakhir 30 dan 33 °C | Tombol Perbarui data mengambil respons baru. | Baseline berubah dari 30,00 ke 33,00 °C dan API dipanggil dua kali. | Lulus |
| Gangguan API | Simulasi koneksi habis waktu | Pesan agar pengguna memperbarui data atau membuka Demo historis. | Antarmuka menampilkan pesan tersebut. | Lulus |

Toleransi pencocokan prediksi historis sebesar 0,0001 °C. Angka pada pengujian sumber terbaru adalah hasil inferensi saat pengujian dan akan berubah mengikuti data API.

Server Streamlit juga berhasil merespons pemeriksaan HTTP lokal. Pemeriksaan visual lewat Edge headless belum selesai karena Edge gagal menulis profil sementara di lingkungan pengujian Windows. Validasi antarmuka pada tabel berasal dari Streamlit AppTest.
