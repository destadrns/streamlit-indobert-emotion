# Klasifikasi Emosi Ulasan Produk Tokopedia (Streamlit Deployment)

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan ulasan produk Tokopedia berbahasa Indonesia ke dalam lima kelas emosi (*Anger*, *Fear*, *Happy*, *Love*, *Sadness*) menggunakan model **IndoBERT paralinguistik** (*fine-tuned* `indobenchmark/indobert-base-p1` dengan lima jenis token penanda paralinguistik tekstual).

---

## Tautan Terkait

- **Repositori Eksperimen & Evaluasi Model:**  
  https://github.com/destadrns/indobert-paralinguistic-emotion
- **Bobot Model (`model.safetensors`, ±418 MB — GitHub Release `v1.0.0`):**  
  https://github.com/destadrns/streamlit-indobert-emotion/releases/tag/v1.0.0

---

## Fitur Aplikasi

- **Dua mode masukan:**
  - **Contoh dataset:** lima sampel ulasan uji *fold* 4 yang mewakili kelima kelas emosi beserta label acuannya.
  - **Tempel ulasan:** klasifikasi satu hingga 100 ulasan sekaligus (satu ulasan per baris).
- **Penandaan paralinguistik otomatis:** menjalankan fungsi `bersihkan()` dan `tandai()` yang identik dengan alur pelatihan eksperimen (`[KAPITAL]`, `[SERU]`, `[SERU_TUMPUK]`, `[TANYA]`, `[ULANG]`).
- **Keluaran mode satu ulasan:** label emosi prediksi, tingkat keyakinan *softmax*, token penanda terdeteksi, grafik distribusi probabilitas lima emosi, dan lipatan teks bertanda.
- **Keluaran mode banyak ulasan:** ringkasan jumlah ulasan *Anger* (prioritas tindak lanjut penjual), proporsi ulasan berpenanda, rata-rata keyakinan, grafik distribusi lima kelas, penyaring emosi interaktif, dan tombol **Unduh CSV**.

### Cuplikan Antarmuka

| Mode Satu Ulasan | Mode Banyak Ulasan |
|---|---|
| ![Mode Satu Ulasan](assets/demo_tunggal.png) | ![Mode Banyak Ulasan](assets/demo_banyak.png) |

---

## Model & Metodologi

- **Arsitektur:** `indobenchmark/indobert-base-p1` (*fine-tuning* penuh, 10 *epoch*, `LR 5e-6`, *batch size* 32, *dropout* 0,2, *weight decay* 0,1, *label smoothing* 0,1, *class weighting*).
- **Model *deployment* terpilih:** skenario paralinguistik (lima penanda) pada pembagian *seed* `43` *fold* `4` yang dipilih berdasarkan Macro-F1 validasi tertinggi (`0,7276`; Macro-F1 uji `0,6653`, akurasi uji `0,6945`).
- **Praproses:** penghapusan karakter pengganti (`U+FFFD`) dan deret tanda tanya bertumpuk (`??`), lalu penyisipan lima token penanda berbasis *regular expression* tanpa mengubah kata dan tanda baca asli.

---

## Cara Menjalankan Secara Lokal

1. Kloning repositori ini dan masuk ke foldernya:
   ```bash
   git clone https://github.com/destadrns/streamlit-indobert-emotion.git
   cd streamlit-indobert-emotion
   ```
2. Pasang dependensi:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   python -m streamlit run app.py
   ```

> **Catatan bobot model:** berkas `model.safetensors` (`±418 MB`) melebihi batas ukuran berkas tunggal GitHub (100 MB) sehingga disimpan pada **GitHub Release `v1.0.0`**. Saat aplikasi pertama kali mengklasifikasikan ulasan, berkas bobot diunduh otomatis ke `models/paralinguistik_s43_f4/model.safetensors`. Anda juga dapat meletakkan berkas bobot secara manual pada lokasi tersebut untuk menjalankan aplikasi sepenuhnya secara luring (*offline*).

---

## Struktur Repositori

```text
streamlit-indobert-emotion/
├── .streamlit/config.toml         # tema netral akademik & nonaktifkan file watcher
├── app.py                         # antarmuka Streamlit & inferensi model
├── praproses.py                   # fungsi bersihkan() dan tandai() (identik dengan eksperimen)
├── requirements.txt
├── data/contoh_ulasan.csv         # 5 ulasan contoh dari data uji fold 4
├── assets/                        # tangkapan layar antarmuka
└── models/paralinguistik_s43_f4/  # konfigurasi, tokenizer, dan log epoch (bobot di Release v1.0.0)
```

---

**Penulis**  
Desta Adriyan Saputra (NIM 23.11.5731)  
Program Studi S1 Informatika, Universitas Amikom Yogyakarta
