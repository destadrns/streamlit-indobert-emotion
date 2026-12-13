# Klasifikasi Emosi Ulasan Produk Tokopedia

Aplikasi web berbasis **Streamlit** untuk mengklasifikasikan ulasan produk Tokopedia berbahasa Indonesia ke dalam lima kelas emosi (*Anger*, *Fear*, *Happy*, *Love*, *Sadness*) menggunakan model **IndoBERT paralinguistik** (*fine-tuned* `indobenchmark/indobert-base-p1` dengan lima token penanda paralinguistik tekstual).

---

## Tautan Terkait

- **Aplikasi Web Publik (Streamlit Cloud):**  
  https://indobert-paralinguistic-emotion.streamlit.app/
- **Repositori Eksperimen & Evaluasi Model:**  
  https://github.com/destadrns/indobert-paralinguistic-emotion
- **Bobot Model (`model.safetensors`, ±418 MB — GitHub Release `v1.0.0`):**  
  https://github.com/destadrns/streamlit-indobert-emotion/releases/tag/v1.0.0

---

## Fitur Utama

- **Tiga mode masukan ulasan:**
  - **Tautan Tokopedia (*real-time*):** mengambil langsung hingga `50` atau `100` ulasan dari tautan produk Tokopedia (pilihan *Acak dari pool*, *Terbaru*, *Paling membantu*, atau *Rating terendah*) melalui Apify REST API. Model tetap hanya membaca teks ulasan, sedangkan bintang produk dicatat sebagai informasi pelengkap pada tabel dan berkas CSV.
  - **Tempel ulasan:** klasifikasi satu hingga `100` ulasan sekaligus (satu ulasan per baris) secara langsung tanpa koneksi eksternal.
  - **Contoh dataset:** lima sampel ulasan data uji *fold* 4 yang mewakili kelima kelas emosi lengkap dengan label acuannya.
- **Praproses & penandaan paralinguistik otomatis:** menjalankan `bersihkan()` dan `tandai()` yang identik dengan alur pelatihan eksperimen (`[KAPITAL]`, `[SERU]`, `[SERU_TUMPUK]`, `[TANYA]`, `[ULANG]`).
- **Tampilan hasil satu ulasan:** label prediksi, tingkat keyakinan *softmax*, token penanda terdeteksi, grafik distribusi probabilitas lima kelas emosi, serta teks asli dan teks bertanda berdampingan.
- **Tampilan hasil banyak ulasan:** ringkasan jumlah ulasan *Anger* sebagai prioritas tindak lanjut penjual, jumlah ulasan berpenanda, rata-rata keyakinan, grafik distribusi emosi berdampingan dengan tabel proporsi per kelas, penyaring emosi interaktif, tabel rincian ulasan, dan tombol **Unduh CSV**.

---

## Model & Metodologi

- **Arsitektur:** `indobenchmark/indobert-base-p1` (*fine-tuning* penuh, 10 *epoch*, `LR 5e-6`, *batch size* `32`, *dropout* `0,2`, *weight decay* `0,1`, *label smoothing* `0,1`, *class weighting*).
- **Model terpilih:** skenario paralinguistik (lima token penanda) pada pembagian *seed* `43` *fold* `4` yang dipilih berdasarkan Macro-F1 validasi tertinggi (`0,7276`; Macro-F1 uji `0,6653`, akurasi uji `0,6945`).
- **Praproses:** penghapusan karakter pengganti (`U+FFFD`) dan deret tanda tanya bertumpuk (`??`), diikuti penyisipan lima token penanda berbasis *regular expression* tanpa mengubah kata dan tanda baca asli.

---

## Cara Menjalankan Secara Lokal

1. Kloning repositori dan masuk ke foldernya:
   ```bash
   git clone https://github.com/destadrns/streamlit-indobert-emotion.git
   cd streamlit-indobert-emotion
   ```
2. Pasang dependensi Python:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Opsional, untuk mode Tautan Tokopedia real-time)* Buat berkas `.streamlit/secrets.toml` berisi token API Apify Anda (paket gratis tersedia di https://console.apify.com):
   ```toml
   APIFY_TOKEN = "apify_api_TOKEN_ANDA"
   ```
   Mode **Tempel ulasan** dan **Contoh dataset** dapat dijalankan penuh tanpa token API.
4. Jalankan aplikasi Streamlit:
   ```bash
   python -m streamlit run app.py
   ```

> **Catatan bobot model:** berkas `model.safetensors` (`±418 MB`) dihosting pada **GitHub Release `v1.0.0`**. Saat aplikasi pertama kali melakukan klasifikasi, berkas bobot diunduh otomatis ke `models/paralinguistik_s43_f4/model.safetensors`. Anda juga dapat meletakkan berkas tersebut secara manual pada lokasi yang sama untuk penggunaan sepenuhnya secara luring (*offline*).

---

## Struktur Repositori

```text
streamlit-indobert-emotion/
├── .streamlit/config.toml         # tema netral akademik & konfigurasi server
├── app.py                         # antarmuka Streamlit, integrasi Apify, & inferensi model
├── praproses.py                   # fungsi bersihkan() dan tandai() (identik dengan eksperimen)
├── requirements.txt
├── data/contoh_ulasan.csv         # 5 ulasan contoh dari data uji fold 4
└── models/paralinguistik_s43_f4/  # konfigurasi, tokenizer, dan log epoch (bobot di Release v1.0.0)
```

---

**Penulis**  
Desta Adriyan Saputra (NIM 23.11.5731)  
Program Studi S1 Informatika, Universitas Amikom Yogyakarta
