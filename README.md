# ForestWatch CNN — Klasifikasi Citra Kebakaran Hutan

Aplikasi Streamlit untuk menampilkan eksperimen CNN dari `Siklus_AI_CNN_Hutan_Aman_Api_Asap_Perbaikan_v3_(1).ipynb`. Data grafik adalah hasil aktual dari log notebook (empat desimal), bukan simulasi.

## Hasil sumber

- 12.955 citra: Aman 2.525, Api 5.350, Asap 5.080.
- Split 9.068 train, 1.943 validation, 1.944 test.
- 23 dari maksimum 60 epoch; checkpoint terbaik berdasarkan validation loss di epoch 16: val loss 0,0736; val accuracy 97,27%.
- Total durasi epoch tercatat 8.331 detik (2 jam 18 menit 51 detik), tidak termasuk persiapan dan evaluasi.
- TensorFlow 2.21.0, Keras 3.13.2, CPU, 24.115 parameter.
- Notebook tidak menyimpan hasil evaluasi test, bobot model, atau seluruh array gambar. Angka validasi tidak boleh disebut test accuracy.

## 1. Jalankan aplikasi lokal

Gunakan Python 3.11. Buka terminal pada folder yang memuat `app.py`.

```bash
python -m venv .venv
```

Aktivasi Windows PowerShell: `.venv\Scripts\Activate.ps1`. Linux/macOS: `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Buka http://localhost:8501. Dashboard dataset dan training dapat dibuka tanpa checkpoint. Menu evaluasi dan prediksi menampilkan pemberitahuan jika artefak belum tersedia.

## 2. Ambil model dan evaluasi dari runtime asli

Jika runtime tempat training masih aktif, salin isi `scripts/ekspor_runtime.py` ke satu cell baru setelah cell training selesai. Jangan jalankan sebagai proses Python terpisah karena variabel notebook dibutuhkan. Script memuat checkpoint terbaik asli, menghitung evaluasi pada test set, dan menghasilkan `Paket_Update_Streamlit_23_Epoch.zip`. Tidak ada training ulang. Jangan reset runtime sebelum model berhasil disalin.

Ekstrak paket update **ke dalam folder proyek ini** agar folder `model/` dan `hasil/` bergabung. Model wajib bernama `model/model_cnn_kebakaran_terbaik.keras`. Evaluasi otomatis muncul jika `hasil/evaluasi.json` tersedia. Jika hanya file checkpoint yang masih ada, cukup salin checkpoint untuk mengaktifkan prediksi; hasil evaluasi tetap kosong sampai test set yang cocok tersedia. Jangan mencampur hasil run 5 epoch dengan run ini.

Jika ingin seluruh dataset hasil praproses, ubah `EXPORT_DATASET = True` sebelum menjalankan ekspor. Arsip `Dataset_CNN_Lokal.zip` berisi tiga NPZ dengan array RGB, label, indeks dan sumber sesuai split asli. Simpan lokal, di luar GitHub. Jika boleh mendistribusikan gambar, `EXPORT_SAMPLE_IMAGES = True` juga mengekspor contoh prediksi. Dataset mentah berlisensi pihak ketiga tidak disertakan dalam ZIP proyek.

Jika runtime sudah hilang dan checkpoint belum disimpan di mana pun, bobot terlatih tidak dapat dipulihkan dari log notebook. Training ulang diperlukan untuk menghasilkan model baru; hasilnya harus dilaporkan sebagai eksperimen baru.

## 3. GitHub dan Streamlit Community Cloud

1. Buat repository GitHub, misalnya `forestwatch-cnn` (disarankan private selama verifikasi hak distribusi dataset).
2. Unggah **isi** folder proyek, bukan ZIP-nya. Pastikan `app.py`, `inference.py`, `requirements.txt`, `.streamlit/config.toml`, `dataset/distribusi.csv`, dan `hasil/` berada di repo. Sertakan model asli jika tersedia. Notebook dan gambar EDA asli hanya boleh dipublikasikan jika lisensi sumber memperbolehkannya; keduanya tidak diperlukan aplikasi.
3. Alternatif CLI: `git init`, `git add .`, `git commit -m "Initial ForestWatch app"`, `git branch -M main`, `git remote add origin https://github.com/USERNAME/forestwatch-cnn.git`, `git push -u origin main` (buat repo kosong terlebih dahulu; ganti USERNAME).
4. Buka https://share.streamlit.io/, hubungkan akun GitHub, pilih Create app, pilih repository dan branch `main`, main file `app.py`.
5. Pada Advanced settings pilih Python 3.11, lalu Deploy. Streamlit memasang dependensi dari `requirements.txt`. Setelah menambah checkpoint/evaluasi, commit dan push pembaruan ke repository.

Dokumentasi resmi: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy dan https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies.

## 4. Struktur

- `app.py` — lima halaman dashboard dan inferensi.
- `inference.py` — resize RGB 150×150, float32 0–255, label dan validasi Softmax. Tidak membagi input dengan 255 lagi karena model memiliki layer normalisasi.
- `dataset/` — distribusi CSV dan petunjuk ekspor dataset lokal.
- `hasil/` — log, history CSV, metadata, grafik 300 DPI, grafik EDA yang disimpan notebook; evaluasi/prediksi ditambahkan setelah ekspor.
- `model/` — label dan lokasi checkpoint asli.
- `notebooks/` — notebook asli dengan hasil 23 epoch dan notebook salin-cell ekspor.
- `scripts/` — ekspor model, evaluasi, dan dataset opsional.

## Batasan

Prototipe klasifikasi gambar, bukan pendeteksi lokasi kebakaran atau sistem peringatan operasional. Confidence Softmax belum terkalibrasi, audit data leakage belum tersedia. Jangan menyimpan API key dalam repository. Sintaks dan data diekstrak diuji; aplikasi belum dijalankan pada Streamlit/TensorFlow aktual di lingkungan pembuatan paket.
