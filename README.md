# Klasifikasi Tingkat Kepuasan Mahasiswa terhadap Penggunaan Platform EDLINK

Repository ini berisi dataset kuesioner yang telah dianonimkan dan kode Python untuk eksperimen klasifikasi tingkat kepuasan mahasiswa terhadap platform EDLINK.

## Isi repository

- `data/kuesioner_edlink_anonim.csv` — 34 respons kuesioner; kolom nama lengkap dan cap waktu dihapus.
- `src/analisis_edlink.py` — preprocessing, pembentukan label, pelatihan, dan evaluasi model.
- `requirements.txt` — pustaka Python yang diperlukan.

## Lingkungan

Disarankan Python 3.10 atau lebih baru. Kode dapat dijalankan di Google Colab atau komputer lokal.

## Definisi target (perlu dinyatakan di artikel)

Target dibentuk dari rata-rata empat butir pada dimensi **C7. Kepuasan Keseluruhan**:

- Rata-rata C7 >= 3: `Kepuasan cukup/tinggi`
- Rata-rata C7 < 3: `Kepuasan rendah`

Batas tersebut merupakan **operasionalisasi untuk eksperimen ini**, bukan kategori baku yang otomatis ditetapkan oleh kuesioner. Pastikan batas kategori ini sesuai dengan skala dan metode penelitian yang disetujui dosen/pembimbing. Jika menggunakan batas berbeda, ubah variabel `BATAS_PUAS` pada kode dan jelaskan alasannya.

Prediktor yang digunakan adalah 22 butir dari dimensi C1 sampai C6. Empat butir C7 tidak digunakan sebagai fitur agar tidak terjadi kebocoran target (target leakage).

## Cara menjalankan di Google Colab

1. Unggah folder repository ke Google Drive atau unggah file CSV dan Python ke Colab.
2. Pastikan file CSV berada di folder `data/`.
3. Jalankan instalasi:

   ```bash
   !pip install -r requirements.txt
   ```

4. Jalankan:

   ```bash
   !python src/analisis_edlink.py
   ```

Jika menjalankan notebook dari folder lain, sesuaikan `DATA_PATH` di bagian konfigurasi kode.

## Metode

Kode membandingkan Logistic Regression dan Random Forest menggunakan Stratified 5-Fold Cross-Validation. Metrik yang dilaporkan adalah accuracy, precision, recall, F1-score, dan balanced accuracy. Nilai rata-rata dan simpangan baku ditampilkan.

## Catatan keterbatasan

Dataset saat ini hanya berisi 34 responden. Hasil model bersifat eksploratif dan belum cukup untuk menyimpulkan kemampuan generalisasi secara kuat. Perhatikan distribusi kelas yang tidak seimbang, interpretasikan metrik per kelas, dan pertimbangkan penambahan responden sebelum menarik kesimpulan penelitian.

## Privasi dan etika

File CSV pada repository ini tidak menyertakan kolom nama lengkap maupun cap waktu. Sebelum repository dibuat publik, pastikan responden telah memberikan persetujuan yang sesuai untuk penggunaan dan publikasi data penelitian. Periksa juga apakah kombinasi informasi demografis dapat mengidentifikasi seseorang.

## Kutipan untuk artikel

Contoh kalimat (sesuaikan setelah eksperimen dijalankan):

"Pengolahan data dan eksperimen klasifikasi dilakukan menggunakan Python. Kode program dan dataset kuesioner yang telah dianonimkan disediakan pada repository GitHub: [tempelkan URL repository setelah repository dibuat]."

Jangan mencantumkan URL repository sebelum repository benar-benar dibuat dan dapat diakses.
