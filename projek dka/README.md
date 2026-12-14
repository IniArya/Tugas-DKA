# Klasifikasi Varietas Kismis Kecimen dan Besni Menggunakan KNN

## Library yang dibutuhkan

| Library | Fungsi |
|---|---|
| numpy | Perhitungan numerik |
| pandas | Membaca dan mengolah data |
| matplotlib | Membuat grafik |
| seaborn | Grafik statistik (countplot, heatmap) |
| scikit-learn | KNN, StandardScaler, GridSearchCV, metrik evaluasi |
| openpyxl | Membaca berkas `.xlsx` |

Install semua sekaligus:

```bash
pip install -r requirements.txt
```

## File yang dibutuhkan

Letakkan semua file berikut dalam satu folder:

| File | Keterangan |
|---|---|
| `klasifikasi_kismis_knn.py` | Program utama |
| `requirements.txt` | Daftar library |
| `Raisin_Dataset.xlsx` | Dataset (900 baris, 8 kolom). Diunduh otomatis oleh program dari UCI saat pertama dijalankan. Jika gagal, unduh manual dari https://archive.ics.uci.edu/dataset/850/raisin lalu taruh di folder yang sama |
