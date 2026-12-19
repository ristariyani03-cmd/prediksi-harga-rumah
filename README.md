# Prediksi Harga Jual Rumah (Streamlit)

Aplikasi web interaktif untuk memprediksi estimasi harga jual rumah (USD) berdasarkan spesifikasi properti menggunakan *machine learning* (regresi) yang telah di-*deploy* dengan Streamlit Community Cloud.

- **Tautan Aplikasi:** <isi-tautan-streamlit.app-anda>
- **Dataset:** `house_sales.csv` (22.687 baris, 22 kolom, tanpa *missing value* dan tanpa duplikat)

## Fitur Aplikasi
- 6 input pengguna: 5 atribut numerik (`SqFtTotLiving`, `Bathrooms`, `Bedrooms`, `BldgGrade`, `YrBuilt`) dan 1 atribut kategorikal (`PropertyType` dengan `selectbox`).
- *Caching* pemuatan *pipeline* model menggunakan `@st.cache_resource`.
- Validasi input tidak valid (luas 0 atau jumlah kamar tidur & kamar mandi keduanya 0) serta peringatan ekstrapolasi di luar rentang data latih.
- Penanganan *error* (`try-except`) saat pemuatan model dan proses prediksi.
- Informasi singkat model pada *sidebar*.
- Visualisasi perbandingan harga prediksi terhadap median dataset dan grafik pengaruh atribut (*feature importance*).

## Keterangan Model
- **Target:** `SalePrice` (harga jual rumah dalam USD)
- **Atribut Fitur (6):** `SqFtTotLiving`, `Bathrooms`, `Bedrooms`, `BldgGrade`, `YrBuilt`, `PropertyType` (`Single Family`, `Townhouse`, `Multiplex`)
- **Pembagian Data:** 80% data latih (18.149 data) dan 20% data uji (4.538 data), `random_state=42`
- **Preprocessing Pipeline:** `ColumnTransformer` dengan `StandardScaler` (numerik) dan `OneHotEncoder(handle_unknown="ignore")` (kategorikal)
- **Algoritma Terpilih:** `RandomForestRegressor` (`n_estimators=100`, `max_depth=10`, `min_samples_leaf=5`, `random_state=42`)
- **Evaluasi Data Uji:**
  - **Random Forest Regressor:** MAE `$112,198.71` | RMSE `$200,124.69` | R² `0.6985`
  - **Pembanding Linear Regression:** MAE `$128,554.43` | RMSE `$234,839.19` | R² `0.5848`
- **File Model:** `model_rumah_pipeline.pkl` (disimpan dengan `joblib` dan `compress=3`)

## Struktur File
- `house_app.py` — kode utama aplikasi Streamlit
- `model_rumah_pipeline.pkl` — *pipeline* preprocessing dan model terlatih
- `requirements.txt` — daftar pustaka Python dan versinya
- `README.md` — dokumentasi proyek

## Cara Menjalankan Secara Lokal
1. Pastikan seluruh file berada dalam satu folder yang sama.
2. Instal dependensi:
   ```bash
   pip install -r requirements.txt