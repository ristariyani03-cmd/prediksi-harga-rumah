import joblib
import pandas as pd
import streamlit as st

# Konfigurasi halaman (harus menjadi perintah Streamlit pertama)
st.set_page_config(
    page_title="Prediksi Harga Jual Rumah",
    page_icon="🏠",
    layout="centered",
)

# Konstanta aplikasi
MODEL_PATH = "model_rumah_pipeline.pkl"
FITUR_NUMERIK = ["SqFtTotLiving", "Bathrooms", "Bedrooms", "BldgGrade", "YrBuilt"]
FITUR_KATEGORI = ["PropertyType"]
FITUR = FITUR_NUMERIK + FITUR_KATEGORI

OPSI_TIPE = ["Single Family", "Townhouse", "Multiplex"]
RENTANG_LATIH = {
    "SqFtTotLiving": (370, 10740),
    "Bathrooms": (0.0, 8.0),
    "Bedrooms": (0, 33),
    "BldgGrade": (4, 13),
    "YrBuilt": (1900, 2015),
}
MEDIAN_KESELURUHAN = 424650.0
MEDIAN_TIPE = {
    "Single Family": 429327.0,
    "Townhouse": 379900.0,
    "Multiplex": 478210.0,
}

@st.cache_resource
def muat_model(path):
    """Memuat pipeline model sekali saja dan menyimpannya di cache."""
    return joblib.load(path)

def kategori_harga(harga):
    """Mengelompokkan estimasi harga berdasarkan kuartil dataset."""
    if harga < 325000:
        return "Ekonomis (< Q1)"
    elif harga <= 585000:
        return "Menengah (Q1 - Q3)"
    return "Premium (> Q3)"

def ambil_feature_importance(pipeline):
    """Mengambil bobot kepentingan fitur langsung dari pipeline Random Forest."""
    rf_model = pipeline.named_steps["model"]
    pre = pipeline.named_steps["preprocess"]
    cat_names = pre.named_transformers_["cat"].get_feature_names_out(FITUR_KATEGORI).tolist()
    semua_nama = FITUR_NUMERIK + cat_names
    bobot = dict(zip(semua_nama, rf_model.feature_importances_))

    bobot_kategori = sum(v for k, v in bobot.items() if k.startswith("PropertyType_"))
    ringkas = {k: v * 100 for k, v in bobot.items() if not k.startswith("PropertyType_")}
    ringkas["PropertyType"] = bobot_kategori * 100
    return pd.DataFrame(
        {"Kontribusi (%)": list(ringkas.values())},
        index=list(ringkas.keys()),
    ).sort_values("Kontribusi (%)", ascending=False)

# Memuat model dengan penanganan error
try:
    model = muat_model(MODEL_PATH)
except FileNotFoundError:
    st.error(
        f"File model '{MODEL_PATH}' tidak ditemukan. "
        "Pastikan file berada satu folder dengan aplikasi."
    )
    st.stop()
except Exception as e:
    st.error(f"Model gagal dimuat: {e}")
    st.stop()

# Sidebar: informasi singkat model dan dataset
with st.sidebar:
    st.header("ℹ️ Informasi Model")
    st.write("**Dataset:** `house_sales.csv` (22.687 data)")
    st.write("**Pembagian Data:** 18.149 latih / 4.538 uji (80:20)")
    st.write("**Algoritma:** Random Forest Regressor")
    st.write("**Preprocessing:** `StandardScaler` + `OneHotEncoder`")
    st.subheader("Metrik Evaluasi (Data Uji)")
    st.write("- **MAE:** $112,198.71")
    st.write("- **RMSE:** $200,124.69")
    st.write("- **R²:** 0.6985")
    st.caption(
        "Pembanding Linear Regression: MAE $128,554.43 | RMSE $234,839.19 | R² 0.5848"
    )

# Tampilan utama
st.title("🏠 Prediksi Harga Jual Rumah")
st.write(
    "Masukkan spesifikasi rumah di bawah ini untuk memperoleh estimasi "
    "harga jual (USD) menggunakan model Random Forest."
)

# Input pengguna (5 numerik + 1 kategorikal)
col1, col2 = st.columns(2)
with col1:
    sqft = st.number_input("Luas Ruang Tinggal (sqft)", min_value=0, max_value=15000, value=2000, step=10)
    bedrooms = st.number_input("Jumlah Kamar Tidur", min_value=0, max_value=40, value=3, step=1)
    yr_built = st.number_input("Tahun Dibangun", min_value=1850, max_value=2026, value=1990, step=1)
with col2:
    bathrooms = st.number_input("Jumlah Kamar Mandi", min_value=0.0, max_value=10.0, value=2.0, step=0.25)
    bldg_grade = st.number_input("Grade Bangunan (1-13)", min_value=1, max_value=13, value=7, step=1)
    prop_type = st.selectbox("Tipe Properti", OPSI_TIPE)

# Tombol prediksi
if st.button("Prediksi Harga Rumah"):
    nilai = {
        "SqFtTotLiving": sqft,
        "Bathrooms": bathrooms,
        "Bedrooms": bedrooms,
        "BldgGrade": bldg_grade,
        "YrBuilt": yr_built,
        "PropertyType": prop_type,
    }

    # Validasi input tidak valid
    if sqft == 0:
        st.error("Luas ruang tinggal bernilai 0. Masukkan luas rumah yang sebenarnya (> 0 sqft).")
    elif bedrooms == 0 and bathrooms == 0:
        st.error("Jumlah kamar tidur dan kamar mandi tidak boleh keduanya bernilai 0.")
    else:
        # Validasi rentang data latih (peringatan ekstrapolasi)
        luar = [
            f for f, (bawah, atas) in RENTANG_LATIH.items()
            if not bawah <= nilai[f] <= atas
        ]
        if luar:
            st.warning(
                "Nilai " + ", ".join(luar) + " berada di luar rentang data latih "
                "(SqFtTotLiving: 370-10.740; Bathrooms: 0-8; Bedrooms: 0-33; "
                "BldgGrade: 4-13; YrBuilt: 1900-2015). Prediksi mungkin kurang akurat."
            )

        # Inferensi dengan penanganan error
        try:
            data_input = pd.DataFrame([nilai], columns=FITUR)
            hasil = float(model.predict(data_input)[0])
        except Exception as e:
            st.error(f"Prediksi gagal dilakukan: {e}")
        else:
            hasil = max(hasil, 0.0)
            median_tipe = MEDIAN_TIPE[prop_type]
            selisih = hasil - median_tipe
            delta_teks = f"+${selisih:,.0f}" if selisih >= 0 else f"-${abs(selisih):,.0f}"

            st.subheader("Hasil Prediksi")
            st.metric(
                label="Estimasi Harga Jual (USD)",
                value=f"${hasil:,.2f}",
                delta=f"{delta_teks} vs median {prop_type}",
            )
            st.success(f"Segmen harga: {kategori_harga(hasil)}")

            # Visualisasi 1: Perbandingan harga prediksi dengan median dataset
            st.subheader("Perbandingan dengan Harga Median Dataset")
            grafik_harga = pd.DataFrame(
                {"Harga (USD)": [hasil, median_tipe, MEDIAN_KESELURUHAN]},
                index=["Prediksi Rumah Ini", f"Median {prop_type}", "Median Semua Rumah"],
            )
            st.bar_chart(grafik_harga)

            # Visualisasi 2: Kontribusi fitur pada model Random Forest
            st.subheader("Pengaruh Atribut pada Model (%)")
            try:
                grafik_fitur = ambil_feature_importance(model)
                st.bar_chart(grafik_fitur)
            except Exception as e:
                st.caption(f"Grafik pengaruh atribut tidak dapat ditampilkan: {e}")

            st.caption(
                "Hasil merupakan estimasi model berdasarkan pola pada data latih "
                "house_sales.csv, bukan penilaian harga pasar resmi."
            )