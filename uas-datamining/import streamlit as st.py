import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.cluster import KMeans

# Konfigurasi Halaman Streamlit
st.set_page_config(
    page_title="UAS Data Mining SIF304",
    page_icon="📊",
    layout="wide"
)

# Sidebar Navigation
st.sidebar.title("📌 Navigasi Menu")
menu = st.sidebar.radio(
    "Pilih Menu:",
    ["1. Klasifikasi Diabetes", "2. Clustering Gerai Kopi"]
)

# -----------------------------------------------------------------------------
# MENU 1: KLASIFIKASI DIABETES
# -----------------------------------------------------------------------------
if menu == "1. Klasifikasi Diabetes":
    st.title("🩺 Prediksi Risiko Diabetes Berdasarkan Data Pasien")
    st.markdown("""
    **Deskripsi Proyek:**  
    Menu ini mengimplementasikan algoritma *Supervised Learning* (Klasifikasi) menggunakan metode **KNN**, **Naïve Bayes**, dan **Decision Tree** untuk memprediksi apakah seorang pasien berisiko mengidap diabetes berdasarkan data medis Pima Indians Diabetes Dataset.
    """)
    st.markdown("---")

    # Load Data Diabetes
    @st.cache_data
    def load_diabetes_data():
        url = "dataset/diabetes.csv" 
        try:
            df = pd.read_csv(url)
        except:
            # Fallback direct link jika file lokal belum disiapkan
            df = pd.read_csv("https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv",
                             names=["Pregnancies", "Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI", "DiabetesPedigreeFunction", "Age", "Outcome"])
        return df

    df_diabetes = load_diabetes_data()

    # Preprocessing
    X = df_diabetes.drop("Outcome", axis=1)
    y = df_diabetes["Outcome"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Train Models
    models = {
        "K-Nearest Neighbors (KNN)": KNeighborsClassifier(n_neighbors=5),
        "Naïve Bayes": GaussianNB(),
        "Decision Tree": DecisionTreeClassifier(random_state=42)
    }

    results = {}
    conf_matrices = {}

    for name, model in models.items():
        if name in ["K-Nearest Neighbors (KNN)", "Naïve Bayes"]:
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_test_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        
        results[name] = [acc, prec, rec, f1]
        conf_matrices[name] = confusion_matrix(y_test, y_pred)

    # 1. Tabel Metrik Evaluasi
    st.subheader("📊 Metrik Evaluasi Perbandingan Model")
    df_results = pd.DataFrame(results, index=["Accuracy", "Precision", "Recall", "F1-Score"]).T
    st.dataframe(df_results.style.highlight_max(axis=0, color="lightgreen"))

    # 2. Visualisasi Confusion Matrix
    st.subheader("🧩 Confusion Matrix Model")
    cols = st.columns(3)
    for idx, (name, cm) in enumerate(conf_matrices.items()):
        with cols[idx]:
            st.write(f"**{name}**")
            fig, ax = plt.subplots(figsize=(4, 3))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False, ax=ax)
            ax.set_xlabel('Prediksi')
            ax.set_ylabel('Aktual')
            st.pyplot(fig)

    st.markdown("---")

    # 3. Form Input Pasien & Prediksi
    st.subheader("🔮 Form Prediksi Status Diabetes Pasien Baru")
    selected_model_name = st.selectbox("Pilih Algoritma Model:", list(models.keys()))

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        pregnancies = st.number_input("Pregnancies (Kehamilan)", 0, 20, 1)
        glucose = st.number_input("Glucose (Glukosa)", 0, 300, 120)
    with col2:
        blood_pressure = st.number_input("Blood Pressure (Tekanan Darah)", 0, 200, 70)
        skin_thickness = st.number_input("Skin Thickness (Ketebalan Kulit)", 0, 100, 20)
    with col3:
        insulin = st.number_input("Insulin", 0, 900, 79)
        bmi = st.number_input("BMI (Indeks Massa Tubuh)", 0.0, 70.0, 25.0)
    with col4:
        dpf = st.number_input("Diabetes Pedigree Function", 0.0, 3.0, 0.5)
        age = st.number_input("Age (Usia)", 1, 120, 30)

    if st.button("Jalankan Prediksi Diabetes"):
        input_data = np.array([[pregnancies, glucose, blood_pressure, skin_thickness, insulin, bmi, dpf, age]])
        chosen_model = models[selected_model_name]

        if selected_model_name in ["K-Nearest Neighbors (KNN)", "Naïve Bayes"]:
            input_data = scaler.transform(input_data)
        
        prediction = chosen_model.predict(input_data)[0]

        if prediction == 1:
            st.error("⚠️ **Hasil Prediksi:** Pasien Diprediksi **MENGIDAP DIABETES**.")
        else:
            st.success("✅ **Hasil Prediksi:** Pasien Diprediksi **TIDAK DIABETES** (Sehat).")

# -----------------------------------------------------------------------------
# MENU 2: CLUSTERING GERAI KOPI
# -----------------------------------------------------------------------------
elif menu == "2. Clustering Gerai Kopi":
    st.title("☕ Analisis Klaster Lokasi Gerai Kopi dan Deteksi Zona Sepi")
    st.markdown("""
    **Deskripsi Proyek:**  
    Menu ini mengimplementasikan algoritma *Unsupervised Learning* (**K-Means Clustering**) untuk menganalisis persebaran gerai kopi berdasarkan data koordinat spasial (Latitude & Longitude) serta mengidentifikasi wilayah/zona dengan potensi pelanggan rendah (**Zona Sepi**).
    """)
    st.markdown("---")

    # Load Data Gerai Kopi
    @st.cache_data
    def load_coffee_data():
        try:
            df = pd.read_csv("dataset/coffee_shops.csv")
        except:
            # Fallback jika file csv lokal belum disiapkan
            np.random.seed(42)
            lat = np.random.uniform(3.55, 3.65, 100)
            lon = np.random.uniform(98.60, 98.70, 100)
            density = np.random.randint(10, 500, 100)
            df = pd.DataFrame({'latitude': lat, 'longitude': lon, 'customer_density': density})
        return df

    df_coffee = load_coffee_data()

    # Model K-Means
    k_clusters = st.sidebar.slider("Pilih Jumlah Klaster (K-Means):", 2, 5, 3)
    
    X_coords = df_coffee[['latitude', 'longitude']]
    kmeans = KMeans(n_clusters=k_clusters, random_state=42)
    df_coffee['cluster'] = kmeans.fit_predict(X_coords)

    # Menentukan Zona Sepi
    if 'customer_density' in df_coffee.columns:
        cluster_means = df_coffee.groupby('cluster')['customer_density'].mean()
        quiet_cluster = cluster_means.idxmin()
    else:
        quiet_cluster = 0

    # Visualisasi Map Box
    st.subheader("📍 Visualisasi Klaster Spasial Gerai Kopi")
    df_coffee['tipe_zona'] = df_coffee['cluster'].apply(lambda x: "Zona Sepi ⚠️" if x == quiet_cluster else f"Klaster {x}")
    
    fig = px.scatter_mapbox(
        df_coffee,
        lat="latitude",
        lon="longitude",
        color="tipe_zona",
        size="customer_density" if 'customer_density' in df_coffee.columns else None,
        zoom=11,
        height=500,
        title="Peta Persebaran Klaster Gerai Kopi & Deteksi Zona Sepi"
    )
    fig.update_layout(mapbox_style="open-street-map")
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    # Form Input Lokasi Baru
    st.subheader("🧭 Input Koordinat Lokasi Baru untuk Pengecekan Zona")
    c1, c2 = st.columns(2)
    with c1:
        new_lat = st.number_input("Latitude Lokasi Baru:", value=float(df_coffee['latitude'].mean()), format="%.6f")
    with c2:
        new_lon = st.number_input("Longitude Lokasi Baru:", value=float(df_coffee['longitude'].mean()), format="%.6f")

    if st.button("Cek Klaster Lokasi Baru"):
        pred_cluster = kmeans.predict([[new_lat, new_lon]])[0]
        
        st.info(f"📍 Lokasi baru termasuk dalam **Klaster {pred_cluster}**.")
        if pred_cluster == quiet_cluster:
            st.warning("⚠️ **Peringatan Zone:** Lokasi ini tergolong ke dalam **ZONA SEPI** (Potensi pelanggan rendah/akses terbatas).")
        else:
            st.success("✅ **Zona Potensial:** Lokasi ini tergolong ke dalam **ZONA RAMAI / POTENSIAL**.")