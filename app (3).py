"""Aplikasi Streamlit: Prediksi Penyakit Jantung Koroner
Model dilatih langsung dari heart_clean.xlsx saat aplikasi dibuka (tanpa berkas joblib).
Jalankan: streamlit run app.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import statsmodels.api as sm
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

st.set_page_config(page_title="Prediksi Penyakit Jantung", page_icon="🫀", layout="wide")

# ------------------------------------------------------------------ gaya tampilan
st.markdown("""
<style>
header[data-testid="stHeader"] {display: none;}
.block-container {padding-top: 1rem; padding-bottom: 0rem; max-width: 1400px;}
[data-testid="stSidebarHeader"] {display: none;}
[data-testid="stSidebarUserContent"] {padding-top: 0.8rem;}
[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {gap: 0.25rem;}
[data-testid="stSidebar"] label p {font-size: 0.8rem;}
[data-testid="stSidebar"] [data-baseweb="select"] > div, [data-testid="stSidebar"] input {min-height: 2rem; height: 2rem; font-size: 0.85rem;}
[data-testid="stSidebar"] {background: #fff5f4;}
.header {background: linear-gradient(90deg, #c0392b, #e8604c); color: white; padding: 0.7rem 1.2rem;
         border-radius: 12px; margin-bottom: 0.6rem;}
.header h2 {margin: 0; font-size: 1.45rem; color: white;}
.header p {margin: 0; font-size: 0.85rem; opacity: 0.9;}
.card {border-radius: 12px; padding: 0.45rem 1rem; text-align: center; color: white;}
.card h4 {margin: 0; font-size: 0.95rem; color: white;}
.card p {margin: 0.1rem 0 0; font-size: 1.25rem; font-weight: 700;}
.note {font-size: 0.78rem; color: #666;}
div[data-testid="stTabs"] button p {font-size: 0.95rem; font-weight: 600;}
</style>
""", unsafe_allow_html=True)

BIRU, MERAH = "#4C9BE8", "#E8604C"
SEMUA = ["age", "trtbps", "chol", "thalachh", "oldpeak", "sex", "cp", "fbs", "restecg_abn", "exng", "slp", "caa", "thall"]
TERPILIH = ["trtbps", "oldpeak", "sex", "cp", "slp", "caa", "thall"]       # hasil eliminasi mundur AIC
ACUAN = {"cp": 3, "slp": 2, "caa": 0, "thall": 2}                       # kategori acuan
LEVEL = {"cp": [0, 1, 2], "slp": [0, 1], "caa": [1, 2, 3], "thall": [1, 3]}  # kategori yang dibuat dummy
RF_PARAM = dict(n_estimators=500, max_depth=None, max_features="sqrt", min_samples_leaf=10)  # hasil grid search


def buat_dummy(df, variabel):
    X = df[variabel].copy()
    for k in LEVEL:
        if k in variabel:
            for lv in LEVEL[k]:
                X[f"{k}_{lv}"] = (X[k] == lv).astype(float)
            X = X.drop(columns=k)
    return sm.add_constant(X.astype(float), has_constant="add")


# ------------------------------------------------------------------ latih model (sekali saja, lalu disimpan di cache)
@st.cache_resource(show_spinner="Melatih model...")
def latih_model():
    data = pd.read_excel(Path(__file__).parent / "heart_clean.xlsx", sheet_name="data_bersih_kode")
    latih, uji = train_test_split(data, test_size=0.2, stratify=data["penyakit"], random_state=42)

    # model untuk evaluasi (dilatih pada data latih, diuji pada data uji)
    lr = sm.Logit(latih["penyakit"], buat_dummy(latih, TERPILIH)).fit(disp=0)
    rf = RandomForestClassifier(random_state=42, n_jobs=-1, **RF_PARAM).fit(latih[SEMUA], latih["penyakit"])
    p_lr = lr.predict(buat_dummy(uji, TERPILIH)).values
    p_rf = rf.predict_proba(uji[SEMUA])[:, 1]

    def kinerja(y, p):
        tn, fp, fn, tp = confusion_matrix(y, (p >= .5).astype(int)).ravel()
        return {"Akurasi": (tp + tn) / len(y), "Sensitivitas": tp / (tp + fn), "Spesifisitas": tn / (tn + fp),
                "Presisi": tp / (tp + fp), "F1-score": 2 * tp / (2 * tp + fp + fn), "AUC": roc_auc_score(y, p)}
    evaluasi = pd.DataFrame({"Regresi logistik": kinerja(uji["penyakit"], p_lr),
                             "Random forest": kinerja(uji["penyakit"], p_rf)})
    roc = {n: roc_curve(uji["penyakit"], p) for n, p in [("Regresi logistik", p_lr), ("Random forest", p_rf)]}
    nama = {"trtbps": "Tekanan darah", "oldpeak": "Oldpeak", "sex": "Laki-laki", "cp_0": "Nyeri: asimtomatik",
            "cp_1": "Nyeri: atipikal", "cp_2": "Nyeri: non-angina", "slp_0": "ST menurun", "slp_1": "ST datar",
            "caa_1": "Pembuluh sumbat 1", "caa_2": "Pembuluh sumbat 2", "caa_3": "Pembuluh sumbat 3",
            "thall_1": "Thalium: defek tetap", "thall_3": "Thalium: reversibel"}
    odds = pd.DataFrame({"OR": np.exp(lr.params), "p-value": lr.pvalues}).drop("const").rename(index=nama)

    # model akhir untuk prediksi pasien baru (dilatih pada seluruh data)
    lr_final = sm.Logit(data["penyakit"], buat_dummy(data, TERPILIH)).fit(disp=0)
    rf_final = RandomForestClassifier(random_state=42, n_jobs=-1, **RF_PARAM).fit(data[SEMUA], data["penyakit"])
    return data, evaluasi, roc, odds, lr_final, rf_final


data, evaluasi, roc, odds, lr_final, rf_final = latih_model()

# ------------------------------------------------------------------ input pasien (sidebar)
with st.sidebar:
    st.markdown("#### 🩺 Data pasien")
    a, b = st.columns(2)
    age = a.number_input("Usia", 25, 80, 55)
    sex = b.selectbox("Jenis kelamin", [1, 0], format_func=lambda x: "Laki-laki" if x else "Perempuan")
    cp = st.selectbox("Tipe nyeri dada", [0, 1, 2, 3],
                      format_func={0: "Asimtomatik", 1: "Angina atipikal", 2: "Nyeri non-angina", 3: "Angina tipikal"}.get)
    a, b = st.columns(2)
    trtbps = a.number_input("Tekanan darah", 90, 200, 130)
    chol = b.number_input("Kolesterol", 120, 570, 240)
    thalachh = a.number_input("Denyut maks.", 70, 205, 150)
    oldpeak = b.number_input("Oldpeak", 0.0, 6.5, 0.8, 0.1)
    fbs = a.selectbox("Gula darah >120", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    exng = b.selectbox("Angina olahraga", [0, 1], format_func=lambda x: "Ya" if x else "Tidak")
    restecg_abn = a.selectbox("EKG istirahat", [0, 1], format_func=lambda x: "Abnormal" if x else "Normal")
    caa = b.selectbox("Pembuluh sumbat", [0, 1, 2, 3])
    slp = a.selectbox("Kemiringan ST", [2, 1, 0], format_func={0: "Menurun", 1: "Datar", 2: "Menaik"}.get)
    thall = b.selectbox("Uji thalium", [2, 1, 3], format_func={1: "Defek tetap", 2: "Normal", 3: "Defek reversibel"}.get)

pasien = pd.DataFrame([dict(age=age, sex=sex, cp=cp, trtbps=trtbps, chol=chol, fbs=fbs, restecg_abn=restecg_abn,
                            thalachh=thalachh, exng=exng, oldpeak=oldpeak, slp=slp, caa=caa, thall=thall)])
p_lr = float(lr_final.predict(buat_dummy(pasien, TERPILIH)).iloc[0])
p_rf = float(rf_final.predict_proba(pasien[SEMUA])[0, 1])

# ------------------------------------------------------------------ halaman utama
st.markdown('<div class="header"><h2>🫀 Prediksi Penyakit Jantung Koroner</h2>'
            '<p>Regresi logistik biner dan random forest · 296 pasien · Final Project Data Mining dan Visualisasi</p></div>',
            unsafe_allow_html=True)

tab1, tab2, tab3 = st.tabs(["🔍 Prediksi", "📊 Eksplorasi data", "📈 Kinerja model"])

with tab1:
    ambang = st.slider("Ambang klasifikasi (peluang minimal untuk dinyatakan sakit)", 0.1, 0.9, 0.5, 0.05)
    def gauge(nilai, judul):
        warna = MERAH if nilai >= ambang else BIRU
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=nilai * 100, number={"suffix": "%", "font": {"size": 38}},
            title={"text": judul, "font": {"size": 16}},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": warna},
                   "steps": [{"range": [0, ambang * 100], "color": "#eaf3fd"}, {"range": [ambang * 100, 100], "color": "#fdecea"}],
                   "threshold": {"line": {"color": "black", "width": 3}, "value": ambang * 100}}))
        fig.update_layout(height=205, margin=dict(l=30, r=30, t=40, b=12))
        return fig

    c1, c2 = st.columns(2)
    for kol, nama, p in [(c1, "Regresi logistik", p_lr), (c2, "Random forest", p_rf)]:
        with kol:
            st.plotly_chart(gauge(p, nama), width='stretch', config={"displayModeBar": False})
            sakit = p >= ambang
            st.markdown(f'<div class="card" style="background:{MERAH if sakit else BIRU}">'
                        f'<h4>Hasil klasifikasi</h4><p>{"⚠️ SAKIT" if sakit else "✅ TIDAK SAKIT"}</p></div>',
                        unsafe_allow_html=True)
    st.markdown('<p class="note">Angka menunjukkan peluang pasien mengalami penyempitan arteri koroner &gt; 50%. '
                'Garis hitam pada gauge adalah ambang klasifikasi. Aplikasi ini merupakan alat bantu pembelajaran, bukan alat diagnosis.</p>',
                unsafe_allow_html=True)

with tab2:
    label = data["penyakit"].map({0: "Tidak sakit", 1: "Sakit"})
    nama_num = {"age": "Usia", "thalachh": "Denyut jantung maksimum", "oldpeak": "Oldpeak", "trtbps": "Tekanan darah", "chol": "Kolesterol"}
    nama_kat = {"cp": "Tipe nyeri dada", "thall": "Uji thalium", "caa": "Pembuluh tersumbat", "sex": "Jenis kelamin",
                "exng": "Angina olahraga", "slp": "Kemiringan ST"}
    kode = {"cp": {0: "Asimtomatik", 1: "Atipikal", 2: "Non-angina", 3: "Tipikal"}, "thall": {1: "Defek tetap", 2: "Normal", 3: "Reversibel"},
            "sex": {0: "Perempuan", 1: "Laki-laki"}, "exng": {0: "Tidak", 1: "Ya"}, "slp": {0: "Menurun", 1: "Datar", 2: "Menaik"},
            "caa": {0: "0", 1: "1", 2: "2", 3: "3"}}
    c1, c2 = st.columns(2)
    with c1:
        v = st.selectbox("Variabel numerik", list(nama_num), format_func=nama_num.get)
        fig = px.box(x=label, y=data[v], color=label, color_discrete_map={"Tidak sakit": BIRU, "Sakit": MERAH},
                     labels={"x": "", "y": nama_num[v]})
        fig.update_layout(height=330, showlegend=False, margin=dict(l=10, r=10, t=10, b=10))
        st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})
    with c2:
        k = st.selectbox("Variabel kategori", list(nama_kat), format_func=nama_kat.get)
        tb = (pd.crosstab(data[k].map(kode[k]), label, normalize="index") * 100).reset_index().melt(id_vars=k, value_name="Persen")
        fig = px.bar(tb, y=k, x="Persen", color="penyakit", orientation="h",
                     color_discrete_map={"Tidak sakit": BIRU, "Sakit": MERAH}, labels={k: "", "Persen": "Persentase (%)", "penyakit": ""})
        fig.update_layout(height=330, margin=dict(l=10, r=10, t=10, b=10), legend=dict(orientation="h", y=1.08))
        st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})

with tab3:
    c1, c2, c3 = st.columns([1.1, 1.2, 1])
    with c1:
        st.markdown("**Kinerja pada data uji (n = 60)**")
        st.dataframe(evaluasi.style.format("{:.3f}").highlight_max(axis=1, color="#fdecea"), height=250, width='stretch')
    with c2:
        fig = go.Figure()
        for (nama, (fpr, tpr, _)), w in zip(roc.items(), [BIRU, MERAH]):
            fig.add_scatter(x=fpr, y=tpr, name=f"{nama} (AUC {evaluasi.loc['AUC', nama]:.3f})", line=dict(color=w, width=3))
        fig.add_scatter(x=[0, 1], y=[0, 1], line=dict(dash="dash", color="gray"), showlegend=False)
        fig.update_layout(title=dict(text="Kurva ROC", font=dict(size=14)), height=330, margin=dict(l=10, r=10, t=40, b=10),
                          xaxis_title="1 − Spesifisitas", yaxis_title="Sensitivitas", legend=dict(x=0.35, y=0.08))
        st.plotly_chart(fig, width='stretch', config={"displayModeBar": False})
    with c3:
        st.markdown("**Odds ratio regresi logistik**")
        st.dataframe(odds.style.format({"OR": "{:.2f}", "p-value": "{:.3f}"}), height=300, width='stretch')
