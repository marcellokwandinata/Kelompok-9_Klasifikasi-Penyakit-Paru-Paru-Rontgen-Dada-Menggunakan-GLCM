from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).resolve().parent / "model_glcm.joblib"

st.set_page_config(page_title="Klasifikasi Rontgen Dada", page_icon="🫁", layout="wide")

st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
  --acc-1: #0369a1;   /* biru medis tua   */
  --acc-2: #0284c7;   /* biru langit      */
  --acc-3: #06b6d4;   /* cyan cerah       */
  --acc-4: #2dd4bf;   /* tosca / mint     */
  --line: rgba(127,127,127,.28);
  --glass: rgba(127,127,127,.08);
}

/* ---------- dasar halaman ---------- */
.stApp {
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
  background-image:
    radial-gradient(900px 460px at 0% 0%, rgba(6,182,212,.24), transparent 62%),
    radial-gradient(800px 460px at 100% 6%, rgba(45,212,191,.18), transparent 62%),
    radial-gradient(700px 400px at 50% 100%, rgba(2,132,199,.14), transparent 65%);
  background-attachment: fixed;
}
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3, .stApp li,
.stApp button, .stApp input, .stApp textarea {
  font-family: 'Inter', 'Segoe UI', system-ui, -apple-system, sans-serif;
}
[data-testid="stHeader"] { background: transparent; }
.stAppDeployButton { display: none; }
footer { visibility: hidden; }
.stMainBlockContainer, .block-container {
  max-width: 1180px;
  padding-top: 2.2rem;
  padding-bottom: 4rem;
}

/* ---------- hero / banner ---------- */
.hero {
  position: relative; overflow: hidden; color: #fff;
  background:
    radial-gradient(520px 320px at 92% 0%, rgba(255,255,255,.30), transparent 65%),
    url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='56' height='56'%3E%3Cpath d='M28 22v12M22 28h12' stroke='white' stroke-opacity='.13' stroke-width='2' stroke-linecap='round'/%3E%3C/svg%3E"),
    linear-gradient(120deg, #0369a1 0%, #0891b2 52%, #14b8a6 100%);
  padding: 36px 230px 40px 40px; border-radius: 24px; margin-bottom: 22px;
  box-shadow: 0 18px 40px -14px rgba(3,105,161,.65), inset 0 1px 0 rgba(255,255,255,.25);
  animation: riseIn .6s ease both;
}
/* garis detak jantung (EKG) di bagian bawah banner */
.hero::before {
  content: ""; position: absolute; left: 0; right: 0; bottom: 12px; height: 60px;
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='240' height='60' viewBox='0 0 240 60'%3E%3Cpolyline points='0,30 50,30 62,30 70,12 80,48 90,6 100,30 120,30 130,26 142,30 240,30' fill='none' stroke='white' stroke-width='2.2' stroke-linejoin='round' stroke-linecap='round'/%3E%3C/svg%3E");
  background-repeat: repeat-x; background-size: 240px 60px;
  opacity: .30;
}
/* ikon paru-paru di dalam lingkaran putih supaya kontras dengan banner */
.hero::after {
  content: "🫁";
  position: absolute; right: 46px; top: 50%; transform: translateY(-50%);
  width: 124px; height: 124px;
  display: flex; align-items: center; justify-content: center;
  font-size: 4.2rem; border-radius: 50%;
  background: radial-gradient(circle at 30% 25%, #ffffff 0%, #e6fbff 70%);
  border: 5px solid rgba(255,255,255,.6);
  box-shadow:
    0 16px 30px -8px rgba(3,45,90,.55),
    0 0 0 14px rgba(255,255,255,.14),
    0 0 0 30px rgba(255,255,255,.08);
}
.hero > * { position: relative; z-index: 1; }
.hero h1 {
  margin: 0 0 8px 0; padding: 0; color: #fff;
  font-size: 2.3rem; font-weight: 800; line-height: 1.15; letter-spacing: -.02em;
  text-shadow: 0 2px 14px rgba(0,50,90,.35);
}
.hero p { margin: 0; opacity: .96; font-size: 1.02rem; max-width: 560px; text-shadow: 0 1px 8px rgba(0,50,90,.3); }
.badge {
  display: inline-block; margin: 18px 10px 0 0; padding: 6px 15px;
  background: rgba(255,255,255,.20); border: 1px solid rgba(255,255,255,.4);
  border-radius: 999px; font-size: .82rem; font-weight: 600;
  backdrop-filter: blur(6px); transition: background .2s ease, transform .2s ease;
}
.badge:hover { background: rgba(255,255,255,.34); transform: translateY(-1px); }
@media (max-width: 760px) {
  .hero { padding: 28px 24px 32px 24px; }
  .hero::after { display: none; }
  .hero h1 { font-size: 1.7rem; }
}

/* ---------- judul bagian ---------- */
.stMainBlockContainer h3, .block-container h3 {
  position: relative; padding-left: 16px;
  font-weight: 700; letter-spacing: -.01em;
}
.stMainBlockContainer h3::before, .block-container h3::before {
  content: ""; position: absolute; left: 0; top: .32em; bottom: .22em;
  width: 5px; border-radius: 4px;
  background: linear-gradient(180deg, var(--acc-4), var(--acc-2));
}
[data-testid="stWidgetLabel"] p { font-weight: 600; }

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background-image: linear-gradient(180deg, rgba(6,182,212,.22), rgba(45,212,191,.06));
  border-right: 1px solid rgba(6,182,212,.35);
}
[data-testid="stSidebar"] h2 { font-size: 1.15rem; font-weight: 700; }

/* ---------- upload ---------- */
[data-testid="stFileUploaderDropzone"] {
  border: 2px dashed rgba(6,182,212,.7); border-radius: 18px;
  background: rgba(6,182,212,.09); padding: 22px;
  transition: border-color .2s ease, background .2s ease, box-shadow .2s ease, transform .2s ease;
}
[data-testid="stFileUploaderDropzone"]:hover {
  border-color: var(--acc-4); background: rgba(45,212,191,.16);
  box-shadow: 0 10px 24px -12px rgba(45,212,191,.8); transform: translateY(-1px);
}
[data-testid="stFileUploaderDropzone"] button { border-radius: 999px; }

/* ---------- gambar ---------- */
[data-testid="stImage"] img {
  border-radius: 18px; border: 1px solid rgba(6,182,212,.4);
  box-shadow: 0 14px 32px -16px rgba(0,0,0,.6);
}
[data-testid="stCaptionContainer"] { opacity: .8; }

/* ---------- tombol ---------- */
[data-testid="stBaseButton-primary"] {
  background: linear-gradient(135deg, var(--acc-2), var(--acc-4));
  color: #fff; border: 0 !important; border-radius: 999px;
  padding: .65rem 1.8rem; font-weight: 700; letter-spacing: .01em;
  box-shadow: 0 12px 24px -12px rgba(2,132,199,.95);
  transition: transform .15s ease, box-shadow .15s ease, filter .15s ease;
}
[data-testid="stBaseButton-primary"] * { color: inherit; }
[data-testid="stBaseButton-primary"]:hover:not(:disabled) {
  transform: translateY(-2px); filter: brightness(1.08); color: #fff;
  box-shadow: 0 16px 28px -12px rgba(6,182,212,1);
}
[data-testid="stBaseButton-primary"]:active:not(:disabled) { transform: translateY(0); }
[data-testid="stBaseButton-primary"]:disabled {
  background: var(--glass); box-shadow: none; opacity: .55; color: inherit;
}

/* ---------- kartu hasil ---------- */
.result-card {
  position: relative; overflow: hidden;
  border: 1px solid rgba(6,182,212,.5); border-radius: 22px;
  padding: 24px 28px 24px 34px;
  background: linear-gradient(135deg, rgba(6,182,212,.24), rgba(45,212,191,.10));
  box-shadow: 0 18px 38px -20px rgba(2,132,199,.8);
  animation: riseIn .5s ease both;
}
.result-card::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 7px;
  background: linear-gradient(180deg, var(--acc-4), var(--acc-2));
}
.result-card .label {
  font-size: .72rem; font-weight: 700; letter-spacing: .22em;
  text-transform: uppercase; color: #0e7490;
}
.result-card .brand {
  margin: 6px 0 12px 0; font-size: 2.5rem; font-weight: 800; line-height: 1.15;
  background: linear-gradient(90deg, #0ea5e9, #14b8a6);
  -webkit-background-clip: text; background-clip: text;
  -webkit-text-fill-color: transparent; color: transparent;
}
.result-card .prob b {
  display: inline-block; margin-left: 4px; padding: 3px 14px; border-radius: 999px;
  background: rgba(45,212,191,.22); border: 1px solid rgba(45,212,191,.6);
  font-weight: 700;
}

/* ---------- kartu penolakan ---------- */
.reject-card {
  position: relative; overflow: hidden;
  border: 1px solid rgba(239,68,68,.45); border-radius: 22px;
  padding: 22px 28px 22px 34px;
  background: linear-gradient(135deg, rgba(239,68,68,.12), rgba(251,146,60,.08));
  box-shadow: 0 18px 38px -22px rgba(220,38,38,.7);
  animation: riseIn .5s ease both;
}
.reject-card::before {
  content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 7px;
  background: linear-gradient(180deg, #f97316, #dc2626);
}
.reject-card .label {
  font-size: .72rem; font-weight: 700; letter-spacing: .22em; color: #b91c1c;
}
.reject-card .title { margin: 6px 0 8px 0; font-size: 1.6rem; font-weight: 800; color: #b91c1c; }
.reject-card .reason { font-size: .98rem; line-height: 1.5; }

/* ---------- bar probabilitas ---------- */
[data-testid="stProgress"] { margin-bottom: .35rem; }
[data-testid="stProgress"] [role="progressbar"] > div { border-radius: 999px; overflow: hidden; }
[data-testid="stProgress"] [role="progressbar"] > div > div {
  background-image: linear-gradient(90deg, var(--acc-2), var(--acc-4));
  border-radius: 999px;
}

/* ---------- expander, alert ---------- */
[data-testid="stExpander"] {
  border: 1px solid rgba(6,182,212,.35); border-radius: 16px; background: var(--glass);
  overflow: hidden; transition: box-shadow .2s ease;
}
[data-testid="stExpander"]:hover { box-shadow: 0 10px 26px -18px rgba(6,182,212,.9); }
[data-testid="stAlert"] {
  border-radius: 16px; border: 1px solid var(--line);
  border-left: 6px solid #f5a524; background: rgba(245,165,36,.10);
}

/* ---------- animasi ---------- */
@keyframes riseIn {
  from { opacity: 0; transform: translateY(14px); }
  to   { opacity: 1; transform: none; }
}
</style>
<div class="hero">
  <h1>Klasifikasi Citra Rontgen Dada</h1>
  <p>Upload foto rontgen dada (X-ray), model akan memprediksi kelasnya dengan fitur GLCM.</p>
  <span class="badge">1 · Upload gambar</span>
  <span class="badge">2 · Klik prediksi</span>
  <span class="badge">3 · Lihat hasil</span>
</div>
""",
    unsafe_allow_html=True,
)

import base64

for _ext, _mime in (("jpg", "image/jpeg"), ("jpeg", "image/jpeg"),
                    ("png", "image/png"), ("webp", "image/webp")):
    _banner = Path(__file__).resolve().parent / f"banner.{_ext}"
    if _banner.exists():
        _b64 = base64.b64encode(_banner.read_bytes()).decode()
        st.markdown(
            f"""<style>
.hero {{
  background: linear-gradient(135deg, rgba(11,58,102,.78), rgba(19,102,160,.40)),
              url("data:{_mime};base64,{_b64}") center / cover no-repeat;
}}
.hero::after {{ content: none; }}
</style>""",
            unsafe_allow_html=True,
        )
        break

st.warning("⚠️ Aplikasi ini hanya untuk keperluan pembelajaran (tugas UAS) dan BUKAN alat diagnosis medis. Hasil prediksi tidak boleh dipakai untuk keputusan klinis.")

# library berat diload setelah header muncul
with st.spinner("Memuat library (pertama kali bisa 1-2 menit)..."):
    import joblib
    from glcm_utils import check_chest_xray, feature_summary, glcm_features, load_gray

if not MODEL_PATH.exists():
    st.warning("Model belum ada. Jalankan dulu training di terminal:\n\n"
               "`python train.py --zip archive.zip --ann <file_anotasi.txt>`")
    st.stop()


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


bundle = get_model()
model = bundle["model"]
algo_key = bundle.get("algo", "svm")
if len(bundle.get("models", {})) > 1:  
    _names = {"svm": "SVM", "rf": "Random Forest"}
    algo_key = st.sidebar.selectbox("Algoritma prediksi", list(bundle["models"]),
                                    index=list(bundle["models"]).index(algo_key),
                                    format_func=lambda k: _names.get(k, k))
    model = bundle["models"][algo_key]

with st.sidebar:
    st.header("Info model")
    st.write(f"Algoritma: **{algo_key.upper()}**")
    if "acc" in bundle and algo_key == bundle.get("algo"):
        st.write(f"Akurasi uji: **{bundle['acc'] * 100:.1f}%**")
    st.write(f"Jumlah kelas: **{len(model.classes_)}**")
    with st.expander("Daftar kelas"):
        st.write(", ".join(str(c).replace("_", " ") for c in model.classes_))

if bundle.get("cv_summary"):
    with st.expander(f"Perbandingan algoritma ({bundle.get('cv_k', 5)}-fold cross validation)"):
        cv_df = pd.DataFrame(bundle["cv_summary"])
        st.dataframe(cv_df.round(2), hide_index=True, use_container_width=True)
        st.bar_chart(cv_df.set_index("Algoritma")[["Akurasi", "F1-Score"]])
        st.success(f"Algoritma terbaik: **{bundle.get('cv_best')}** "
                   f"(dipakai di aplikasi: **{algo_key.upper()}**)")

left, right = st.columns(2, gap="large")

with left:
    st.subheader("Upload rontgen")
    img_file = st.file_uploader("Pilih gambar rontgen dada",
                                type=["jpg", "jpeg", "png", "bmp", "webp"])
    if img_file:
        st.image(img_file, caption=img_file.name, width=300)
    go = st.button("Prediksi kelas", type="primary", disabled=img_file is None)

with right:
    st.subheader("Hasil prediksi")
    if go and img_file:
        # 1) cek warna: rontgen dada harus abu-abu, foto berwarna ditolak
        ok, reason = check_chest_xray(img_file)
        gray = load_gray(img_file)
        feats = glcm_features(gray)
        # 2) cek pola tekstur: harus mirip rontgen di dataset latih 
        ood = bundle.get("ood")
        if ok and ood is not None:
            score = float(ood["model"].decision_function(feats.reshape(1, -1))[0])
            if score < ood["threshold"]:
                ok = False
                reason = ("Pola teksturnya tidak mirip dengan rontgen dada pada dataset latih, "
                          "jadi tidak bisa diklasifikasikan.")
        if not ok:
            st.markdown(
                f"""<div class="reject-card">
                    <div class="label">TIDAK DAPAT DIKLASIFIKASI</div>
                    <div class="title">Gambar ini bukan rontgen dada</div>
                    <div class="reason">{reason}</div>
                </div>""",
                unsafe_allow_html=True,
            )
            st.caption("Silakan upload foto rontgen dada (X-ray) yang jelas, "
                       "idealnya mirip citra pada dataset.")
            st.stop()
        proba = model.predict_proba(feats.reshape(1, -1))[0]
        order = np.argsort(proba)[::-1][:5]
        top = model.classes_[order[0]]

        st.markdown(
            f"""<div class="result-card">
                <div class="label">KELAS PREDIKSI</div>
                <div class="brand">{str(top).replace("_", " ")}</div>
                <div class="prob">Probabilitas: <b>{proba[order[0]] * 100:.1f}%</b></div>
            </div>""",
            unsafe_allow_html=True,
        )

        st.markdown("**Top 5 probabilitas**")
        for idx in order:
            st.write(f"{str(model.classes_[idx]).replace('_', ' ')} — {proba[idx] * 100:.1f}%")
            st.progress(float(proba[idx]))

        with st.expander("Detail proses (grayscale & fitur GLCM)"):
            c1, c2 = st.columns([1, 2])
            c1.image(gray, caption="Grayscale 128x128", clamp=True)
            summ = pd.DataFrame({"Properti": list(feature_summary(feats).keys()),
                                 "Rata-rata": list(feature_summary(feats).values())})
            c2.dataframe(summ.round(4), hide_index=True, use_container_width=True)
            c2.caption("Total 72 fitur GLCM (6 properti × 3 jarak × 4 sudut) "
                       "dipakai sebagai input model.")
    else:
        st.caption("Hasil akan muncul di sini setelah tombol prediksi ditekan.")