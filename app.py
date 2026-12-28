import os, shutil, subprocess, tempfile
import librosa, numpy as np, pandas as pd, streamlit as st
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

st.set_page_config(page_title="Klasifikasi Huruf Hijaiyah (MFCC & SVM)", layout="wide")

BASE = os.path.dirname(os.path.abspath(__file__))
FFMPEG_WIN = r"D:\aplikasi D\ffmpeg-9.0.2-essentials_build\bin"
if os.path.isdir(FFMPEG_WIN):
    os.environ["PATH"] = FFMPEG_WIN + os.pathsep + os.environ.get("PATH", "")
FFMPEG = shutil.which("ffmpeg")


def ekstrak_78(path):
    if not FFMPEG:
        raise RuntimeError("FFmpeg tidak ditemukan.")
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as t:
        wav = t.name
    try:
        res = subprocess.run(
            [FFMPEG, "-hide_banner", "-loglevel", "error", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", wav],
            capture_output=True, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError("Konversi FFmpeg gagal: " + res.stderr.strip()[-500:])
        y, sr = librosa.load(wav, sr=16000, mono=True)
        if len(y) == 0:
            raise ValueError("Audio kosong.")
        y, _ = librosa.effects.trim(y, top_db=25)
        if len(y) < 512:
            raise ValueError("Audio terlalu pendek setelah pemotongan hening.")
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13, n_fft=512, hop_length=160, n_mels=40)
        d1 = librosa.feature.delta(mfcc)
        d2 = librosa.feature.delta(mfcc, order=2)
        return np.concatenate([
            np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
            np.mean(d1, axis=1), np.std(d1, axis=1),
            np.mean(d2, axis=1), np.std(d2, axis=1),
        ])
    finally:
        if os.path.exists(wav):
            os.remove(wav)


@st.cache_resource
def muat_model():
    df_tr = pd.read_csv(os.path.join(BASE, "dataset_mfcc_latih.csv"), sep=";", decimal=",")
    df_te = pd.read_csv(os.path.join(BASE, "dataset_mfcc_uji.csv"), sep=";", decimal=",")
    X_tr, y_tr = df_tr.drop(columns=["label"]).values, df_tr["label"].values
    X_te, y_te = df_te.drop(columns=["label"]).values, df_te["label"].values
    scaler = StandardScaler()
    Z_tr, Z_te = scaler.fit_transform(X_tr), scaler.transform(X_te)
    model = SVC(kernel="rbf", C=1.0, gamma="scale", decision_function_shape="ovo", probability=True, random_state=42).fit(Z_tr, y_tr)
    kelas = sorted(np.unique(y_te))
    y_pred = model.predict(Z_te)
    return scaler, model, kelas, X_tr.shape[1], len(y_tr), y_te, y_pred


scaler, model, kelas, n_fitur, n_latih, y_te, y_pred_awal = muat_model()
if "y_asli" not in st.session_state:
    st.session_state.y_asli = list(y_te)
    st.session_state.y_pred = list(y_pred_awal)


def hitung_metrik(ya, yp):
    cm = confusion_matrix(ya, yp, labels=kelas)
    acc = accuracy_score(ya, yp)
    rows = []
    for i, k in enumerate(kelas):
        tp = int(cm[i, i])
        fp = int(cm[:, i].sum() - tp)
        fn = int(cm[i, :].sum() - tp)
        tn = int(cm.sum() - (tp + fp + fn))
        p = tp / (tp + fp) if (tp + fp) else 0
        r = tp / (tp + fn) if (tp + fn) else 0
        s = tn / (tn + fp) if (tn + fp) else 0
        f1 = 2 * p * r / (p + r) if (p + r) else 0
        rows.append({"Kelas": k, "TP": tp, "FP": fp, "FN": fn, "TN": tn, "Precision": p, "Recall": r, "Spesifisitas": s, "F1-Score": f1})
    return cm, acc, pd.DataFrame(rows)


st.title("KLASIFIKASI HURUF HIJAIYAH (SAA, STA, SYA)")
st.caption("78 Fitur MFCC • Standarisasi Z-Score • SVM RBF (One-vs-One)")

cm, acc, df_mt = hitung_metrik(st.session_state.y_asli, st.session_state.y_pred)
sv = model.n_support_
st.write(f"**Latih:** {n_latih} | **Uji:** {len(st.session_state.y_asli)} | **Fitur:** {n_fitur} | **Gamma:** `{model._gamma:.6f}` | **Support Vectors:** {len(model.support_)} (`saa={sv[0]}, sta={sv[1]}, sya={sv[2]}`)")

cols = st.columns(5)
for c, nm, v in zip(cols, ["Akurasi", "Precision", "Recall", "Spesifisitas", "F1-Score"],
                    [acc, df_mt["Precision"].mean(), df_mt["Recall"].mean(), df_mt["Spesifisitas"].mean(), df_mt["F1-Score"].mean()]):
    c.metric(nm, f"{v*100:.2f}%")

c_rst, c_cm = st.columns([1, 3])
if c_rst.button("Reset ke 30 Data Uji"):
    st.session_state.y_asli = list(y_te)
    st.session_state.y_pred = list(y_pred_awal)
    st.rerun()

with st.expander("Lihat Confusion Matrix (3x3) & TP / FP / FN / TN"):
    st.dataframe(pd.DataFrame(cm, index=[f"Asli '{k}'" for k in kelas], columns=[f"Pred '{k}'" for k in kelas]), use_container_width=True)
    df_show = df_mt.copy()
    for col in ["Precision", "Recall", "Spesifisitas", "F1-Score"]:
        df_show[col] = (df_show[col] * 100).map(lambda x: f"{x:.2f}%")
    st.dataframe(df_show, hide_index=True, use_container_width=True)

st.subheader("Pengujian File Rekaman Suara")
label_pilih = st.selectbox("Label Asli (opsional, pilih jika ingin ikut menghitung akurasi):", ["Auto / Tidak diketahui", "saa", "sta", "sya"])
up = st.file_uploader("Upload File Audio (.m4a, .wav, .mp3, .ogg)", type=["m4a", "wav", "mp3", "flac", "aac", "ogg"])

sta_rel = os.path.join("sta", "1.m4a") if os.path.exists(os.path.join(BASE, "sta", "1.m4a")) else os.path.join("tsa", "1.m4a")
b1, b2, b3 = st.columns(3)
pilih_contoh = None
if b1.button("Uji Cepat: saa/2.1"): pilih_contoh = (os.path.join(BASE, "saa", "2.1.m4a"), "saa")
if b2.button("Uji Cepat: sta/1"): pilih_contoh = (os.path.join(BASE, sta_rel), "sta")
if b3.button("Uji Cepat: sya/1 (1)"): pilih_contoh = (os.path.join(BASE, "sya", "1 (1).m4a"), "sya")

target_path, label_asli, hapus_tmp = None, None, False
if pilih_contoh and os.path.exists(pilih_contoh[0]):
    target_path, label_asli = pilih_contoh
elif up is not None:
    ext = os.path.splitext(up.name)[1] or ".m4a"
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as t:
        t.write(up.read()); target_path = t.name
    hapus_tmp = True
    if label_pilih in ("saa", "sta", "sya"):
        label_asli = label_pilih

if target_path:
    try:
        st.audio(target_path)
        f78 = ekstrak_78(target_path)
        fz = scaler.transform(f78.reshape(1, -1))
        pred = model.predict(fz)[0]
        sc = model.decision_function(fz)[0]
        conf = float(model.predict_proba(fz).max() * 100)
        win = ["saa" if sc[0] > 0 else "sta", "saa" if sc[1] > 0 else "sya", "sta" if sc[2] > 0 else "sya"]

        if label_asli in ("saa", "sta", "sya"):
            st.session_state.y_asli.append(label_asli)
            st.session_state.y_pred.append(pred)

        st.success(f"**HASIL PREDIKSI: HURUF '{pred.upper()}'** — Keyakinan Model: **{conf:.2f}%** | Voting: `saa={win.count('saa')}`, `sta={win.count('sta')}`, `sya={win.count('sya')}`")
        st.table(pd.DataFrame([
            {"Duel": "Duel 1", "Pasangan (+1 vs -1)": "saa vs sta", "Skor f(Z)": f"{sc[0]:+.6f}", "Pemenang": f"'{win[0]}' (+1)"},
            {"Duel": "Duel 2", "Pasangan (+1 vs -1)": "saa vs sya", "Skor f(Z)": f"{sc[1]:+.6f}", "Pemenang": f"'{win[1]}' (+1)"},
            {"Duel": "Duel 3", "Pasangan (+1 vs -1)": "sta vs sya", "Skor f(Z)": f"{sc[2]:+.6f}", "Pemenang": f"'{win[2]}' (+1)"},
        ]))
        st.code(f"mfcc_mean_1: {f78[0]:+.4f} -> Z={fz[0,0]:+.4f}  |  mfcc_mean_2: {f78[1]:+.4f} -> Z={fz[0,1]:+.4f}\nmfcc_std_1 : {f78[13]:+.4f} -> Z={fz[0,13]:+.4f}  |  delta_mean_1: {f78[26]:+.4f} -> Z={fz[0,26]:+.4f}")
    except Exception as e:
        st.error(f"Gagal memproses audio: {e}")
    finally:
        if hapus_tmp and os.path.exists(target_path):
            os.remove(target_path)
