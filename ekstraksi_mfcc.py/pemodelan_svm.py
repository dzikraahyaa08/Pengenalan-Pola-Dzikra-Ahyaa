import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix

# Mengimpor fungsi ekstraksi_mfcc dari file ekstraksi_mfcc.py milik Anda sendiri
from ekstraksi_mfcc import ekstraksi_mfcc


# ==================================================
# 1. PENGATURAN LOKASI FILE DATASET
# ==================================================
BASE_PATH = r"C:\Users\ASUS\pepol"
FILE_LATIH = os.path.join(BASE_PATH, "dataset_mfcc_latih.csv")
FILE_UJI = os.path.join(BASE_PATH, "dataset_mfcc_uji.csv")

# File audio untuk diuji langsung (bisa diganti sesuai keinginan)
CONTOH_AUDIO_UJI = [
    os.path.join(BASE_PATH, "saa", "2.1.m4a"),
    os.path.join(BASE_PATH, "sta", "1.m4a"),
    os.path.join(BASE_PATH, "sya", "1 (1).m4a"),
]


def main():
    print("=" * 68)
    print("  KLASIFIKASI HURUF HIJAIYAH (SAA, STA, SYA) - SVM (RBF & OvO)")
    print("=" * 68)

    # 1. Membaca dataset latih (80%) dan uji (20%)
    df_latih = pd.read_csv(FILE_LATIH, sep=";", decimal=",")
    df_uji = pd.read_csv(FILE_UJI, sep=";", decimal=",")

    X_latih = df_latih.drop(columns=["label"]).values
    y_latih = df_latih["label"].values
    X_uji = df_uji.drop(columns=["label"]).values
    y_uji = df_uji["label"].values

    # 2. Standarisasi Z-Score
    scaler = StandardScaler()
    X_latih_scaled = scaler.fit_transform(X_latih)
    X_uji_scaled = scaler.transform(X_uji)

    # 3. Melatih model SVM One-vs-One
    model_svm = SVC(kernel="rbf", C=1.0, gamma="scale", decision_function_shape="ovo", random_state=42)
    model_svm.fit(X_latih_scaled, y_latih)

    # Info ringkas dataset & model
    n_sv = model_svm.n_support_
    print(f"Dataset      : 118 Latih (80%) | 30 Uji (20%) | 78 Fitur MFCC")
    print(f"Model SVM    : Kernel RBF | C=1.0 | gamma={model_svm._gamma:.6f}")
    print(f"Support Vec  : {len(model_svm.support_)} titik batas (saa={n_sv[0]}, sta={n_sv[1]}, sya={n_sv[2]})")
    print("-" * 68)

    # 4. Prediksi 30 Data Uji
    y_pred = model_svm.predict(X_uji_scaled)
    akurasi = accuracy_score(y_uji, y_pred)

    # Menampilkan tabel hasil 30 data uji secara ringkas berdampingan (2 kolom)
    print("HASIL PREDIKSI 30 DATA UJI (dataset_mfcc_uji.csv):")
    print(f"{'No.':<4} {'Asli':<6} {'Pred':<6} {'Status':<8} | {'No.':<4} {'Asli':<6} {'Pred':<6} {'Status':<8}")
    print("-" * 68)
    setengah = len(y_uji) // 2
    for i in range(setengah):
        j = i + setengah
        st_i = "BENAR" if y_uji[i] == y_pred[i] else "SALAH"
        st_j = "BENAR" if y_uji[j] == y_pred[j] else "SALAH"
        kol_kiri = f"{i+1:<4} {y_uji[i]:<6} {y_pred[i]:<6} [{st_i}]"
        kol_kanan = f"{j+1:<4} {y_uji[j]:<6} {y_pred[j]:<6} [{st_j}]"
        print(f"{kol_kiri:<32} | {kol_kanan}")
    print("-" * 68)
    print(f"AKURASI TOTAL: {akurasi * 100:.2f}% ({np.sum(y_uji == y_pred)} dari {len(y_uji)} data uji tepat)")

    # 5. Confusion Matrix & Metrik Evaluasi
    daftar_kelas = sorted(np.unique(y_uji))
    cm = confusion_matrix(y_uji, y_pred, labels=daftar_kelas)

    print("\nCONFUSION MATRIX (3x3):")
    df_cm = pd.DataFrame(cm, index=[f"Asli {k}" for k in daftar_kelas], columns=[f"Pred {k}" for k in daftar_kelas])
    print(df_cm)

    print("\nLAPORAN METRIK EVALUASI (Akurasi, Precision, Recall, Spesifisitas, F1):")
    print(f"{'Kelas':<6} {'TP':>3} {'FP':>3} {'FN':>3} {'TN':>3} | {'Precision':>9} {'Recall':>8} {'Spesif.':>8} {'F1-Score':>9}")
    print("-" * 68)
    list_prec, list_rec, list_spec, list_f1 = [], [], [], []
    for idx, k in enumerate(daftar_kelas):
        tp = cm[idx, idx]
        fp = cm[:, idx].sum() - tp
        fn = cm[idx, :].sum() - tp
        tn = cm.sum() - (tp + fp + fn)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0
        spec = tn / (tn + fp) if (tn + fp) > 0 else 0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0
        list_prec.append(prec)
        list_rec.append(rec)
        list_spec.append(spec)
        list_f1.append(f1)
        print(f"{k:<6} {tp:>3} {fp:>3} {fn:>3} {tn:>3} | {prec:>9.4f} {rec:>8.4f} {spec:>8.4f} {f1:>9.4f}")
    print("-" * 68)
    print(f"{'Rata2':<22} | {np.mean(list_prec):>9.4f} {np.mean(list_rec):>8.4f} {np.mean(list_spec):>8.4f} {np.mean(list_f1):>9.4f}")
    print(f"Akurasi Total          : {akurasi:.4f} ({akurasi * 100:.2f}%)\n")

    # 6. Uji langsung file audio
    print("UJI LANGSUNG FILE REKAMAN AUDIO (.m4a) & SKOR DUEL OvO:")
    for path_audio in CONTOH_AUDIO_UJI:
        if os.path.exists(path_audio):
            fitur_78 = ekstraksi_mfcc(path_audio).reshape(1, -1)
            fitur_scaled = scaler.transform(fitur_78)

            tebakan = model_svm.predict(fitur_scaled)[0]
            skor_ovo = model_svm.decision_function(fitur_scaled)[0]

            nama_file = os.path.relpath(path_audio, BASE_PATH)
            print(
                f"- {nama_file:<15} -> Tebakan: {tebakan.upper():<4} | "
                f"OvO [saa-sta: {skor_ovo[0]:+.4f}, saa-sya: {skor_ovo[1]:+.4f}, sta-sya: {skor_ovo[2]:+.4f}]"
            )
    print("=" * 68)


if __name__ == "__main__":
    main()
