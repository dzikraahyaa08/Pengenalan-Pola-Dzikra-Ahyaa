import os
import glob
import shutil
import subprocess
import tempfile
import librosa
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


# ==================================================
# 1. PENGATURAN
# ==================================================

# Lokasi folder utama proyek
BASE_PATH = r"C:\Users\ASUS\pepol"

# Folder kelas audio
CLASSES = ["saa", "sta", "sya"]

# Lokasi FFmpeg di komputer kamu
FFMPEG_BIN = (
    r"D:\aplikasi D\ffmpeg-9.0.2-essentials_build\bin")

# Tambahkan FFmpeg ke PATH
if os.path.isdir(FFMPEG_BIN):
    os.environ["PATH"] = (
        FFMPEG_BIN
        + os.pathsep
        + os.environ.get("PATH", "")
    )
FFMPEG_PATH = shutil.which("ffmpeg")

# File CSV hasil ekstraksi
OUTPUT_CSV_FULL = os.path.join(BASE_PATH, "dataset_mfcc_hijaiyah_full.csv")
OUTPUT_CSV_TRAIN = os.path.join(BASE_PATH, "dataset_mfcc_latih.csv")
OUTPUT_CSV_TEST = os.path.join(BASE_PATH, "dataset_mfcc_uji.csv")

# Parameter Pembagian Data (Train-Test Split: 80% Latih, 20% Uji)
TEST_SIZE = 0.2
RANDOM_STATE = 42

# Ekstensi file audio yang didukung
AUDIO_EXTENSIONS = [
    "*.m4a", "*.wav", "*.mp3", "*.mpeg", 
    "*.mp4", "*.flac", "*.aac", "*.ogg"
]


# ==================================================
# 2. MENCARI FILE AUDIO
# ==================================================

def cari_file_audio(folder):
    daftar_file = []
    for ekstensi in AUDIO_EXTENSIONS:
        pola = os.path.join(folder, ekstensi)
        daftar_file.extend(glob.glob(pola))
    return sorted(set(daftar_file))


# ==================================================
# 3. EKSTRAKSI MFCC
# ==================================================

def ekstraksi_mfcc(file_path):
    if not FFMPEG_PATH: 
        raise RuntimeError("FFmpeg tidak ditemukan. Periksa lokasi FFmpeg.")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as temp_file:
        wav_path = temp_file.name

    try:
        perintah = [ 
            # Audio .m4a dikonversi ke WAV mono, 16 kHz, PCM 16-bit menggunakan FFmpeg.
            
            FFMPEG_PATH, "-hide_banner", "-loglevel", "error", "-y",
            "-i", file_path, "-vn", "-ac", "1", "-ar", "16000",
            "-c:a", "pcm_s16le", wav_path
        ]

        hasil = subprocess.run(perintah, capture_output=True, text=True)

        if hasil.returncode != 0:
            pesan = hasil.stderr.strip()
            raise RuntimeError("Konversi FFmpeg gagal: " + pesan[-1000:])
        
# librosa.load membaca WAV dan menormalisasi amplitudo ke float -1.0 hingga 1.0.
        audio, sr = librosa.load(wav_path, sr=16000, mono=True)

        if len(audio) == 0:
            raise ValueError("Audio kosong.")
# Menghapus jeda hening di awal dan akhir audio (top_db=25)
# agar fitur MFCC lebih fokus pada suara pelafalan huruf. 
        audio, _ = librosa.effects.trim(audio, top_db=25)

        if len(audio) < 512:
            raise ValueError("Audio terlalu pendek setelah pemotongan hening.")
#(windowing dan framing)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13, n_fft=512, hop_length=160, n_mels=40) 
        delta = librosa.feature.delta(mfcc)
        delta2 = librosa.feature.delta(mfcc, order=2)
# 96 Mengekstraksi 13 koefisien MFCC per frame dengan FFT 512,
# 96 hop_length 160, dan 40 filter Mel untuk merepresentasikan karakteristik suara.
        fitur = np.concatenate([
            np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
            np.mean(delta, axis=1), np.std(delta, axis=1),
            np.mean(delta2, axis=1), np.std(delta2, axis=1)
        ])
# Menghitung MFCC, Delta, dan Delta-Delta untuk menangkap perubahan suara.
# Mean dan Std dari ketiganya menghasilkan 78 fitur berdimensi tetap per audio.
# Seluruh fitur beserta label disimpan ke dalam file CSV.
        return fitur

    finally:
        if os.path.exists(wav_path):
            os.remove(wav_path)


# ==================================================
# 4. MEMBUAT NAMA KOLOM FITUR
# ==================================================

def simpan_csv(dataframe, path_tujuan):
    try:
        dataframe.to_csv(path_tujuan, index=False, sep=";", decimal=",", encoding="utf-8-sig")
        return True
    except PermissionError:
        nama = os.path.basename(path_tujuan)
        print(f"\n[PERINGATAN] File '{nama}' tidak dapat disimpan!")
        print(f"Penyebab: File '{nama}' sedang dibuka di Microsoft Excel.")
        print(f"Solusi  : Tutup file '{nama}' di Excel, lalu jalankan kembali program ini.\n")
        return False

def buat_nama_kolom():
    nama_kolom = []
    kelompok = ["mfcc_mean", "mfcc_std", "delta_mean", "delta_std", "delta2_mean", "delta2_std"]
    for jenis in kelompok:
        for nomor in range(1, 14):
            nama_kolom.append(f"{jenis}_{nomor}")
    return nama_kolom


# ==================================================
# 5. PROGRAM UTAMA
# ==================================================
def main():
    print("=" * 55)
    print("EKSTRAKSI FITUR MFCC AUDIO HIJAIYAH")
    print("=" * 55)

    if not os.path.isdir(BASE_PATH):
        print("\nERROR: Folder proyek tidak ditemukan.")
        return

    if not FFMPEG_PATH:
        print("\nERROR: FFmpeg tidak ditemukan.")
        return
    semua_fitur = []
    semua_label = []
    jumlah_gagal = 0

    for kelas in CLASSES:
        folder_kelas = os.path.join(BASE_PATH, kelas)
        print("\n" + "-" * 45)
        print("Memproses kelas:", kelas)

        if not os.path.isdir(folder_kelas):
            print("Folder kelas tidak ditemukan, lewati kelas ini.")
            continue

        daftar_audio = cari_file_audio(folder_kelas)
        if len(daftar_audio) == 0:
            print("Tidak ada file audio di folder ini.")
            continue

        print("Jumlah audio ditemukan:", len(daftar_audio))

        for nomor, file_audio in enumerate(daftar_audio, start=1):
            nama_file = os.path.basename(file_audio)
            try:
                fitur = ekstraksi_mfcc(file_audio)
                semua_fitur.append(fitur)
                semua_label.append(kelas)
                print(f"[BERHASIL] {nomor}/{len(daftar_audio)} - {nama_file}")
            except Exception as error:
                jumlah_gagal += 1
                print(f"[GAGAL] {nama_file}\n          Penyebab: {error}")

    # ==================================================
    # 6. MENYIMPAN DATASET CSV
    # ==================================================

    print("\n" + "=" * 55)
    print("RINGKASAN EKSTRAKSI DATA")
    print("=" * 55)

    if len(semua_fitur) == 0:
        print("\nTidak ada audio yang berhasil diproses.")
        return

    # Membuat DataFrame
    nama_kolom = buat_nama_kolom()
    df = pd.DataFrame(semua_fitur, columns=nama_kolom)
    df["label"] = semua_label

    # Pembagian Data Latih dan Data Uji (Stratified Split agar proporsi kelas seimbang)
    df_latih, df_uji = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    # Menyimpan data utuh, data latih, dan data uji
    sukses_full = simpan_csv(df, OUTPUT_CSV_FULL)
    sukses_latih = simpan_csv(df_latih, OUTPUT_CSV_TRAIN)
    sukses_uji = simpan_csv(df_uji, OUTPUT_CSV_TEST)

    print("\nEKSTRAKSI DATA & PEMBAGIAN BERHASIL!")
    print(f"Total seluruh data : {len(df)} baris")
    persen_latih = int((1 - TEST_SIZE) * 100)
    persen_uji = int(TEST_SIZE * 100)

    print("\n" + "=" * 65)
    print(f"TABEL PEMBAGIAN DATASET ({persen_latih}% DATA LATIH : {persen_uji}% DATA UJI)")
    print("=" * 65)
    print(f"{'Kelas':<10} {'Total Data':<15} {'Data Latih (' + str(persen_latih) + '%)':<20} {'Data Uji (' + str(persen_uji) + '%)':<15}")
    print("-" * 65)
    for k in sorted(df['label'].unique()):
        tot_k = (df['label'] == k).sum()
        latih_k = (df_latih['label'] == k).sum()
        uji_k = (df_uji['label'] == k).sum()
        print(f"{k:<10} {tot_k:<15} {latih_k:<20} {uji_k:<15}")
    print("-" * 65)
    tot_all = len(df)
    tot_latih = len(df_latih)
    tot_uji = len(df_uji)
    print(f"{'TOTAL':<10} {tot_all:<15} {tot_latih:<20} {tot_uji:<15}")
    print("=" * 65)

    print("\nLokasi File CSV Tersimpan:")
    print(f"1. Data Utuh (100%) : {OUTPUT_CSV_FULL}")
    print(f"2. Data Latih ({persen_latih}%) : {OUTPUT_CSV_TRAIN}")
    print(f"3. Data Uji ({persen_uji}%)   : {OUTPUT_CSV_TEST}")

if __name__ == "__main__":
    main()