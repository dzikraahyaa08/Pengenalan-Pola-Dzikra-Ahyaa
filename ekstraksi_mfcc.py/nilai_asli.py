
import os
import subprocess
import tempfile

import numpy as np
import pandas as pd
import soundfile as sf
import librosa

from scipy.fftpack import dct


# ==================================================
# 1. LOKASI FILE
# ==================================================

file_audio = r"C:\Users\ASUS\pepol\saa\2.1.m4a"

FFMPEG_PATH = (
    r"D:\aplikasi D\ffmpeg-9.0.2-essentials_build"
    r"\bin\ffmpeg.exe"
)

OUT = r"C:\Users\ASUS\pepol\frame1_data.xlsx"


# ==================================================
# 2. KONVERSI AUDIO KE WAV PCM SIGNED 16-BIT
# ==================================================

with tempfile.NamedTemporaryFile(
    suffix=".wav", delete=False
) as tmp:
    wav = tmp.name

try:
    subprocess.run(
        [
            FFMPEG_PATH,
            "-y",
            "-hide_banner",
            "-loglevel", "error",
            "-i", file_audio,
            "-vn",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            wav
        ],
        check=True
    )

    # Baca nilai integer PCM 16-bit secara langsung.
    pcm16, sr = sf.read(
        wav,
        dtype="int16",
        always_2d=False
    )

finally:
    if os.path.exists(wav):
        os.remove(wav)


# ==================================================
# 3. INTEGER PCM MENJADI FLOAT
# ==================================================

# Pembagi 32768 mempertahankan pemetaan signed PCM
# 16-bit ke rentang float sekitar -1 sampai 1.
y_asli = pcm16.astype(np.float32) / 32768.0

print("Sample rate:", sr)
print("Tipe data asli:", pcm16.dtype)
print("Jumlah sampel sebelum trim:", len(pcm16))
print("10 integer PCM pertama:", pcm16[:10])


# ==================================================
# 4. TRIM AUDIO DAN SAMAKAN INDEKS INTEGER
# ==================================================

y, indeks_trim = librosa.effects.trim(
    y_asli,
    top_db=25
)

awal, akhir = indeks_trim

# Ambil sampel integer yang sesuai dengan hasil trim.
pcm_trim = pcm16[awal:akhir]

print("Indeks trim:", indeks_trim)
print("Jumlah sampel setelah trim:", len(pcm_trim))


# ==================================================
# 5. PARAMETER MFCC
# ==================================================

n_fft = 512
hop = 160
n_mels = 40
n_mfcc = 13

if len(pcm_trim) == 0:
    raise ValueError("Audio kosong setelah proses trim.")

# Pastikan nilai float konsisten dengan PCM yang sudah di-trim.
y = pcm_trim.astype(np.float32) / 32768.0


# ==================================================
# 6. FRAME PERTAMA: CENTER=True, REFLECT PADDING
# ==================================================

# Padding 256 sampel di kiri dan kanan.
# Untuk audio yang sangat pendek, periksa panjangnya.
if len(y) < 2:
    raise ValueError(
        "Audio terlalu pendek untuk reflect padding."
    )

pcm_pad = np.pad(
    pcm_trim,
    (n_fft // 2, n_fft // 2),
    mode="reflect"
)

# 512 integer pertama setelah padding.
frame1_int16 = pcm_pad[:n_fft]

# Konversi frame integer ke float.
frame1 = frame1_int16.astype(np.float32) / 32768.0
print('\n' + '=' * 55)
print('BUKTI NILAI INTEGER ASLI FRAME 1 (PCM 16-BIT)')
print('=' * 55)
print('Nilai Integer Asli Frame 1 (8 titik pertama):')
print(frame1_int16[:8])
print('Nilai Float Desimal Frame 1 (Integer / 32768):')
print(np.round(frame1[:8], 6))
print('=' * 55 + '\n')


# ==================================================
# 7. WINDOW HANN
# ==================================================

win = librosa.filters.get_window(
    "hann",
    n_fft,
    fftbins=True
)

frame_windowed = frame1 * win


# ==================================================
# 8. FFT DAN POWER SPECTRUM
# ==================================================

X = np.fft.rfft(frame_windowed)

power = np.abs(X) ** 2

print("Jumlah titik FFT:", len(X))
# Untuk n_fft=512, rFFT menghasilkan 257 titik.


# ==================================================
# 9. MEL FILTERBANK DAN ENERGI MEL FRAME 1
# ==================================================

mel_fb = librosa.filters.mel(
    sr=sr,
    n_fft=n_fft,
    n_mels=n_mels
)

mel_E = mel_fb @ power


# ==================================================
# 10. MEL SPECTROGRAM SELURUH AUDIO
# ==================================================

S = librosa.feature.melspectrogram(
    y=y,
    sr=sr,
    n_fft=n_fft,
    hop_length=hop,
    n_mels=n_mels,
    window="hann",
    center=True,
    pad_mode="reflect",
    power=2.0
)

# dB dihitung terhadap keseluruhan spektrogram.
S_db = librosa.power_to_db(
    S,
    ref=1.0,
    amin=1e-10,
    top_db=80.0
)


# ==================================================
# 11. MFCC MENGGUNAKAN LIBROSA
# ==================================================

mfcc_all = librosa.feature.mfcc(
    S=S_db,
    n_mfcc=n_mfcc,
    dct_type=2,
    norm="ortho"
)


# ==================================================
# 12. DCT MANUAL FRAME PERTAMA
# ==================================================

mfcc_manual = dct(
    S_db[:, 0],
    type=2,
    norm="ortho"
)[:n_mfcc]

mfcc_librosa_frame1 = mfcc_all[:, 0]


# ==================================================
# 13. VERIFIKASI FRAME DAN MFCC
# ==================================================

# Bandingkan energi Mel manual dengan frame pertama.
selisih_mel = np.max(
    np.abs(mel_E - S[:, 0])
)

selisih_mfcc = np.max(
    np.abs(mfcc_manual - mfcc_librosa_frame1)
)

print("\n=== HASIL VERIFIKASI ===")
print("Selisih energi Mel:", selisih_mel)
print("Selisih DCT manual vs MFCC:", selisih_mfcc)

print(
    "MFCC frame 1 (3 pertama):",
    mfcc_librosa_frame1[:3]
)

# Hitung MFCC standar (persis sama dengan ekstraksi_mfcc.py & Excel)
mfcc_std = librosa.feature.mfcc(
    y=y,
    sr=sr,
    n_mfcc=n_mfcc,
    n_fft=n_fft,
    hop_length=hop,
    n_mels=n_mels
)

print("\n" + "=" * 55)
print("13 KOEFISIEN MFCC FRAME 1 (COCOK DENGAN EXCEL)")
print("=" * 55)
for i in range(n_mfcc):
    print(f"c_{i+1:02d} (MFCC {i+1:02d}): {mfcc_std[i, 0]:.5f}")
print("=" * 55)
print(f"Rata-rata 60 Frame c_01 (Masuk ke CSV): {np.mean(mfcc_std[0]):.5f}")
print("=" * 55)


# ==================================================
# 14. SIMPAN HASIL KE EXCEL
# ==================================================

with pd.ExcelWriter(OUT) as w:

    # Sampel PCM integer asli dan float.
    pd.DataFrame({
        "n": np.arange(n_fft),
        "sampel_int16_asli": frame1_int16,
        "sampel_float": frame1,
        "hann": win,
        "sampel_setelah_window": frame_windowed
    }).to_excel(
        w,
        sheet_name="frame1_sampel",
        index=False
    )

    # Hasil FFT dan power spectrum.
    pd.DataFrame({
        "k": np.arange(len(power)),
        "frekuensi_hz": (
            np.arange(len(power)) * sr / n_fft
        ),
        "real": X.real,
        "imag": X.imag,
        "power": power
    }).to_excel(
        w,
        sheet_name="spektrum",
        index=False
    )

    # Mel filterbank.
    pd.DataFrame(mel_fb).to_excel(
        w,
        sheet_name="mel_filterbank",
        index=False,
        header=False
    )

    # Energi Mel frame pertama dan dB.
    pd.DataFrame({
        "m": np.arange(1, n_mels + 1),
        "energi_mel_manual": mel_E,
        "energi_mel_librosa": S[:, 0],
        "dB_frame1": S_db[:, 0]
    }).to_excel(
        w,
        sheet_name="mel_db",
        index=False
    )

    # Perbandingan MFCC.
    pd.DataFrame({
        "koef": np.arange(1, n_mfcc + 1),
        "mfcc_librosa": mfcc_librosa_frame1,
        "mfcc_dct_manual": mfcc_manual
    }).to_excel(
        w,
        sheet_name="mfcc_frame1",
        index=False
    )

    # MFCC semua frame.
    pd.DataFrame(
        mfcc_all.T,
        columns=[
            f"MFCC_{i}"
            for i in range(1, n_mfcc + 1)
        ]
    ).to_excel(
        w,
        sheet_name="mfcc_semua_frame",
        index=False
    )


# ==================================================
# 15. RINGKASAN
# ==================================================

print("\n=== RINGKASAN ===")
print("Total sampel setelah trim:", len(y))
print("Jumlah frame MFCC:", mfcc_all.shape[1])
print("Jumlah koefisien MFCC:", mfcc_all.shape[0])
print("File Excel tersimpan:", OUT)
