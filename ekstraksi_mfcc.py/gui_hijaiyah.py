import os
import tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from ekstraksi_mfcc import ekstraksi_mfcc

BASE_PATH = r"C:\Users\ASUS\pepol"
FILE_LATIH = os.path.join(BASE_PATH, "dataset_mfcc_latih.csv")
FILE_UJI = os.path.join(BASE_PATH, "dataset_mfcc_uji.csv")


class AplikasiHijaiyahGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("Klasifikasi Huruf Hijaiyah (MFCC & SVM)")
        self.root.geometry("820x620")
        self.root.configure(bg="#f4f7fb")
        self.audio_terpilih = None

        if self.siapkan_model():
            self.buat_tampilan()

    def siapkan_model(self):
        if not (os.path.exists(FILE_LATIH) and os.path.exists(FILE_UJI)):
            messagebox.showerror("Error", "Dataset latih/uji CSV belum ada. Jalankan ekstraksi_mfcc.py dulu.")
            self.root.destroy()
            return False

        df_tr = pd.read_csv(FILE_LATIH, sep=";", decimal=",")
        df_te = pd.read_csv(FILE_UJI, sep=";", decimal=",")
        X_tr, y_tr = df_tr.drop(columns=["label"]).values, df_tr["label"].values
        X_te, self.y_uji = df_te.drop(columns=["label"]).values, df_te["label"].values

        self.scaler = StandardScaler()
        X_tr_s = self.scaler.fit_transform(X_tr)
        X_te_s = self.scaler.transform(X_te)

        self.model = SVC(kernel="rbf", C=1.0, gamma="scale", decision_function_shape="ovo", random_state=42)
        self.model.fit(X_tr_s, y_tr)

        y_pred = self.model.predict(X_te_s)
        self.kelas = sorted(np.unique(self.y_uji))
        self.cm = confusion_matrix(self.y_uji, y_pred, labels=self.kelas)
        self.akurasi = accuracy_score(self.y_uji, y_pred)

        self.metrik = []
        for i, k in enumerate(self.kelas):
            tp = int(self.cm[i, i])
            fp = int(self.cm[:, i].sum() - tp)
            fn = int(self.cm[i, :].sum() - tp)
            tn = int(self.cm.sum() - (tp + fp + fn))
            p = tp / (tp + fp) if (tp + fp) else 0
            r = tp / (tp + fn) if (tp + fn) else 0
            s = tn / (tn + fp) if (tn + fp) else 0
            f1 = 2 * p * r / (p + r) if (p + r) else 0
            self.metrik.append((k, tp, fp, fn, tn, p, r, s, f1))
        self.n_latih, self.n_fitur = len(y_tr), X_tr.shape[1]
        return True

    def buat_tampilan(self):
        # Header
        hdr = tk.Frame(self.root, bg="#1f4e78", pady=10)
        hdr.pack(fill="x")
        tk.Label(hdr, text="KLASIFIKASI HURUF HIJAIYAH (SAA, STA, SYA)", font=("Segoe UI", 13, "bold"), fg="white", bg="#1f4e78").pack()
        tk.Label(hdr, text="78 Fitur MFCC • Z-Score • SVM RBF (One-vs-One)", font=("Segoe UI", 9, "italic"), fg="#ffd966", bg="#1f4e78").pack()

        # Area Scrollable agar tidak terpotong di layar kecil
        canvas = tk.Canvas(self.root, bg="#f4f7fb", highlightthickness=0)
        sb = tk.Scrollbar(self.root, orient="vertical", command=canvas.yview)
        body = tk.Frame(canvas, bg="#f4f7fb")
        body.bind("<Configure>", lambda e: canvas.configure(scrollregion=canvas.bbox("all")))
        win_id = canvas.create_window((0, 0), window=body, anchor="nw")
        canvas.bind("<Configure>", lambda e: canvas.itemconfig(win_id, width=e.width))
        canvas.configure(yscrollcommand=sb.set)
        canvas.pack(side="left", fill="both", expand=True)
        sb.pack(side="right", fill="y")
        self.root.bind_all("<MouseWheel>", lambda e: canvas.yview_scroll(int(-e.delta / 120), "units"))

        def kartu(judul):
            f = tk.LabelFrame(body, text=f" {judul} ", font=("Segoe UI", 10, "bold"), fg="#1f4e78", bg="white", padx=12, pady=8, bd=1, relief="solid")
            f.pack(fill="x", padx=14, pady=6)
            return f

        # 1. Info Model & 5 Metrik
        c1 = kartu("1. Informasi Model & Evaluasi (30 Data Uji)")
        sv = self.model.n_support_
        tk.Label(c1, text=f"Latih: {self.n_latih} | Uji: {len(self.y_uji)} | Fitur: {self.n_fitur} | Gamma: {self.model._gamma:.6f} | Support Vectors: {len(self.model.support_)} (saa={sv[0]}, sta={sv[1]}, sya={sv[2]})",
                 font=("Segoe UI", 9), bg="white", anchor="w").pack(fill="x")

        fm = tk.Frame(c1, bg="white")
        fm.pack(fill="x", pady=6)
        rata = lambda idx: np.mean([m[idx] for m in self.metrik]) * 100
        for nama, val in [("Akurasi", self.akurasi * 100), ("Precision", rata(5)), ("Recall", rata(6)), ("Spesifisitas", rata(7)), ("F1-Score", rata(8))]:
            b = tk.Frame(fm, bg="#e8f5e9", bd=1, relief="solid", pady=4)
            b.pack(side="left", expand=True, fill="x", padx=3)
            tk.Label(b, text=nama, font=("Segoe UI", 8, "bold"), bg="#e8f5e9", fg="#1f4e78").pack()
            tk.Label(b, text=f"{val:.2f}%", font=("Segoe UI", 11, "bold"), bg="#e8f5e9", fg="#006100").pack()

        tk.Button(c1, text="Lihat Confusion Matrix & TP/FP/FN/TN", font=("Segoe UI", 9, "bold"), bg="#2e75b6", fg="white", relief="flat", padx=10, pady=4,
                  command=self.tampilkan_confusion_matrix).pack(anchor="e")

        # 2. Pilih File Audio
        c2 = kartu("2. Pengujian File Rekaman Suara")
        fb = tk.Frame(c2, bg="white")
        fb.pack(fill="x")
        tk.Button(fb, text="📂 Pilih File Audio...", font=("Segoe UI", 9, "bold"), bg="#1f4e78", fg="white", relief="flat", padx=12, pady=5, command=self.pilih_file).pack(side="left")
        tk.Button(fb, text="▶ Putar", font=("Segoe UI", 9, "bold"), bg="#70ad47", fg="white", relief="flat", padx=10, pady=5, command=self.putar_audio).pack(side="left", padx=6)
        tk.Label(fb, text="Uji Cepat:", font=("Segoe UI", 9, "bold"), bg="white", fg="#555").pack(side="left", padx=(10, 4))
        for lbl, rel in [("saa/2.1", r"saa\2.1.m4a"), ("sta/1", r"sta\1.m4a"), ("sya/1 (1)", r"sya\1 (1).m4a")]:
            tk.Button(fb, text=lbl, font=("Segoe UI", 8, "bold"), bg="#d9e1f2", fg="#1f4e78", relief="flat", padx=8, pady=4,
                      command=lambda p=os.path.join(BASE_PATH, rel): self.uji_file(p)).pack(side="left", padx=2)
        self.lbl_file = tk.Label(c2, text="File: (belum dipilih)", font=("Segoe UI", 9, "italic"), bg="white", fg="#555", anchor="w")
        self.lbl_file.pack(fill="x", pady=(6, 0))

        # 3. Hasil & Rincian One-vs-One
        c3 = kartu("3. Hasil Klasifikasi & Rincian One-vs-One (OvO)")
        self.box = tk.Frame(c3, bg="#f2f6fb", bd=1, relief="solid", pady=8)
        self.box.pack(fill="x", pady=(0, 8))
        self.lbl_pred = tk.Label(self.box, text="—", font=("Segoe UI", 20, "bold"), bg="#f2f6fb", fg="#1f4e78")
        self.lbl_pred.pack()
        self.lbl_vote = tk.Label(self.box, text="Pilih file audio untuk melihat skor 3 duel OvO & Voting.", font=("Segoe UI", 9), bg="#f2f6fb", fg="#444")
        self.lbl_vote.pack()

        fd = tk.Frame(c3, bg="white")
        fd.pack(fill="x", pady=(0, 6))
        for ci, h in enumerate(["Duel", "Pasangan (+1 vs -1)", "Skor f(Z)", "Pemenang (+1 Suara)"]):
            tk.Label(fd, text=h, font=("Segoe UI", 9, "bold"), bg="#1f4e78", fg="white", pady=4, bd=1, relief="solid").grid(row=0, column=ci, sticky="nsew")
            fd.columnconfigure(ci, weight=1)

        self.duel_lbl = []
        for ri, (d, p) in enumerate([("Duel 1", "saa vs sta"), ("Duel 2", "saa vs sya"), ("Duel 3", "sta vs sya")], 1):
            tk.Label(fd, text=d, font=("Segoe UI", 9), bg="white", pady=4, bd=1, relief="solid").grid(row=ri, column=0, sticky="nsew")
            tk.Label(fd, text=p, font=("Segoe UI", 9), bg="white", pady=4, bd=1, relief="solid").grid(row=ri, column=1, sticky="nsew")
            ls = tk.Label(fd, text="-", font=("Consolas", 9, "bold"), bg="white", pady=4, bd=1, relief="solid")
            lw = tk.Label(fd, text="-", font=("Segoe UI", 9, "bold"), bg="white", fg="#006100", pady=4, bd=1, relief="solid")
            ls.grid(row=ri, column=2, sticky="nsew"); lw.grid(row=ri, column=3, sticky="nsew")
            self.duel_lbl.append((ls, lw))

        self.lbl_fitur = tk.Label(c3, text="Cuplikan Fitur & Z-Score: -", font=("Consolas", 8), bg="#fff8e1", bd=1, relief="solid", padx=8, pady=5, justify="left", anchor="w")
        self.lbl_fitur.pack(fill="x")

    def pilih_file(self):
        p = filedialog.askopenfilename(title="Pilih File Audio", initialdir=BASE_PATH, filetypes=[("Audio", "*.m4a *.wav *.mp3 *.flac *.aac *.ogg")])
        if p:
            self.uji_file(p)

    def putar_audio(self):
        if self.audio_terpilih and os.path.exists(self.audio_terpilih):
            os.startfile(self.audio_terpilih)

    def uji_file(self, path_audio):
        if not os.path.exists(path_audio):
            return messagebox.showerror("Error", f"File tidak ditemukan:\n{path_audio}")
        self.audio_terpilih = path_audio
        nama = os.path.relpath(path_audio, BASE_PATH) if path_audio.startswith(BASE_PATH) else path_audio
        try:
            f78 = ekstraksi_mfcc(path_audio)
            fz = self.scaler.transform(f78.reshape(1, -1))
            pred = self.model.predict(fz)[0]
            skor = self.model.decision_function(fz)[0]
            win = ["saa" if skor[0] > 0 else "sta", "saa" if skor[1] > 0 else "sya", "sta" if skor[2] > 0 else "sya"]

            self.lbl_file.config(text=f"File: {nama}", fg="#006100")
            self.box.config(bg="#e8f5e9"); self.lbl_pred.config(text=f"HURUF '{pred.upper()}'", bg="#e8f5e9", fg="#006100")
            self.lbl_vote.config(text=f"Voting → saa: {win.count('saa')} | sta: {win.count('sta')} | sya: {win.count('sya')}", bg="#e8f5e9", fg="#1f4e78", font=("Segoe UI", 9, "bold"))
            for i in range(3):
                self.duel_lbl[i][0].config(text=f"{skor[i]:+.6f} ({'> 0' if skor[i] > 0 else '< 0'})")
                self.duel_lbl[i][1].config(text=f"'{win[i]}' (+1)")
            self.lbl_fitur.config(text=f"mfcc_mean_1: {f78[0]:+.4f} -> Z={fz[0,0]:+.4f}  |  mfcc_mean_2: {f78[1]:+.4f} -> Z={fz[0,1]:+.4f}\nmfcc_std_1 : {f78[13]:+.4f} -> Z={fz[0,13]:+.4f}  |  delta_mean_1: {f78[26]:+.4f} -> Z={fz[0,26]:+.4f}")
        except Exception as e:
            messagebox.showerror("Error", str(e))

    def tampilkan_confusion_matrix(self):
        w = tk.Toplevel(self.root)
        w.title("Confusion Matrix & 5 Metrik (30 Data Uji)")
        w.geometry("640x330")
        w.configure(bg="white")
        tk.Label(w, text="CONFUSION MATRIX (3x3) & 5 METRIK EVALUASI", font=("Segoe UI", 10, "bold"), bg="#1f4e78", fg="white", pady=8).pack(fill="x")

        f1 = tk.Frame(w, bg="white", padx=12, pady=8); f1.pack(fill="x")
        for ci, h in enumerate(["Asli \\ Pred"] + [f"Pred '{k}'" for k in self.kelas]):
            tk.Label(f1, text=h, font=("Segoe UI", 9, "bold"), bg="#1f4e78", fg="white", pady=4, bd=1, relief="solid").grid(row=0, column=ci, sticky="nsew")
            f1.columnconfigure(ci, weight=1)
        for ri, k in enumerate(self.kelas):
            tk.Label(f1, text=f"Asli '{k}'", font=("Segoe UI", 9, "bold"), bg="#d9e1f2", pady=4, bd=1, relief="solid").grid(row=ri + 1, column=0, sticky="nsew")
            for ci in range(3):
                tk.Label(f1, text=str(int(self.cm[ri, ci])), font=("Segoe UI", 9, "bold"), bg="#c6efce" if ri == ci else "white", pady=4, bd=1, relief="solid").grid(row=ri + 1, column=ci + 1, sticky="nsew")

        f2 = tk.Frame(w, bg="white", padx=12, pady=4); f2.pack(fill="x")
        for ci, h in enumerate(["Kelas", "TP", "FP", "FN", "TN", "Precision", "Recall", "Spesifisitas", "F1-Score"]):
            tk.Label(f2, text=h, font=("Segoe UI", 8, "bold"), bg="#1f4e78", fg="white", pady=4, bd=1, relief="solid").grid(row=0, column=ci, sticky="nsew")
            f2.columnconfigure(ci, weight=1)
        for ri, (k, tp, fp, fn, tn, p, r, s, f1s) in enumerate(self.metrik, 1):
            for ci, v in enumerate([f"'{k}'", tp, fp, fn, tn, f"{p*100:.1f}%", f"{r*100:.1f}%", f"{s*100:.1f}%", f"{f1s*100:.1f}%"]):
                tk.Label(f2, text=str(v), font=("Segoe UI", 8), bg="white", pady=3, bd=1, relief="solid").grid(row=ri, column=ci, sticky="nsew")


if __name__ == "__main__":
    root = tk.Tk()
    AplikasiHijaiyahGUI(root)
    root.mainloop()
