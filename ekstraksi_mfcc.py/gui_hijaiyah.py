import os, tkinter as tk
from tkinter import filedialog, messagebox
import numpy as np, pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from ekstraksi_mfcc import ekstraksi_mfcc

BASE = r"C:\Users\ASUS\pepol"
df_tr = pd.read_csv(os.path.join(BASE, "dataset_mfcc_latih.csv"), sep=";", decimal=",")
df_te = pd.read_csv(os.path.join(BASE, "dataset_mfcc_uji.csv"), sep=";", decimal=",")
X_tr, y_tr = df_tr.drop(columns=["label"]).values, df_tr["label"].values
X_te, y_te = df_te.drop(columns=["label"]).values, df_te["label"].values

scaler = StandardScaler()
Z_tr, Z_te = scaler.fit_transform(X_tr), scaler.transform(X_te)
model = SVC(kernel="rbf", C=1.0, gamma="scale", decision_function_shape="ovo", probability=True, random_state=42).fit(Z_tr, y_tr)
kelas = sorted(np.unique(y_te))
y_pred_awal = model.predict(Z_te)


def hitung_evaluasi(y_asli, y_pred):
    c = confusion_matrix(y_asli, y_pred, labels=kelas)
    acc = accuracy_score(y_asli, y_pred)
    mt = []
    for i, k in enumerate(kelas):
        tp, fp = int(c[i, i]), int(c[:, i].sum() - c[i, i])
        fn = int(c[i, :].sum() - c[i, i])
        tn = int(c.sum() - (tp + fp + fn))
        p, r = (tp / (tp + fp) if tp + fp else 0), (tp / (tp + fn) if tp + fn else 0)
        s = tn / (tn + fp) if tn + fp else 0
        mt.append((k, tp, fp, fn, tn, p, r, s, 2 * p * r / (p + r) if p + r else 0))
    return c, acc, mt


class AplikasiHijaiyahGUI:
    def __init__(self, root):
        self.root, self.audio = root, None
        self.y_asli_list, self.y_pred_list = list(y_te), list(y_pred_awal)
        self.cm, self.akurasi, self.metrik = hitung_evaluasi(self.y_asli_list, self.y_pred_list)

        root.title("Klasifikasi Huruf Hijaiyah (MFCC & SVM)")
        root.geometry("840x640"); root.configure(bg="#f4f7fb")

        hdr = tk.Frame(root, bg="#1f4e78", pady=10); hdr.pack(fill="x")
        tk.Label(hdr, text="KLASIFIKASI HURUF HIJAIYAH (SAA, STA, SYA)", font=("Segoe UI", 13, "bold"), fg="white", bg="#1f4e78").pack()
        tk.Label(hdr, text="78 Fitur MFCC • Z-Score • SVM RBF (One-vs-One)", font=("Segoe UI", 9, "italic"), fg="#ffd966", bg="#1f4e78").pack()

        cv = tk.Canvas(root, bg="#f4f7fb", highlightthickness=0); sb = tk.Scrollbar(root, command=cv.yview)
        body = tk.Frame(cv, bg="#f4f7fb")
        body.bind("<Configure>", lambda e: cv.configure(scrollregion=cv.bbox("all")))
        wid = cv.create_window((0, 0), window=body, anchor="nw")
        cv.bind("<Configure>", lambda e: cv.itemconfig(wid, width=e.width))
        cv.configure(yscrollcommand=sb.set); cv.pack(side="left", fill="both", expand=True); sb.pack(side="right", fill="y")
        root.bind_all("<MouseWheel>", lambda e: cv.yview_scroll(int(-e.delta / 120), "units"))

        kartu = lambda t: (f := tk.LabelFrame(body, text=f" {t} ", font=("Segoe UI", 10, "bold"), fg="#1f4e78", bg="white", padx=12, pady=8, bd=1, relief="solid"), f.pack(fill="x", padx=14, pady=6))[0]

        c1 = kartu("1. Informasi Model & Evaluasi Dinamis")
        self.lbl_info = tk.Label(c1, font=("Segoe UI", 9), bg="white", anchor="w"); self.lbl_info.pack(fill="x")
        fm = tk.Frame(c1, bg="white"); fm.pack(fill="x", pady=6)
        self.lbl_metrik = []
        for nm in ["Akurasi", "Precision", "Recall", "Spesifisitas", "F1-Score"]:
            b = tk.Frame(fm, bg="#e8f5e9", bd=1, relief="solid", pady=4); b.pack(side="left", expand=True, fill="x", padx=3)
            tk.Label(b, text=nm, font=("Segoe UI", 8, "bold"), bg="#e8f5e9", fg="#1f4e78").pack()
            lv = tk.Label(b, text="100.00%", font=("Segoe UI", 11, "bold"), bg="#e8f5e9", fg="#006100"); lv.pack()
            self.lbl_metrik.append(lv)
        fa = tk.Frame(c1, bg="white"); fa.pack(fill="x")
        tk.Button(fa, text="Reset ke 30 Data Uji", font=("Segoe UI", 8, "bold"), bg="#e2e8f0", fg="#1e293b", relief="flat", padx=8, pady=4, command=self.reset_evaluasi).pack(side="left")
        tk.Button(fa, text="Lihat Confusion Matrix & TP/FP/FN/TN", font=("Segoe UI", 9, "bold"), bg="#2e75b6", fg="white", relief="flat", padx=10, pady=4, command=self.tampil_cm).pack(side="right")
        self.perbarui_metrik()

        c2 = kartu("2. Pengujian File Rekaman Suara")
        fb = tk.Frame(c2, bg="white"); fb.pack(fill="x")
        tk.Button(fb, text="📂 Pilih File Audio...", font=("Segoe UI", 9, "bold"), bg="#1f4e78", fg="white", relief="flat", padx=12, pady=5, command=self.pilih).pack(side="left")
        tk.Button(fb, text="▶ Putar", font=("Segoe UI", 9, "bold"), bg="#70ad47", fg="white", relief="flat", padx=10, pady=5, command=lambda: self.audio and os.path.exists(self.audio) and os.startfile(self.audio)).pack(side="left", padx=6)
        tk.Label(fb, text="Label Asli:", font=("Segoe UI", 8, "bold"), bg="white", fg="#555").pack(side="left", padx=(6, 2))
        self.var_label = tk.StringVar(value="Auto")
        tk.OptionMenu(fb, self.var_label, "Auto", "saa", "sta", "sya").pack(side="left")
        tk.Label(fb, text="Uji Cepat:", font=("Segoe UI", 9, "bold"), bg="white", fg="#555").pack(side="left", padx=(8, 4))
        sta_rel = r"sta\1.m4a" if os.path.exists(os.path.join(BASE, r"sta\1.m4a")) else r"tsa\1.m4a"
        for lbl, rel, k_asli in [("saa/2.1", r"saa\2.1.m4a", "saa"), ("sta/1", sta_rel, "sta"), ("sya/1 (1)", r"sya\1 (1).m4a", "sya")]:
            tk.Button(fb, text=lbl, font=("Segoe UI", 8, "bold"), bg="#d9e1f2", fg="#1f4e78", relief="flat", padx=8, pady=4, command=lambda p=os.path.join(BASE, rel), kl=k_asli: self.uji(p, kl)).pack(side="left", padx=2)
        self.lbl_file = tk.Label(c2, text="File: (belum dipilih)", font=("Segoe UI", 9, "italic"), bg="white", fg="#555", anchor="w"); self.lbl_file.pack(fill="x", pady=(6, 0))

        c3 = kartu("3. Hasil Klasifikasi & Rincian One-vs-One (OvO)")
        self.box = tk.Frame(c3, bg="#f2f6fb", bd=1, relief="solid", pady=8); self.box.pack(fill="x", pady=(0, 8))
        self.lbl_pred = tk.Label(self.box, text="—", font=("Segoe UI", 20, "bold"), bg="#f2f6fb", fg="#1f4e78"); self.lbl_pred.pack()
        self.lbl_vote = tk.Label(self.box, text="Pilih file audio untuk melihat skor 3 duel OvO & Voting.", font=("Segoe UI", 9), bg="#f2f6fb", fg="#444"); self.lbl_vote.pack()
        fd = tk.Frame(c3, bg="white"); fd.pack(fill="x", pady=(0, 6))
        for ci, h in enumerate(["Duel", "Pasangan (+1 vs -1)", "Skor f(Z)", "Pemenang (+1 Suara)"]):
            tk.Label(fd, text=h, font=("Segoe UI", 9, "bold"), bg="#1f4e78", fg="white", pady=4, bd=1, relief="solid").grid(row=0, column=ci, sticky="nsew"); fd.columnconfigure(ci, weight=1)
        self.duel = []
        for ri, (d, p) in enumerate([("Duel 1", "saa vs sta"), ("Duel 2", "saa vs sya"), ("Duel 3", "sta vs sya")], 1):
            tk.Label(fd, text=d, font=("Segoe UI", 9), bg="white", pady=4, bd=1, relief="solid").grid(row=ri, column=0, sticky="nsew")
            tk.Label(fd, text=p, font=("Segoe UI", 9), bg="white", pady=4, bd=1, relief="solid").grid(row=ri, column=1, sticky="nsew")
            ls = tk.Label(fd, text="-", font=("Consolas", 9, "bold"), bg="white", pady=4, bd=1, relief="solid")
            lw = tk.Label(fd, text="-", font=("Segoe UI", 9, "bold"), bg="white", fg="#006100", pady=4, bd=1, relief="solid")
            ls.grid(row=ri, column=2, sticky="nsew"); lw.grid(row=ri, column=3, sticky="nsew"); self.duel.append((ls, lw))
        self.lbl_fitur = tk.Label(c3, text="Cuplikan Fitur & Z-Score: -", font=("Consolas", 8), bg="#fff8e1", bd=1, relief="solid", padx=8, pady=5, justify="left", anchor="w"); self.lbl_fitur.pack(fill="x")

    def perbarui_metrik(self):
        self.cm, self.akurasi, self.metrik = hitung_evaluasi(self.y_asli_list, self.y_pred_list)
        sv = model.n_support_
        self.lbl_info.config(text=f"Latih: {len(y_tr)} | Uji: {len(self.y_asli_list)} | Fitur: {X_tr.shape[1]} | Gamma: {model._gamma:.6f} | SV: {len(model.support_)} (saa={sv[0]}, sta={sv[1]}, sya={sv[2]})")
        rata = lambda idx: np.mean([m[idx] for m in self.metrik]) * 100
        for lv, val in zip(self.lbl_metrik, [self.akurasi * 100, rata(5), rata(6), rata(7), rata(8)]):
            lv.config(text=f"{val:.2f}%", fg="#006100" if val >= 99.99 else "#c55a11")

    def reset_evaluasi(self):
        self.y_asli_list, self.y_pred_list = list(y_te), list(y_pred_awal)
        self.perbarui_metrik()

    def deteksi_label(self, path):
        pilihan = self.var_label.get()
        if pilihan in ("saa", "sta", "sya"):
            return pilihan
        low = path.lower().replace("\\", "/")
        for k, pat in [("saa", "/saa/"), ("sta", "/sta/"), ("sta", "/tsa/"), ("sya", "/sya/")]:
            if pat in low:
                return k
        return None

    def pilih(self):
        p = filedialog.askopenfilename(title="Pilih File Audio", initialdir=BASE, filetypes=[("Audio", "*.m4a *.wav *.mp3 *.flac *.aac *.ogg")])
        p and self.uji(p)

    def uji(self, path, label_asli=None):
        if not os.path.exists(path): return messagebox.showerror("Error", f"File tidak ditemukan:\n{path}")
        self.audio = path
        asli = label_asli or self.deteksi_label(path)
        try:
            f78 = ekstraksi_mfcc(path); fz = scaler.transform(f78.reshape(1, -1))
            pred, sc = model.predict(fz)[0], model.decision_function(fz)[0]
            conf = float(model.predict_proba(fz).max() * 100)
            win = ["saa" if sc[0] > 0 else "sta", "saa" if sc[1] > 0 else "sya", "sta" if sc[2] > 0 else "sya"]
            if asli in ("saa", "sta", "sya"):
                self.y_asli_list.append(asli); self.y_pred_list.append(pred)
                self.perbarui_metrik()
            status_lbl = f" (Asli: {asli})" if asli else " (Tanpa label asli — ubah 'Label Asli' jika ingin hitung akurasi)"
            self.lbl_file.config(text=f"File: {os.path.relpath(path, BASE) if path.startswith(BASE) else path}{status_lbl}", fg="#006100")
            warna = "#006100" if conf >= 80 else "#c55a11"
            self.box.config(bg="#e8f5e9" if conf >= 80 else "#fff8e1")
            self.lbl_pred.config(text=f"HURUF '{pred.upper()}' ({conf:.1f}%)", bg=self.box["bg"], fg=warna)
            self.lbl_vote.config(text=f"Keyakinan Model: {conf:.2f}%  |  Voting → saa: {win.count('saa')} | sta: {win.count('sta')} | sya: {win.count('sya')}", bg=self.box["bg"], fg="#1f4e78", font=("Segoe UI", 9, "bold"))
            for i in range(3):
                self.duel[i][0].config(text=f"{sc[i]:+.6f} ({'> 0' if sc[i] > 0 else '< 0'})")
                self.duel[i][1].config(text=f"'{win[i]}' (+1)")
            self.lbl_fitur.config(text=f"mfcc_mean_1: {f78[0]:+.4f} -> Z={fz[0,0]:+.4f}  |  mfcc_mean_2: {f78[1]:+.4f} -> Z={fz[0,1]:+.4f}\nmfcc_std_1 : {f78[13]:+.4f} -> Z={fz[0,13]:+.4f}  |  delta_mean_1: {f78[26]:+.4f} -> Z={fz[0,26]:+.4f}")
        except Exception as e: messagebox.showerror("Error", str(e))

    def tampil_cm(self):
        w = tk.Toplevel(self.root); w.title(f"Confusion Matrix & 5 Metrik ({len(self.y_asli_list)} Data Uji)"); w.geometry("640x320"); w.configure(bg="white")
        tk.Label(w, text=f"CONFUSION MATRIX (3x3) & 5 METRIK ({len(self.y_asli_list)} DATA UJI)", font=("Segoe UI", 10, "bold"), bg="#1f4e78", fg="white", pady=8).pack(fill="x")
        f1 = tk.Frame(w, bg="white", padx=12, pady=8); f1.pack(fill="x")
        for ci, h in enumerate(["Asli \\ Pred"] + [f"Pred '{k}'" for k in kelas]):
            tk.Label(f1, text=h, font=("Segoe UI", 9, "bold"), bg="#1f4e78", fg="white", pady=4, bd=1, relief="solid").grid(row=0, column=ci, sticky="nsew"); f1.columnconfigure(ci, weight=1)
        for ri, k in enumerate(kelas):
            tk.Label(f1, text=f"Asli '{k}'", font=("Segoe UI", 9, "bold"), bg="#d9e1f2", pady=4, bd=1, relief="solid").grid(row=ri + 1, column=0, sticky="nsew")
            for ci in range(3):
                tk.Label(f1, text=str(int(self.cm[ri, ci])), font=("Segoe UI", 9, "bold"), bg="#c6efce" if ri == ci else "white", pady=4, bd=1, relief="solid").grid(row=ri + 1, column=ci + 1, sticky="nsew")
        f2 = tk.Frame(w, bg="white", padx=12, pady=4); f2.pack(fill="x")
        for ci, h in enumerate(["Kelas", "TP", "FP", "FN", "TN", "Precision", "Recall", "Spesifisitas", "F1-Score"]):
            tk.Label(f2, text=h, font=("Segoe UI", 8, "bold"), bg="#1f4e78", fg="white", pady=4, bd=1, relief="solid").grid(row=0, column=ci, sticky="nsew"); f2.columnconfigure(ci, weight=1)
        for ri, (k, tp, fp, fn, tn, p, r, s, f1s) in enumerate(self.metrik, 1):
            for ci, v in enumerate([f"'{k}'", tp, fp, fn, tn, f"{p*100:.1f}%", f"{r*100:.1f}%", f"{s*100:.1f}%", f"{f1s*100:.1f}%"]):
                tk.Label(f2, text=str(v), font=("Segoe UI", 8), bg="white", pady=3, bd=1, relief="solid").grid(row=ri, column=ci, sticky="nsew")


if __name__ == "__main__":
    root = tk.Tk(); AplikasiHijaiyahGUI(root); root.mainloop()
