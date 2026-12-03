import os, json, tempfile, webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlparse, parse_qs, unquote
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, confusion_matrix
from ekstraksi_mfcc import ekstraksi_mfcc

BASE = r"C:\Users\ASUS\pepol"
PORT = 8000
CONTOH = {
    "saa": os.path.join(BASE, "saa", "2.1.m4a"),
    "sta": os.path.join(BASE, "sta", "1.m4a"),
    "sya": os.path.join(BASE, "sya", "1 (1).m4a"),
}

df_tr = pd.read_csv(os.path.join(BASE, "dataset_mfcc_latih.csv"), sep=";", decimal=",")
df_te = pd.read_csv(os.path.join(BASE, "dataset_mfcc_uji.csv"), sep=";", decimal=",")
X_tr, y_tr = df_tr.drop(columns=["label"]).values, df_tr["label"].values
X_te, y_te = df_te.drop(columns=["label"]).values, df_te["label"].values

scaler = StandardScaler()
Z_tr, Z_te = scaler.fit_transform(X_tr), scaler.transform(X_te)
svm = SVC(kernel="rbf", C=1.0, gamma="scale", decision_function_shape="ovo", random_state=42).fit(Z_tr, y_tr)

y_pred = svm.predict(Z_te)
kelas = sorted(np.unique(y_te))
cm = confusion_matrix(y_te, y_pred, labels=kelas)
akurasi = accuracy_score(y_te, y_pred)

metrik = []
for i, k in enumerate(kelas):
    tp, fp = int(cm[i, i]), int(cm[:, i].sum() - cm[i, i])
    fn = int(cm[i, :].sum() - cm[i, i])
    tn = int(cm.sum() - (tp + fp + fn))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    s = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    metrik.append({"k": k, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "p": p, "r": r, "s": s, "f1": f1})

INFO = {
    "latih": len(y_tr), "uji": len(y_te), "fitur": X_tr.shape[1],
    "gamma": float(svm._gamma), "sv": len(svm.support_), "sv_k": svm.n_support_.tolist(),
    "akurasi": float(akurasi),
    "precision": float(np.mean([m["p"] for m in metrik])),
    "recall": float(np.mean([m["r"] for m in metrik])),
    "spesifisitas": float(np.mean([m["s"] for m in metrik])),
    "f1": float(np.mean([m["f1"] for m in metrik])),
    "kelas": kelas, "cm": cm.tolist(), "metrik": metrik,
}

def prediksi_audio(path):
    x = ekstraksi_mfcc(path)
    z = scaler.transform(x.reshape(1, -1))
    pred = str(svm.predict(z)[0])
    sc = svm.decision_function(z)[0]
    w = ["saa" if sc[0] > 0 else "sta", "saa" if sc[1] > 0 else "sya", "sta" if sc[2] > 0 else "sya"]
    return {
        "prediksi": pred,
        "voting": {k: w.count(k) for k in ["saa", "sta", "sya"]},
        "duel": [
            {"d": "Duel 1", "pas": "saa vs sta", "s": float(sc[0]), "w": w[0]},
            {"d": "Duel 2", "pas": "saa vs sya", "s": float(sc[1]), "w": w[1]},
            {"d": "Duel 3", "pas": "sta vs sya", "s": float(sc[2]), "w": w[2]},
        ],
        "fitur": [
            {"n": "mfcc_mean_1", "x": float(x[0]), "z": float(z[0, 0])},
            {"n": "mfcc_mean_2", "x": float(x[1]), "z": float(z[0, 1])},
            {"n": "mfcc_std_1", "x": float(x[13]), "z": float(z[0, 13])},
            {"n": "delta_mean_1", "x": float(x[26]), "z": float(z[0, 26])},
        ],
    }

HTML = """<!DOCTYPE html><html lang="id"><head><meta charset="UTF-8">
<title>Klasifikasi Hijaiyah - MFCC & SVM</title>
<style>
  body{margin:0;font-family:"Segoe UI",Arial,sans-serif;background:#eef3f9;color:#1d2733}
  header{background:#1f4e78;color:#fff;padding:16px;text-align:center}
  header h1{margin:0;font-size:20px} header p{margin:4px 0 0;color:#ffd966;font-size:12px;font-style:italic}
  main{max-width:920px;margin:16px auto;padding:0 14px 30px}
  .card{background:#fff;border-radius:8px;padding:14px 16px;margin-bottom:14px;box-shadow:0 2px 6px rgba(0,0,0,.08)}
  h2{margin:0 0 10px;font-size:15px;color:#1f4e78;border-bottom:1px solid #d9e1f2;padding-bottom:6px}
  .grid{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:10px}
  .grid div{background:#e8f5e9;border:1px solid #b7dfb9;border-radius:6px;text-align:center;padding:8px 4px}
  .grid span{display:block;font-size:11px;color:#1f4e78;font-weight:600} .grid b{font-size:18px;color:#006100}
  table{width:100%;border-collapse:collapse;font-size:12.5px;margin-top:8px}
  th{background:#1f4e78;color:#fff;padding:6px} td{border:1px solid #d0dcea;padding:6px;text-align:center}
  td.diag{background:#c6efce;color:#006100;font-weight:700}
  .row{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
  button,.btn{border:0;border-radius:6px;padding:8px 14px;font-size:13px;font-weight:600;cursor:pointer;background:#d9e1f2;color:#1f4e78}
  .btn{background:#1f4e78;color:#fff} .btn input{display:none}
  #hasil{text-align:center;background:#f2f6fb;border-radius:8px;padding:12px;margin-bottom:8px}
  #huruf{font-size:32px;font-weight:800;color:#1f4e78;margin:4px 0}
  audio{width:100%;margin-top:8px;display:none}
</style></head><body>
<header><h1>KLASIFIKASI HURUF HIJAIYAH (SAA, STA, SYA)</h1><p>78 Fitur MFCC &bull; Z-Score &bull; SVM RBF (One-vs-One)</p></header>
<main>
  <div class="card"><h2>1. Informasi Model &amp; Evaluasi (30 Data Uji)</h2><div id="info" style="font-size:13px">Memuat...</div><div class="grid" id="metrik"></div></div>
  <div class="card"><h2>2. Pengujian Audio</h2>
    <div class="row"><label class="btn">&#128194; Pilih Audio<input type="file" id="f" accept=".m4a,.wav,.mp3,.flac,.aac,.ogg"></label>
      <b>Uji Cepat:</b><button onclick="uji('saa')">saa/2.1</button><button onclick="uji('sta')">sta/1</button><button onclick="uji('sya')">sya/1 (1)</button></div>
    <div id="fn" style="margin-top:8px;font-size:12.5px;color:#555">Belum ada file dipilih.</div><audio id="aud" controls></audio>
  </div>
  <div class="card"><h2>3. Hasil Klasifikasi &amp; Duel OvO</h2>
    <div id="hasil"><div id="huruf">&mdash;</div><div id="vot" style="font-size:13px">Pilih file audio untuk melihat hasil.</div></div>
    <table><thead><tr><th>Duel</th><th>Pasangan (+1 vs -1)</th><th>Skor f(Z)</th><th>Pemenang</th></tr></thead><tbody id="duel"></tbody></table>
    <table><thead><tr><th>Fitur</th><th>Nilai (X)</th><th>Z-Score (Z)</th></tr></thead><tbody id="fitur"></tbody></table>
  </div>
  <div class="card"><h2>4. Confusion Matrix &amp; TP/FP/FN/TN</h2><table id="cm"></table><table id="mt"></table></div>
</main>
<script>
const pct=v=>(v*100).toFixed(2)+"%";
fetch("/info").then(r=>r.json()).then(d=>{
  info.innerHTML=`Latih: <b>${d.latih}</b> | Uji: <b>${d.uji}</b> | Fitur: <b>${d.fitur}</b> | Gamma: <b>${d.gamma.toFixed(6)}</b> | SV: <b>${d.sv}</b> (${d.sv_k.join("/")})`;
  metrik.innerHTML=[["Akurasi",d.akurasi],["Precision",d.precision],["Recall",d.recall],["Spesifisitas",d.spesifisitas],["F1-Score",d.f1]]
    .map(([n,v])=>`<div><span>${n}</span><b>${pct(v)}</b></div>`).join("");
  cm.innerHTML="<tr><th>Asli\\Pred</th>"+d.kelas.map(k=>`<th>'${k}'</th>`).join("")+"</tr>"+
    d.cm.map((b,i)=>`<tr><td><b>'${d.kelas[i]}'</b></td>`+b.map((v,j)=>`<td class="${i==j?"diag":""}">${v}</td>`).join("")+"</tr>").join("");
  mt.innerHTML="<tr><th>Kelas</th><th>TP</th><th>FP</th><th>FN</th><th>TN</th><th>Prec</th><th>Rec</th><th>Spesif</th><th>F1</th></tr>"+
    d.metrik.map(m=>`<tr><td><b>'${m.k}'</b></td><td>${m.tp}</td><td>${m.fp}</td><td>${m.fn}</td><td>${m.tn}</td><td>${pct(m.p)}</td><td>${pct(m.r)}</td><td>${pct(m.s)}</td><td>${pct(m.f1)}</td></tr>`).join("");
});
function tampil(d){
  huruf.textContent=`HURUF '${d.prediksi.toUpperCase()}'`;
  vot.textContent=`Voting: saa=${d.voting.saa} | sta=${d.voting.sta} | sya=${d.voting.sya}`;
  duel.innerHTML=d.duel.map(x=>`<tr><td>${x.d}</td><td>${x.pas}</td><td>${x.s>=0?"+":""}${x.s.toFixed(6)}</td><td><b>'${x.w}' (+1)</b></td></tr>`).join("");
  fitur.innerHTML=d.fitur.map(x=>`<tr><td>${x.n}</td><td>${x.x.toFixed(4)}</td><td>${x.z>=0?"+":""}${x.z.toFixed(4)}</td></tr>`).join("");
}
async function uji(k){
  fn.textContent="Memproses contoh "+k+"..."; aud.src="/audio?k="+k; aud.style.display="block";
  const d=await (await fetch("/contoh?k="+k)).json(); fn.textContent="Contoh: "+k; tampil(d);
}
f.onchange=async e=>{
  const file=e.target.files[0]; if(!file) return;
  fn.textContent="Memproses "+file.name+"..."; aud.src=URL.createObjectURL(file); aud.style.display="block";
  const r=await fetch("/prediksi",{method:"POST",headers:{"X-Nama-File":encodeURIComponent(file.name)},body:await file.arrayBuffer()});
  fn.textContent="File: "+file.name; tampil(await r.json());
};
</script></body></html>"""

class Penangan(BaseHTTPRequestHandler):
    def kirim(self, code, ctype, data):
        self.send_response(code); self.send_header("Content-Type", ctype); self.send_header("Content-Length", str(len(data))); self.end_headers(); self.wfile.write(data)
    def do_GET(self):
        u, q = urlparse(self.path), parse_qs(urlparse(self.path).query)
        if u.path == "/": self.kirim(200, "text/html; charset=utf-8", HTML.encode())
        elif u.path == "/info": self.kirim(200, "application/json", json.dumps(INFO).encode())
        elif u.path in ("/contoh", "/audio"):
            p = CONTOH.get(q.get("k", [""])[0])
            if not p or not os.path.exists(p): return self.send_error(404)
            if u.path == "/audio": self.kirim(200, "audio/mp4", open(p, "rb").read())
            else: self.kirim(200, "application/json", json.dumps(prediksi_audio(p)).encode())
        else: self.send_error(404)
    def do_POST(self):
        if urlparse(self.path).path != "/prediksi": return self.send_error(404)
        ext = os.path.splitext(unquote(self.headers.get("X-Nama-File", "a.m4a")))[1] or ".m4a"
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as t:
            t.write(self.rfile.read(int(self.headers.get("Content-Length", 0)))); tmp = t.name
        try: self.kirim(200, "application/json", json.dumps(prediksi_audio(tmp)).encode())
        finally: os.path.exists(tmp) and os.remove(tmp)
    def log_message(self, *a): pass

if __name__ == "__main__":
    print(f"Web aktif di http://localhost:{PORT} | Akurasi: {akurasi*100:.2f}% | SV: {len(svm.support_)}")
    webbrowser.open(f"http://localhost:{PORT}")
    HTTPServer(("localhost", PORT), Penangan).serve_forever()
