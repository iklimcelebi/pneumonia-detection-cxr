"""
Sunum sunucusu (İklim)

Sunum sayfasını (index.html) açar ve canlı demo için modeli BU BİLGİSAYARDA çalıştırır.
İnternet, Colab veya Gradio linki gerekmez.

Çalıştırma:  sunum\\baslat.bat  (çift tıkla)
       ya da: .venv\\Scripts\\python sunum\\server.py
Sonra tarayıcıda http://localhost:8000 açılır.

Gerekenler:
- sunum/modeller/  -> Drive'daki pneumonia/models/ klasöründen indirilen .pth dosyaları
                      (en az resnet50.pth; diğerleri varsa demoda seçilebilir)
- sunum/ornekler/  -> demoda tıklanarak denenecek birkaç röntgen (.jpeg / .png), isteğe bağlı
- sunum/img/       -> Drive'daki results/ klasöründen grafikler (README'ye bakın)
"""

import argparse
import base64
import io
import json
import mimetypes
import sys
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))          # models.py, gradcam.py depo kökünde

import torch                                   # noqa: E402
from PIL import Image                          # noqa: E402

from gradcam import GradCAM, explain_image     # noqa: E402
from models import load_model                  # noqa: E402

# Doğrulama setinde seçilen eşikler (07_karsilastirma ile aynı). Sıra = demodaki sıra.
MODELS = {
    "resnet50":        {"label": "ResNet50 (seçilen model)", "threshold": 0.45},
    "efficientnet_b0": {"label": "EfficientNet-B0",          "threshold": 0.17},
    "densenet121":     {"label": "DenseNet121",              "threshold": 0.11},
    "baseline":        {"label": "Baseline CNN",             "threshold": 0.19},
}
IMG_EXTS = {".jpeg", ".jpg", ".png"}
MAX_UPLOAD = 25 * 1024 * 1024

loaded = {}            # ad -> (model, GradCAM)
lock = threading.Lock()  # Grad-CAM hook'ları paylaşımlı durum tutar: istekler sırayla


def load_models(model_dir):
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for name in MODELS:
        path = model_dir / f"{name}.pth"
        if not path.exists():
            print(f"  - {name}: dosya yok ({path.name}), demoda gösterilmeyecek")
            continue
        t = time.time()
        model = load_model(name, str(path), "cpu")
        loaded[name] = (model, GradCAM(model))
        print(f"  + {name} yüklendi ({time.time() - t:.1f} sn)")


def to_data_url(img):
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def predict(name, img):
    model, gc = loaded[name]
    thr = MODELS[name]["threshold"]
    t = time.time()
    with lock:
        r = explain_image(model, img, "cpu", thr, gc)
    return {
        "model": name,
        "pred": r["pred"],
        "p_pneumonia": r["probs"]["PNEUMONIA"],
        "threshold": thr,
        "overlay": to_data_url(r["overlay"]),
        "ms": round((time.time() - t) * 1000),
    }


class Handler(BaseHTTPRequestHandler):
    examples_dir = HERE / "ornekler"

    def log_message(self, fmt, *args):   # konsolu sade tut
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        if isinstance(body, (dict, list)):
            body = json.dumps(body, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path, root=HERE):
        path, root = path.resolve(), root.resolve()
        if not path.is_file() or root not in path.parents:   # klasör dışına çıkılamaz
            return self._send(404, {"error": "bulunamadı"})
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self._send(200, path.read_bytes(), ctype)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p in ("/", "/index.html"):
            return self._file(HERE / "index.html")
        if p == "/api/models":
            return self._send(200, [
                {"name": n, "label": MODELS[n]["label"], "threshold": MODELS[n]["threshold"]}
                for n in MODELS if n in loaded])
        if p == "/api/examples":
            files = sorted(f.name for f in self.examples_dir.glob("*") if f.suffix.lower() in IMG_EXTS)
            return self._send(200, files)
        from urllib.parse import unquote
        if p.startswith("/ornekler/"):
            return self._file(self.examples_dir / unquote(p[len("/ornekler/"):]), self.examples_dir)
        if p.startswith("/img/"):
            return self._file(HERE / "img" / unquote(p[len("/img/"):]), HERE / "img")
        self._send(404, {"error": "bulunamadı"})

    def do_POST(self):
        if self.path != "/api/predict":
            return self._send(404, {"error": "bulunamadı"})
        try:
            n = int(self.headers.get("Content-Length", 0))
            if n > MAX_UPLOAD:
                return self._send(413, {"error": "Dosya çok büyük (en fazla 25 MB)."})
            req = json.loads(self.rfile.read(n))
            name = req.get("model", "resnet50")
            if name not in loaded:
                return self._send(400, {"error": f"Model yüklü değil: {name}"})
            try:
                raw = base64.b64decode(req["image"].split(",", 1)[-1])
                img = Image.open(io.BytesIO(raw))
                img.load()
            except Exception:
                return self._send(400, {"error": "Dosya bir görüntü olarak okunamadı. JPEG veya PNG bir röntgen seçin."})
            return self._send(200, predict(name, img))
        except Exception as e:  # sunumda sayfa çökmesin, hata mesajı gösterilsin
            return self._send(400, {"error": f"Görüntü işlenemedi: {e}"})


def main():
    ap = argparse.ArgumentParser(description="Zatürre tespiti sunum sunucusu")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--modeller", type=Path, default=HERE / "modeller", help="model .pth klasörü")
    ap.add_argument("--ornekler", type=Path, default=HERE / "ornekler", help="örnek röntgen klasörü")
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    print("Modeller yükleniyor...")
    load_models(args.modeller)
    if not loaded:
        print(f"\nUYARI: {args.modeller} içinde model yok. Sayfa açılır ama canlı demo çalışmaz.")
    Handler.examples_dir = args.ornekler

    url = f"http://localhost:{args.port}"
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"\nSunum hazır: {url}   (kapatmak için bu pencerede Ctrl+C)")
    if not args.no_browser:
        threading.Timer(0.8, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nKapatıldı.")


if __name__ == "__main__":
    main()
