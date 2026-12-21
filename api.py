"""
Web arayüzü için backend (Beyza)

frontend/ klasöründeki sayfa bu API'yi kullanır. Model yükleme (models.load_model) ve
Grad-CAM (gradcam.explain_image) İklim'in koduyla aynıdır; Gradio demosu (demo.py) değişmez.

Uç noktalar:
    GET  /api/health              -> model adı, eşik, cihaz, doğrulama metrikleri
    GET  /api/examples            -> örnek röntgenlerin listesi
    GET  /api/examples/{id}       -> örnek röntgen dosyası
    POST /api/predict  (file)     -> tahmin, olasılıklar, Grad-CAM ısı haritası (şeffaf PNG)
    GET  /                        -> frontend (index.html)

Colab'da 09_web_arayuz.ipynb ile başlatılır. Yerelde (test için):
    python api.py --weights models/resnet50.pth
"""

import argparse
import base64
import io
import os
import threading
import time
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from matplotlib import cm
from PIL import Image, UnidentifiedImageError

from gradcam import GradCAM, explain_image
from models import load_model

FRONTEND_DIR = Path(__file__).resolve().parent / "frontend"
MAX_UPLOAD_MB = 15
# Test seti sonuçları (08_test, 624 görüntü); sayfada gösterilir
TEST_METRICS = {"resnet50": {"f1": 0.9349, "recall": 0.9949, "precision": 0.8818, "roc_auc": 0.9820, "n": 624,
                             "caught": 388, "pneumonia": 390, "false_alarms": 52, "normal": 234}}
HEATMAP_MAX_SIDE = 768        # ısı haritası PNG'sinin en uzun kenarı (piksel)
ARCH_NAMES = {"baseline": "Baseline CNN", "resnet50": "ResNet50",
              "densenet121": "DenseNet121", "efficientnet_b0": "EfficientNet-B0"}


def heatmap_png(cam, size):
    """Grad-CAM haritasını (224x224, 0-1) orijinal görüntünün en-boy oranında şeffaf PNG'ye çevirir.
    Model görüntünün tamamını 224x224'e sıkıştırarak gördüğü için harita, görüntünün tamamına
    gerilerek hizalanır. Düşük değerler şeffaf kalır; frontend bunu orijinalin üstüne bindirir."""
    w, h = size
    scale = min(1.0, HEATMAP_MAX_SIDE / max(w, h))
    out_w, out_h = max(1, round(w * scale)), max(1, round(h * scale))
    cam_img = Image.fromarray((cam * 255).astype(np.uint8)).resize((out_w, out_h), Image.BILINEAR)
    c = np.asarray(cam_img).astype(np.float32) / 255.0
    rgba = cm.jet(c)
    rgba[..., 3] = np.clip(c * 1.15, 0, 1) ** 1.2 * 0.85   # zayıf bölgeler neredeyse şeffaf
    buf = io.BytesIO()
    Image.fromarray((rgba * 255).astype(np.uint8), "RGBA").save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def find_examples(data_dir, per_class=3):
    """Test klasöründen her sınıftan birkaç örnek (İklim'in Gradio demosuyla aynı kaynak)."""
    examples = []
    if not data_dir:
        return examples
    for cls, label in [("NORMAL", "Normal"), ("PNEUMONIA", "Zatürre")]:
        folder = Path(data_dir) / "test" / cls
        if not folder.is_dir():
            continue
        files = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".jpeg", ".jpg", ".png"})
        for p in files[:per_class]:
            examples.append({"id": f"{cls.lower()}-{len(examples)}", "label": label,
                             "class": cls, "path": str(p)})
    return examples


def create_app(arch, weights_path, threshold, device=None, data_dir=None, val_metrics=None):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(arch, weights_path, device)
    gradcam = GradCAM(model)
    lock = threading.Lock()       # Grad-CAM hook'ları aynı anda tek isteğe hizmet edebilir
    examples = find_examples(data_dir)
    by_id = {e["id"]: e for e in examples}

    app = FastAPI(title="PnömoNet API")
    # Frontend başka bir adresten (ör. GitHub Pages) açıldığında da istek atabilsin
    app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"],
                       allow_headers=["*"])

    @app.get("/api/health")
    def health():
        return {"status": "ok", "arch": arch, "model": ARCH_NAMES.get(arch, arch),
                "threshold": threshold, "device": device, "val_metrics": val_metrics or {},
                "test_metrics": TEST_METRICS.get(arch, {})}

    @app.get("/api/examples")
    def list_examples():
        return [{"id": e["id"], "label": e["label"], "class": e["class"],
                 "url": f"/api/examples/{e['id']}"} for e in examples]

    @app.get("/api/examples/{example_id}")
    def get_example(example_id: str):
        e = by_id.get(example_id)
        if not e:
            raise HTTPException(404, "Örnek bulunamadı")
        return FileResponse(e["path"])

    @app.post("/api/predict")
    async def predict(file: UploadFile = File(...)):
        raw = await file.read()
        if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"Dosya {MAX_UPLOAD_MB} MB'tan büyük olamaz.")
        try:
            img = Image.open(io.BytesIO(raw))
            img.load()
        except (UnidentifiedImageError, OSError):
            raise HTTPException(400, "Dosya bir görüntü olarak açılamadı. JPEG veya PNG yükleyin.")
        img = img.convert("RGB")

        t0 = time.perf_counter()
        with lock:
            r = explain_image(model, img, device, threshold, gradcam)
        elapsed = (time.perf_counter() - t0) * 1000

        p = r["probs"]["PNEUMONIA"]
        return {
            "prediction": r["pred"],
            "probabilities": {"normal": r["probs"]["NORMAL"], "pneumonia": p},
            "threshold": threshold,
            "heatmap": heatmap_png(r["cam"], img.size),
            "image_size": list(img.size),
            "elapsed_ms": round(elapsed),
        }

    if FRONTEND_DIR.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_DIR, html=True), name="frontend")
    return app


def start_in_background(app, port=8000):
    """Notebook'ta sunucuyu arka planda başlatır (hücre bloklanmaz)."""
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host="0.0.0.0", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    for _ in range(100):                     # en fazla ~10 sn başlamasını bekle
        if server.started:
            break
        time.sleep(0.1)
    return server


if __name__ == "__main__":
    import uvicorn
    ap = argparse.ArgumentParser(description="PnömoNet web arayüzü (yerel test)")
    ap.add_argument("--arch", default="resnet50")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--threshold", type=float, default=0.45)
    ap.add_argument("--data-dir", default=None, help="test/NORMAL ve test/PNEUMONIA içeren klasör")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    uvicorn.run(create_app(args.arch, args.weights, args.threshold, data_dir=args.data_dir),
                host="127.0.0.1", port=args.port)
