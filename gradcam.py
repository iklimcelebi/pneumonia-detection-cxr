"""
Grad-CAM (İklim)

Fikir (sunumda anlatılacak hali):
1. Görüntü modele verilir, son konvolüsyon katmanının çıktısı (aktivasyon haritaları) saklanır.
2. Hedef sınıfın skoru bu haritalara göre türevlenir (gradyan).
3. Her haritanın gradyanlarının ortalaması = o haritanın "önem ağırlığı".
4. Haritalar ağırlıklarıyla toplanır, ReLU uygulanır (yalnızca sınıfı DESTEKLEYEN bölgeler kalır).
5. Sonuç 224x224'e büyütülür ve röntgenin üstüne ısı haritası olarak bindirilir.

Kaynak: Selvaraju ve ark., "Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization", ICCV 2017.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt
from matplotlib import cm
from PIL import Image

from models import CLASS_NAMES, IMG_SIZE, eval_transform


def get_target_layer(model):
    """Grad-CAM'in bakacağı son konvolüsyon bloğu (mimariye göre)."""
    name = type(model).__name__
    if name == "ResNet":
        return model.layer4[-1]
    if name == "DenseNet":
        return model.features.denseblock4
    if name == "EfficientNet":
        return model.features[-1]
    if name == "BaselineCNN":
        return model.features[-1]
    # Bilinmeyen model: son Conv2d katmanı
    convs = [m for m in model.modules() if isinstance(m, nn.Conv2d)]
    return convs[-1]


class GradCAM:
    def __init__(self, model, target_layer=None):
        self.model = model.eval()
        self.target_layer = target_layer or get_target_layer(model)
        self.activations = None
        self.gradients = None
        self.target_layer.register_forward_hook(self._save)

    def _save(self, module, inp, out):
        self.activations = out.detach().clone()
        out.register_hook(lambda g: setattr(self, "gradients", g.detach().clone()))

    def __call__(self, x, target_class=None):
        """x: (1, 3, 224, 224) tensör. Dönüş: (cam [224x224, 0-1], olasılıklar [2])"""
        x = x.requires_grad_(True)
        self.model.zero_grad()
        logits = self.model(x)
        probs = F.softmax(logits, dim=1)[0].detach()
        if target_class is None:
            target_class = int(probs.argmax())
        logits[0, target_class].backward()

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)         # adım 3
        cam = F.relu((weights * self.activations).sum(dim=1, keepdim=True))  # adım 4
        cam = F.interpolate(cam, size=(IMG_SIZE, IMG_SIZE),
                            mode="bilinear", align_corners=False)[0, 0]  # adım 5
        cam = cam - cam.min()
        cam = cam / (cam.max() + 1e-8)
        return cam.cpu().numpy(), probs.cpu().numpy()


def overlay(img_pil, cam, alpha=0.4):
    """Isı haritasını röntgenin üstüne bindirir. Dönüş: PIL görüntü (224x224)."""
    img = np.asarray(img_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE))) / 255.0
    heat = cm.jet(cam)[..., :3]
    out = (1 - alpha) * img + alpha * heat
    return Image.fromarray((out * 255).astype(np.uint8))


def explain_image(model, img_pil, device, threshold=0.5, gradcam=None):
    """Tek görüntü: tahmin, olasılıklar ve Grad-CAM bindirmesi.
    Isı haritası her zaman PNEUMONIA sınıfı için çizilir (modelin zatürre kanıtı nerede?)."""
    gradcam = gradcam or GradCAM(model)
    x = eval_transform(img_pil.convert("RGB")).unsqueeze(0).to(device)
    cam, probs = gradcam(x, target_class=1)
    pred = int(probs[1] >= threshold)
    return {
        "pred": CLASS_NAMES[pred],
        "probs": {CLASS_NAMES[i]: float(probs[i]) for i in range(2)},
        "cam": cam,
        "overlay": overlay(img_pil, cam),
    }


def get_samples(dataset):
    """ImageFolder veya Subset'ten (dosya_yolu, etiket) listesi."""
    if isinstance(dataset, torch.utils.data.Subset):
        parent = get_samples(dataset.dataset)
        return [parent[i] for i in dataset.indices]
    return list(dataset.samples)


def error_analysis_grid(model, dataset, device, threshold=0.5, n_per_group=3,
                        save_path="results/gradcam_grid.png", seed=42):
    """
    Hata analizi için 4 grup: doğru zatürre (TP), doğru normal (TN),
    yanlış alarm (FP: normal ama zatürre dendi), kaçırılan (FN: zatürre ama normal dendi).
    Her gruptan n_per_group örneğin Grad-CAM'i tek görselde.
    Bakılacak soru: model akciğerlere mi, yoksa kenardaki yazılara / elektrotlara mı bakıyor?
    """
    import os
    import random

    samples = get_samples(dataset)
    rng = random.Random(seed)
    rng.shuffle(samples)
    gc = GradCAM(model)
    groups = {"TP": [], "TN": [], "FP": [], "FN": []}

    for path, label in samples:
        if all(len(v) >= n_per_group for v in groups.values()):
            break
        img = Image.open(path)
        r = explain_image(model, img, device, threshold, gc)
        pred = int(r["pred"] == "PNEUMONIA")
        key = {(1, 1): "TP", (0, 0): "TN", (0, 1): "FP", (1, 0): "FN"}[(label, pred)]
        if len(groups[key]) < n_per_group:
            groups[key].append((img, r, path))

    titles = {"TP": "Doğru: zatürre", "TN": "Doğru: normal",
              "FP": "Yanlış alarm", "FN": "Kaçırılan zatürre"}
    rows = [k for k in groups if groups[k]]
    for k in groups:
        if not groups[k]:
            print(f"Uyarı: '{titles[k]}' grubunda örnek bulunamadı.")
    fig, axes = plt.subplots(len(rows), n_per_group * 2,
                             figsize=(3 * n_per_group * 2, 3.3 * len(rows)), squeeze=False)
    for row, key in enumerate(rows):
        for j in range(n_per_group):
            ax_img, ax_cam = axes[row, 2 * j], axes[row, 2 * j + 1]
            ax_img.axis("off"); ax_cam.axis("off")
            if j >= len(groups[key]):
                continue
            img, r, path = groups[key][j]
            ax_img.imshow(img.convert("L").resize((IMG_SIZE, IMG_SIZE)), cmap="gray")
            ax_img.set_title(f"{titles[key]}\n{os.path.basename(path)[:22]}", fontsize=8)
            ax_cam.imshow(r["overlay"])
            ax_cam.set_title(f"P(zatürre) = {r['probs']['PNEUMONIA']:.2f}", fontsize=8)
    fig.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    fig.savefig(save_path, dpi=120)
    plt.show()
    return groups
