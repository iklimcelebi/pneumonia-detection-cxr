"""
Ortak model tanımları (Beyza + İklim AYNI dosyayı kullanır)

Neden ortak dosya? Beyza modeli state_dict olarak kaydeder; İklim değerlendirme,
Grad-CAM ve demo için yüklerken mimarinin birebir aynı kurulması gerekir.
Son katman farklı kurulursa (ör. Dropout eklenirse) ağırlıklar yüklenmez.

Kaydetme (Beyza):  torch.save(model.state_dict(), "/content/drive/.../resnet50.pth")
Yükleme  (İklim):  model = load_model("resnet50", "/content/drive/.../resnet50.pth", device)

Çıktı: 2 sınıflı logit (batch, 2). 0 = NORMAL, 1 = PNEUMONIA
"""

import torch
import torch.nn as nn
from torchvision import models, transforms

CLASS_NAMES = ["NORMAL", "PNEUMONIA"]
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Değerlendirme / demo dönüşümü (augmentation YOK). Beyza'nın val/test dönüşümüyle aynı olmalı.
eval_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


class BaselineCNN(nn.Module):
    """Basit CNN: 4 konvolüsyon bloğu + sınıflandırıcı. (Beyza isterse değiştirebilir,
    ama değiştirirse bu dosyada değiştirmeli ki İklim de aynısını yüklesin.)"""

    def __init__(self, num_classes=2):
        super().__init__()

        def block(c_in, c_out):
            return nn.Sequential(
                nn.Conv2d(c_in, c_out, 3, padding=1),
                nn.BatchNorm2d(c_out),
                nn.ReLU(),
                nn.MaxPool2d(2),
            )

        self.features = nn.Sequential(
            block(3, 32), block(32, 64), block(64, 128), block(128, 256)
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.features(x))


def build_model(arch, pretrained=False, num_classes=2):
    """arch: 'baseline', 'resnet50', 'densenet121', 'efficientnet_b0'
    Eğitimde pretrained=True (ImageNet ağırlıkları), yüklemede False yeterli."""
    if arch == "baseline":
        return BaselineCNN(num_classes)
    if arch == "resnet50":
        m = models.resnet50(weights="IMAGENET1K_V2" if pretrained else None)
        m.fc = nn.Linear(m.fc.in_features, num_classes)
        return m
    if arch == "densenet121":
        m = models.densenet121(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier = nn.Linear(m.classifier.in_features, num_classes)
        return m
    if arch == "efficientnet_b0":
        m = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        m.classifier[1] = nn.Linear(m.classifier[1].in_features, num_classes)
        return m
    raise ValueError(f"Bilinmeyen mimari: {arch}")


def load_model(arch, weights_path, device):
    """Kaydedilmiş state_dict'i yükler, modeli eval moduna alır."""
    model = build_model(arch, pretrained=False)
    state = torch.load(weights_path, map_location=device)
    # Beyza checkpoint'i sözlük olarak kaydettiyse (epoch, optimizer vb.) içinden al
    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    model.load_state_dict(state)
    return model.to(device).eval()
