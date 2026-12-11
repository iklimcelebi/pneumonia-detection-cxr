"""
Sınıf dengesizliği yardımcıları (İklim -> Beyza)

Eğitim setinde PNEUMONIA, NORMAL'in yaklaşık 3 katı. Önlem alınmazsa model
"her şeye zatürre de" alışkanlığı edinir: accuracy yüksek görünür, NORMAL
sınıfında çok hata yapar.

Önerilen yöntem: sınıf ağırlıklı CrossEntropyLoss (varsayılan, ablasyonda açık/kapalı).
Alternatif: WeightedRandomSampler. İkisini AYNI ANDA kullanma, dengeyi iki kez düzeltir.

Sınıf sırası: 0 = NORMAL, 1 = PNEUMONIA
"""

from collections import Counter

import torch
import torch.nn as nn
from torch.utils.data import WeightedRandomSampler


def get_labels(dataset):
    """ImageFolder veya ImageFolder üzerinden kurulmuş Subset için etiket listesi."""
    if isinstance(dataset, torch.utils.data.Subset):
        parent = get_labels(dataset.dataset)
        return [parent[i] for i in dataset.indices]
    return list(dataset.targets)


def compute_class_weights(labels, num_classes=2):
    """
    Ağırlık = toplam / (sınıf_sayısı * o sınıftaki örnek sayısı)
    Örn. 1000 NORMAL, 3000 PNEUMONIA -> [2.0, 0.667]
    """
    counts = Counter(labels)
    total = len(labels)
    weights = [total / (num_classes * counts[c]) for c in range(num_classes)]
    print("Sınıf sayıları:", {c: counts[c] for c in range(num_classes)})
    print("Sınıf ağırlıkları:", [round(w, 3) for w in weights])
    return torch.tensor(weights, dtype=torch.float)


def make_criterion(train_dataset, device, use_class_weights=True):
    """Ablasyonda use_class_weights=False ile ağırlıksız sürüm denenir."""
    if not use_class_weights:
        return nn.CrossEntropyLoss()
    weights = compute_class_weights(get_labels(train_dataset))
    return nn.CrossEntropyLoss(weight=weights.to(device))


def make_weighted_sampler(train_dataset):
    """Alternatif: her batch'te sınıfları dengeli örnekler. DataLoader'da shuffle=False olmalı."""
    labels = get_labels(train_dataset)
    class_w = compute_class_weights(labels)
    sample_w = [class_w[y].item() for y in labels]
    return WeightedRandomSampler(sample_w, num_samples=len(sample_w), replacement=True)


# ---------------------------------------------------------------
# Kullanım (Colab'da, eğitim notebook'unda):
#
# from class_balance import make_criterion
# criterion = make_criterion(train_ds, device, use_class_weights=True)
# ...
# loss = criterion(model(images), labels)
#
# Önemli: ağırlıklar yalnızca EĞİTİM setinden hesaplanır (doğrulama/test'ten değil).
# ---------------------------------------------------------------
