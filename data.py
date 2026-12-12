"""
Veri hazırlığı (Beyza -> herkes)

Tüm notebook'lar veriyi buradan alır; böylece herkes AYNI ön işlemeyi ve AYNI
train / val / test bölünmesini kullanır.

Akış:
1. download_dataset(): Kaggle'dan zip'i Drive'a indirir (yalnızca bir kez, ~1,2 GB).
2. prepare_data():     Veriyi Colab'ın yerel diskine açar. Drive binlerce küçük dosyayı çok yavaş
                       okuduğu için eğitim yerel diskten yapılır. Varsayılan olarak en uzun kenarı
                       512 piksele küçültülmüş kopyalar kullanılır (eğitimi birkaç kat hızlandırır).
3. load_split():       Drive'daki split.csv'yi okur; yoksa oluşturup kaydeder.
4. get_datasets():     Eğitim ve doğrulama veri setleri. Test için get_test_dataset().

Doğrulama seti: orijinal train + val (16 görüntü) birleştirilir, her sınıftan hasta
numarasına göre ~%15 ayrılır. Aynı hastanın görüntüleri hep aynı tarafta kalır.
Orijinal test klasörüne dokunulmaz.

Veri setleri .samples ve .targets alanlarını taşır; class_balance.make_criterion ve
gradcam.error_analysis_grid doğrudan kullanabilir.

Sınıf sırası: 0 = NORMAL, 1 = PNEUMONIA
"""

import os
import random
import re
import shutil
import subprocess
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from models import CLASS_NAMES, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE, eval_transform

DRIVE_DIR = "/content/drive/MyDrive/pneumonia"   # ortak Drive klasörü
KAGGLE_DATASET = "paultimothymooney/chest-xray-pneumonia"
ZIP_NAME = "chest-xray-pneumonia.zip"
LOCAL_ROOT = "/content/data"                     # zip'in açıldığı yerel disk
CACHE_MAX_SIDE = 512                             # küçültülmüş kopya: en uzun kenar (piksel)
CACHE_ZIP_NAME = f"chest-xray-{CACHE_MAX_SIDE}.zip"
SPLIT_FILE = "split.csv"
IMG_EXTS = {".jpeg", ".jpg", ".png"}
SEED = 42
VAL_FRAC = 0.15


# ----------------------------------------------------------------------------
# Tekrarlanabilirlik
# ----------------------------------------------------------------------------
def set_seed(seed=SEED):
    """Tüm rastgelelik kaynaklarını sabitler. Her notebook'un başında çağrılır."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


# ----------------------------------------------------------------------------
# İndirme ve açma
# ----------------------------------------------------------------------------
def download_dataset(drive_dir=DRIVE_DIR):
    """Zip'i Drive'a indirir; zaten varsa atlar. KAGGLE_USERNAME / KAGGLE_KEY
    ortam değişkenleri önceden ayarlanmış olmalı (Colab Secrets)."""
    zip_path = os.path.join(drive_dir, ZIP_NAME)
    if os.path.exists(zip_path):
        print("Zip zaten Drive'da:", zip_path)
    else:
        os.makedirs(drive_dir, exist_ok=True)
        subprocess.run(["kaggle", "datasets", "download", "-d", KAGGLE_DATASET,
                        "-p", drive_dir], check=True)
    print(f"Zip boyutu: {os.path.getsize(zip_path) / 1e9:.2f} GB")
    return zip_path


def find_data_dir(root):
    """train/val/test üçünü birden içeren klasörü bulur. Zip içinde ikinci bir
    chest_xray/chest_xray kopyası ve __MACOSX çöpü var; en kısa yol seçilir."""
    candidates = [p.parent for p in Path(root).rglob("train")
                  if "__MACOSX" not in p.parts
                  and (p.parent / "val").is_dir() and (p.parent / "test").is_dir()]
    if not candidates:
        raise FileNotFoundError(f"{root} altında train/val/test klasörü bulunamadı")
    return min(candidates, key=lambda p: len(p.parts))


def prepare_data(drive_dir=DRIVE_DIR, local_root=LOCAL_ROOT, cache=True):
    """Veriyi Colab'ın yerel diskine hazırlar ve train/val/test'i içeren klasörü döndürür.

    cache=True (eğitim, Grad-CAM, demo): görüntülerin en uzun kenarı CACHE_MAX_SIDE piksele
        küçültülmüş kopyaları kullanılır. Orijinaller 1000-2000 piksel; her epoch'ta yeniden
        açılıp küçültülmeleri eğitimin asıl darboğazıydı. Modeller zaten 224 piksel gördüğü için
        sonuç değişmez. Küçültülmüş kopya ilk seferde üretilip Drive'a zip olarak kaydedilir
        (~3 dk), sonraki oturumlarda yalnızca açılır.
    cache=False (veri analizi): orijinal görüntüler.
    Dosya adları ve klasör yapısı aynı kalır; split.csv her iki durumda da geçerlidir."""
    if not cache:
        if not os.path.exists(local_root):
            print("Zip açılıyor...")
            with zipfile.ZipFile(os.path.join(drive_dir, ZIP_NAME)) as z:
                z.extractall(local_root)
        data_dir = find_data_dir(local_root)
        print("Veri klasörü (orijinal):", data_dir)
        return data_dir

    cache_root = f"{local_root}_{CACHE_MAX_SIDE}"
    cache_zip = os.path.join(drive_dir, CACHE_ZIP_NAME)
    if not os.path.exists(cache_root):
        tmp = cache_root + "_tmp"                 # yarıda kalırsa bitmiş sayılmasın
        shutil.rmtree(tmp, ignore_errors=True)
        if os.path.exists(cache_zip):
            print("Küçültülmüş veri Drive'dan açılıyor...")
            with zipfile.ZipFile(cache_zip) as z:
                z.extractall(tmp)
        else:
            src = prepare_data(drive_dir, local_root, cache=False)
            build_cache(src, Path(tmp) / "chest_xray")
            print("Drive'a kaydediliyor (sonraki oturumlar için)...")
            local_zip = shutil.make_archive(tmp + "_zip", "zip", root_dir=tmp)
            shutil.copy(local_zip, cache_zip + ".part")
            os.replace(cache_zip + ".part", cache_zip)
            os.remove(local_zip)
        os.rename(tmp, cache_root)
    data_dir = find_data_dir(cache_root)
    print(f"Veri klasörü (en uzun kenar {CACHE_MAX_SIDE} px):", data_dir)
    return data_dir


def _shrink(src, dst, max_side):
    with Image.open(src) as im:
        im.draft(im.mode, (max_side, max_side))  # JPEG'i doğrudan küçük çözer (çok daha hızlı)
        if im.mode not in ("L", "RGB"):
            im = im.convert("RGB")
        im.thumbnail((max_side, max_side), Image.LANCZOS)   # en-boy oranı korunur, yalnızca küçültür
        im.save(dst, "JPEG", quality=95)


def build_cache(src_dir, dst_dir, max_side=CACHE_MAX_SIDE):
    """src_dir'deki tüm görüntülerin küçültülmüş kopyalarını aynı klasör yapısıyla dst_dir'e yazar."""
    src_dir, dst_dir = Path(src_dir), Path(dst_dir)
    jobs = []
    for split in ["train", "val", "test"]:
        for cls in CLASS_NAMES:
            (dst_dir / split / cls).mkdir(parents=True, exist_ok=True)
            for p in (src_dir / split / cls).iterdir():
                if p.suffix.lower() in IMG_EXTS:
                    jobs.append((p, dst_dir / split / cls / p.name))
    print(f"{len(jobs)} görüntü {max_side} piksele küçültülüyor (yalnızca ilk sefer, ~3 dk)...")
    with ThreadPoolExecutor(max_workers=(os.cpu_count() or 2) * 2) as ex:
        list(ex.map(lambda j: _shrink(j[0], j[1], max_side), jobs))


# ----------------------------------------------------------------------------
# Hasta numaraları ve bölünme
# ----------------------------------------------------------------------------
def patient_id(filename):
    """Dosya adından hasta numarası.
    person1_bacteria_1.jpeg      -> PERSON1
    IM-0115-0001.jpeg            -> IM-0115
    NORMAL2-IM-1427-0001.jpeg    -> NORMAL2-IM-1427
    Tanınmazsa None (list_images her dosyayı ayrı hasta sayar)."""
    name = filename.upper()
    m = re.match(r"(PERSON\d+)_", name)
    if m:
        return m.group(1)
    m = re.match(r"((?:NORMAL2-)?IM-\d+)", name)
    if m:
        return m.group(1)
    return None


def list_images(data_dir):
    """Tüm görüntülerin tablosu: path (veri klasörüne göre), orig_split, class_name, label, patient_id."""
    data_dir = Path(data_dir)
    rows = []
    for split in ["train", "val", "test"]:
        for label, cls in enumerate(CLASS_NAMES):
            for p in sorted((data_dir / split / cls).iterdir()):
                if p.suffix.lower() in IMG_EXTS:
                    rows.append({
                        "path": p.relative_to(data_dir).as_posix(),
                        "orig_split": split,
                        "class_name": cls,
                        "label": label,
                        "patient_id": patient_id(p.name),
                    })
    df = pd.DataFrame(rows)
    unknown = df["patient_id"].isna()
    if unknown.any():
        print(f"Uyarı: {unknown.sum()} dosyada hasta numarası tanınmadı; her biri ayrı hasta sayıldı.")
        df.loc[unknown, "patient_id"] = "FILE-" + df.loc[unknown, "path"]
    return df


def make_split(data_dir, val_frac=VAL_FRAC, seed=SEED):
    """Hasta bazlı bölünme. Dönüş: list_images tablosu + 'split' sütunu (train / val / test)."""
    df = list_images(data_dir)
    df["split"] = np.where(df["orig_split"] == "test", "test", "train")
    pool = df[df["split"] == "train"]
    for label in range(len(CLASS_NAMES)):          # her sınıf ayrı -> sınıf oranı korunur
        sub = pool[pool["label"] == label]
        gss = GroupShuffleSplit(n_splits=1, test_size=val_frac, random_state=seed)
        _, val_idx = next(gss.split(sub, groups=sub["patient_id"]))
        df.loc[sub.index[val_idx], "split"] = "val"
    check_no_leakage(df)
    return df


def check_no_leakage(split_df):
    """Aynı hasta hem eğitimde hem doğrulamada ise hata verir."""
    tr = set(split_df.loc[split_df["split"] == "train", "patient_id"])
    va = set(split_df.loc[split_df["split"] == "val", "patient_id"])
    shared = tr & va
    if shared:
        raise AssertionError(f"Hasta sızıntısı: {len(shared)} hasta iki tarafta da var, ör. {sorted(shared)[:5]}")
    print("✓ Eğitim ve doğrulamada ortak hasta yok.")


def load_split(data_dir, drive_dir=DRIVE_DIR):
    """Drive'daki split.csv'yi okur; yoksa oluşturup kaydeder. Herkes bunu çağırır."""
    path = os.path.join(drive_dir, SPLIT_FILE)
    if os.path.exists(path):
        return pd.read_csv(path)
    df = make_split(data_dir)
    os.makedirs(drive_dir, exist_ok=True)
    df.to_csv(path, index=False)
    print("Bölünme oluşturuldu ve kaydedildi:", path)
    return df


# ----------------------------------------------------------------------------
# Ön işleme ve augmentation
# ----------------------------------------------------------------------------
# Eğitim: rastgele kırpma/yakınlaştırma, küçük döndürme, parlaklık/kontrast.
# Yatay çevirme (flip) bilerek YOK: kalp solda, aynalanmış röntgen gerçekçi değil.
# Doğrulama / test / demo: models.eval_transform (yalnızca 224x224 + normalizasyon).
train_transform = transforms.Compose([
    transforms.RandomResizedCrop(IMG_SIZE, scale=(0.85, 1.0), ratio=(0.9, 1.1)),
    transforms.RandomRotation(10),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])


def get_transform(train, augment=True):
    """Ablasyon için augment=False: eğitim görüntüleri de eval_transform ile işlenir."""
    return train_transform if (train and augment) else eval_transform


def load_image(path):
    """Röntgeni 3 kanallı açar (gri tonlamalı dosyalar da RGB olur)."""
    return Image.open(path).convert("RGB")


class XRayDataset(Dataset):
    """split.csv'nin bir parçası. .samples = [(mutlak_yol, etiket)], .targets = [etiket]
    (ImageFolder ile aynı alanlar; İklim'in araçları doğrudan çalışır)."""

    def __init__(self, split_df, data_dir, transform):
        self.samples = [(str(Path(data_dir) / p), int(y))
                        for p, y in zip(split_df["path"], split_df["label"])]
        self.targets = [y for _, y in self.samples]
        self.classes = list(CLASS_NAMES)
        self.class_to_idx = {c: i for i, c in enumerate(CLASS_NAMES)}
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, y = self.samples[i]
        return self.transform(load_image(path)), y


def get_datasets(data_dir, split_df, augment=True):
    """Eğitim ve doğrulama setleri. Test bilerek burada yok."""
    return {
        "train": XRayDataset(split_df[split_df["split"] == "train"], data_dir, get_transform(True, augment)),
        "val": XRayDataset(split_df[split_df["split"] == "val"], data_dir, eval_transform),
    }


def get_test_dataset(data_dir, split_df):
    """DİKKAT: Test seti yalnızca en sonda, seçilen modelle BİR KEZ kullanılır."""
    return XRayDataset(split_df[split_df["split"] == "test"], data_dir, eval_transform)


def make_loader(dataset, train, batch_size=32, num_workers=2, seed=SEED, sampler=None):
    """Eğitimde karıştırır (seed'li). sampler verilirse (WeightedRandomSampler) shuffle kapanır."""
    g = torch.Generator().manual_seed(seed)
    return DataLoader(dataset, batch_size=batch_size,
                      shuffle=train and sampler is None, sampler=sampler, generator=g,
                      num_workers=num_workers, pin_memory=torch.cuda.is_available())


def denormalize(t):
    """Normalize edilmiş (3, H, W) tensörü görselleştirme için (H, W, 3) [0, 1] diziye çevirir."""
    mean = torch.tensor(IMAGENET_MEAN).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(3, 1, 1)
    return (t.detach().cpu() * std + mean).clamp(0, 1).permute(1, 2, 0).numpy()
