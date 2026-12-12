"""
Eğitim döngüsü (Beyza)

Baseline, 3 transfer öğrenme modeli ve ablasyon denemeleri AYNI fonksiyonla eğitilir;
böylece modeller arasındaki fark eğitim kodundan değil mimariden gelir.

- Kayıp: sınıf ağırlıklı CrossEntropy (class_balance.make_criterion), ablasyonda kapatılabilir
- Optimizasyon: AdamW + ReduceLROnPlateau (doğrulama kaybı 2 epoch iyileşmezse lr yarıya iner)
- Erken durdurma: doğrulama kaybı `patience` epoch iyileşmezse eğitim biter
- En iyi epoch'un ağırlıkları (en düşük doğrulama kaybı) state_dict olarak kaydedilir;
  İklim models.load_model ile yükler.
- Her eğitim Drive'daki experiment_log.csv'ye bir satır ekler (deney günlüğü).
- Test seti burada HİÇ kullanılmaz.

Sınıf sırası: 0 = NORMAL, 1 = PNEUMONIA
"""

import copy
import os
import time
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score, roc_auc_score

import data
from class_balance import make_criterion
from models import build_model

LOG_FILE = "experiment_log.csv"


def run_epoch(model, loader, criterion, device, optimizer=None, scaler=None):
    """Bir epoch. optimizer verilirse eğitim, verilmezse değerlendirme yapar.
    Dönüş: kayıp, accuracy ve PNEUMONIA için F1 / recall, ROC-AUC (eşik 0,5)."""
    training = optimizer is not None
    model.train(training)
    total_loss, n = 0.0, 0
    y_true, y_prob = [], []
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            # GPU'da karışık hassasiyet (AMP): ~2 kat hız, aynı sonuç
            with torch.autocast(device_type="cuda", enabled=scaler is not None):
                logits = model(x)
                loss = criterion(logits, y)
            if training:
                optimizer.zero_grad(set_to_none=True)
                if scaler is not None:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
            total_loss += loss.item() * len(y)
            n += len(y)
            y_true.append(y.cpu())
            y_prob.append(F.softmax(logits.detach().float(), dim=1)[:, 1].cpu())

    y_true = torch.cat(y_true).numpy()
    y_prob = torch.cat(y_prob).numpy()
    y_pred = (y_prob >= 0.5).astype(int)
    return {
        "loss": total_loss / n,
        "acc": float((y_pred == y_true).mean()),
        "f1": f1_score(y_true, y_pred, pos_label=1, zero_division=0),
        "recall": recall_score(y_true, y_pred, pos_label=1, zero_division=0),
        "auc": roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan"),
    }


def train_model(arch, data_dir, split, device, *, run_name=None, model=None, pretrained=False,
                augment=True, use_class_weights=True, epochs=25, lr=1e-3, weight_decay=1e-4,
                batch_size=32, patience=5, num_workers=2, seed=data.SEED,
                save_path=None, notes="", drive_dir=None):
    """
    arch:       'baseline', 'resnet50', 'densenet121', 'efficientnet_b0' (models.build_model)
    run_name:   deney adı; ağırlıklar {drive_dir}/models/{run_name}.pth olarak kaydedilir.
                Varsayılan = arch (İklim'in notebook'larının beklediği ad).
    model:      hazır model verilirse (ör. katmanları dondurulmuş) build_model atlanır.
    augment / use_class_weights / lr: ablasyonda değiştirilen ayarlar.

    Dönüş: (en iyi ağırlıkları yüklenmiş model, epoch geçmişi DataFrame, özet sözlüğü)
    """
    drive_dir = drive_dir or data.DRIVE_DIR
    run_name = run_name or arch
    save_path = save_path or os.path.join(drive_dir, "models", f"{run_name}.pth")
    os.makedirs(os.path.dirname(save_path), exist_ok=True)

    data.set_seed(seed)
    model = (model or build_model(arch, pretrained=pretrained)).to(device)

    datasets = data.get_datasets(data_dir, split, augment=augment)
    train_loader = data.make_loader(datasets["train"], train=True, batch_size=batch_size,
                                    num_workers=num_workers, seed=seed)
    val_loader = data.make_loader(datasets["val"], train=False, batch_size=batch_size,
                                  num_workers=num_workers, seed=seed)

    # Ağırlıklar yalnızca eğitim setinden; doğrulama kaybı da aynı kriterle ölçülür
    criterion = make_criterion(datasets["train"], device, use_class_weights)
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=2)
    use_amp = torch.device(device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    print(f"[{run_name}] {arch} | eğitim {len(datasets['train'])} / doğrulama {len(datasets['val'])} görüntü"
          f" | augment={augment} class_weights={use_class_weights} lr={lr} | {device}")

    history, best_loss, best_epoch, best_state, bad = [], float("inf"), 0, None, 0
    start = time.time()
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        tr = run_epoch(model, train_loader, criterion, device, optimizer, scaler)
        va = run_epoch(model, val_loader, criterion, device)
        scheduler.step(va["loss"])
        row = {"epoch": epoch, "lr": optimizer.param_groups[0]["lr"],
               **{f"train_{k}": v for k, v in tr.items()}, **{f"val_{k}": v for k, v in va.items()},
               "sec": time.time() - t0}
        history.append(row)

        improved = va["loss"] < best_loss
        if improved:
            best_loss, best_epoch, bad = va["loss"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, save_path)
        else:
            bad += 1
        print(f"epoch {epoch:2d} | train kayıp {tr['loss']:.4f} F1 {tr['f1']:.3f} | "
              f"val kayıp {va['loss']:.4f} F1 {va['f1']:.3f} recall {va['recall']:.3f} AUC {va['auc']:.3f} | "
              f"{row['sec']:.0f} sn{'  *kaydedildi' if improved else ''}")
        if bad >= patience:
            print(f"Erken durdurma: {patience} epoch boyunca doğrulama kaybı iyileşmedi.")
            break

    train_time_min = (time.time() - start) / 60
    model.load_state_dict(best_state)
    history = pd.DataFrame(history)
    best = history.loc[history["epoch"] == best_epoch].iloc[0]

    summary = {
        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "run_name": run_name, "arch": arch, "pretrained": pretrained,
        "augment": augment, "class_weights": use_class_weights,
        "lr": lr, "weight_decay": weight_decay, "batch_size": batch_size,
        "max_epochs": epochs, "patience": patience,
        "epochs_run": len(history), "best_epoch": best_epoch, "seed": seed,
        "val_loss": round(float(best["val_loss"]), 4), "val_acc": round(float(best["val_acc"]), 4),
        "val_f1": round(float(best["val_f1"]), 4), "val_recall": round(float(best["val_recall"]), 4),
        "val_auc": round(float(best["val_auc"]), 4),
        "train_time_min": round(train_time_min, 1),
        "weights": save_path, "notes": notes,
    }
    log_experiment(summary, drive_dir)
    # Epoch geçmişi: grafikler için; ayrıca "bu eğitim tamamlandı" işaretidir (bkz. is_trained)
    hist_path = history_path(run_name, drive_dir)
    os.makedirs(os.path.dirname(hist_path), exist_ok=True)
    history.to_csv(hist_path, index=False)
    print(f"\nEn iyi epoch {best_epoch}: val F1 {summary['val_f1']} | AUC {summary['val_auc']} | "
          f"süre {summary['train_time_min']} dk\nAğırlıklar: {save_path}")
    return model, history, summary


def history_path(run_name, drive_dir=None):
    return os.path.join(drive_dir or data.DRIVE_DIR, "results", run_name, "history.csv")


# train_model argüman adı -> deney günlüğündeki sütun adı
_SETTING_COLUMNS = {"pretrained": "pretrained", "augment": "augment", "use_class_weights": "class_weights",
                    "lr": "lr", "weight_decay": "weight_decay", "batch_size": "batch_size",
                    "epochs": "max_epochs", "patience": "patience", "seed": "seed"}


def _same(a, b):
    try:
        return float(a) == float(b)
    except (TypeError, ValueError):
        return str(a) == str(b)


def is_trained(run_name, drive_dir=None, **settings):
    """Eğitim SONUNA kadar ve (verildiyse) AYNI ayarlarla tamamlandı mı?
    - .pth eğitim sırasında da yazıldığı için ona bakılmaz; Colab yarıda koparsa model
      'bitmemiş' sayılır ve yeniden eğitilir.
    - settings: train_model argümanları (ör. lr=1e-4, patience=6). Son kayıttaki ayarlardan
      biri farklıysa model eski ayarlarla eğitilmiş sayılır ve yeniden eğitilir."""
    if not os.path.exists(history_path(run_name, drive_dir)):
        return False
    if not settings:
        return True
    log_path = os.path.join(drive_dir or data.DRIVE_DIR, LOG_FILE)
    if not os.path.exists(log_path):
        return False
    log = pd.read_csv(log_path)
    rows = log[log["run_name"] == run_name]
    if rows.empty:
        return False
    last = rows.iloc[-1]
    for arg, value in settings.items():
        col = _SETTING_COLUMNS.get(arg)
        if col is None:
            continue
        if col not in last or pd.isna(last[col]) or not _same(last[col], value):
            print(f"{run_name}: '{arg}' ayarı değişmiş ({last.get(col)} -> {value}), yeniden eğitilecek.")
            return False
    return True


def latest_results(run_names, drive_dir=None):
    """Deney günlüğünden her deneyin SON kaydı (doğrulama metrikleri, süre)."""
    log = pd.read_csv(os.path.join(drive_dir or data.DRIVE_DIR, LOG_FILE))
    log = log[log["run_name"].isin(run_names)].drop_duplicates("run_name", keep="last")
    cols = ["run_name", "best_epoch", "epochs_run", "val_acc", "val_f1", "val_recall", "val_auc",
            "train_time_min"]
    return log.set_index("run_name").reindex([r for r in run_names if r in set(log["run_name"])])[cols[1:]]


def log_experiment(summary, drive_dir=None):
    """Deney günlüğüne (experiment_log.csv) bir satır ekler. Rapordaki tablolar buradan çıkar."""
    path = os.path.join(drive_dir or data.DRIVE_DIR, LOG_FILE)
    row = pd.DataFrame([summary])
    if os.path.exists(path):
        old = pd.read_csv(path)
        if list(old.columns) != list(row.columns):
            # Yeni sütun eklendiyse (ör. patience) dosya, eski satırlar korunarak yeniden yazılır;
            # eski satırlarda yeni sütunlar boş kalır.
            pd.concat([old, row], ignore_index=True).to_csv(path, index=False)
            return
    row.to_csv(path, mode="a", header=not os.path.exists(path), index=False)


def plot_history(history, title, save_path=None):
    """Kayıp ve doğrulama F1 / AUC eğrileri."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 3.8))
    ax1.plot(history["epoch"], history["train_loss"], color="#257de0", lw=2, label="Eğitim")
    ax1.plot(history["epoch"], history["val_loss"], color="#f47230", lw=2, label="Doğrulama")
    ax1.set_title("Kayıp", loc="left")
    ax2.plot(history["epoch"], history["val_f1"], color="#257de0", lw=2, label="Doğrulama F1 (zatürre)")
    ax2.plot(history["epoch"], history["val_auc"], color="#00b894", lw=2, label="Doğrulama ROC-AUC")
    ax2.set_title("Doğrulama metrikleri", loc="left")
    best = history["val_loss"].idxmin()
    for ax in (ax1, ax2):
        ax.axvline(history.loc[best, "epoch"], color="#9c9c9c", ls="--", lw=1)
        ax.set_xlabel("Epoch")
        ax.grid(color="#e5e5e5")
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False)
    fig.suptitle(f"{title} (kesikli çizgi = kaydedilen epoch)", x=0.01, ha="left")
    fig.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        fig.savefig(save_path, dpi=150)
    plt.show()
