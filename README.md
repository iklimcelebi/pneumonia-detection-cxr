# Derin Öğrenme ile Göğüs Röntgeni Görüntülerinden Zatürre Tespiti

Göğüs röntgenlerini **normal** ve **zatürre** olarak sınıflandıran, kararını **Grad-CAM** ısı haritasıyla açıklayan ve **Gradio** arayüzüyle kullanılabilen bir derin öğrenme projesi.

> **Uyarı:** Bu sistem tıbbi teşhis aracı değildir. Yalnızca eğitim amaçlıdır ve tek bir veri setiyle eğitilmiştir.

## Ekip

| Kişi | GitHub | Sorumluluk |
|---|---|---|
| Beyza | [@ferhanbeyza](https://github.com/ferhanbeyza) | Veri hazırlığı, model eğitimi, ince ayar |
| İklim | [@iklimcelebi](https://github.com/iklimcelebi) | Değerlendirme, Grad-CAM, arayüz |

## Veri Seti

Kaggle: [Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)

- 5.856 görüntü (~1,2 GB), sınıflar: NORMAL, PNEUMONIA
- Veri ve model dosyaları bu depoya **yüklenmez**, Google Drive'da tutulur.

| Orijinal klasör | Normal | Zatürre | Toplam |
|---|---|---|---|
| train | 1.341 | 3.875 | 5.216 |
| val | 8 | 8 | 16 |
| test | 234 | 390 | 624 |
| **Toplam** | **1.583** | **4.273** | **5.856** |

Hazır `val` klasörü (16 görüntü) çok küçük olduğu için orijinal train + val birleştirilip **hasta numarasına göre** yeniden bölündü (`data.py`, seed 42). Aynı hastanın görüntüleri yalnızca bir tarafta yer alır. Test klasörüne dokunulmadı.

| Kullanılan bölünme | Normal | Zatürre | Toplam | Hasta |
|---|---|---|---|---|
| Eğitim | 1.146 | 3.296 | 4.442 | 2.431 |
| Doğrulama | 203 | 587 | 790 | 430 |
| Test | 234 | 390 | 624 | 427 |

## Yöntem

1. Basit CNN (baseline)
2. Transfer öğrenme: ResNet50, DenseNet121, EfficientNet-B0
3. Ablasyon: augmentation ve sınıf ağırlığı açık / kapalı, öğrenme oranı
4. Grad-CAM ile açıklanabilirlik ve hata analizi
5. Gradio demo

## Klasör Yapısı

```
pneumonia-detection-cxr/
├── notebooks/
│   ├── 01_veri_analizi.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_transfer.ipynb
│   ├── 04_gradcam.ipynb
│   ├── 05_demo.ipynb
│   ├── 06_ablasyon.ipynb
│   └── 09_web_arayuz.ipynb
├── frontend/          # web arayüzü (HTML, CSS, JavaScript)
├── data.py            # veri indirme, hasta bazlı bölünme, ön işleme (herkes bunu kullanır)
├── train.py           # ortak eğitim döngüsü ve deney günlüğü (baseline, transfer, ablasyon)
├── models.py          # ortak model tanımları ve yükleme (herkes bunu kullanır)
├── class_balance.py   # sınıf ağırlıklı kayıp fonksiyonu
├── evaluation.py      # metrikler, eşik seçimi, karşılaştırma tablosu
├── gradcam.py         # Grad-CAM ve hata analizi görseli
├── demo.py            # Gradio arayüzü
├── api.py             # web arayüzünün backend'i (FastAPI)
├── README.md
├── requirements.txt
└── .gitignore
```

## Nasıl Çalıştırılır

1. Depoyu klonlayın veya notebook'ları Google Colab'a yükleyin.
2. Kaggle hesabınızdan API anahtarı (`kaggle.json`) alın.
3. Notebook'ları sırayla çalıştırın: `01` → `02` → `03` → `04` → `05`. Ablasyon (`06`) en iyi transfer modeli seçildikten sonra çalıştırılır.
4. Gerekli paketler: `pip install -r requirements.txt`
5. Demo için `05_demo.ipynb` çalıştırılır; Gradio paylaşılabilir bir link üretir.
6. Web arayüzü için `09_web_arayuz.ipynb` çalıştırılır; herkese açık bir `https://….trycloudflare.com` adresi yazdırır.

Tüm notebook'larda rastgelelik tohumu (seed) sabittir, sonuçlar tekrarlanabilir.

## Web Arayüzü (PnömoNet)

Röntgen yüklenir; tahmin, zatürre olasılığı (karar eşiğiyle birlikte) ve görünürlüğü ayarlanabilen Grad-CAM ısı haritası gösterilir.

```
[frontend/: HTML, CSS, JS]  ──röntgen──▶  [api.py: FastAPI + ResNet50 + Grad-CAM]
                            ◀──tahmin, olasılık, ısı haritası──
```

| Uç nokta | Açıklama |
|---|---|
| `GET /api/health` | Model adı, karar eşiği, cihaz, doğrulama metrikleri |
| `GET /api/examples` | Test klasöründen örnek röntgenler |
| `POST /api/predict` | Yüklenen röntgen için tahmin, olasılıklar ve şeffaf ısı haritası (PNG) |

- Colab'da `09_web_arayuz.ipynb` sunucuyu ve sayfayı başlatır; Cloudflare geçici tüneli herkese açık bir adres verir.
- Yerelde: `python api.py --weights resnet50.pth` → http://127.0.0.1:8000
- Sayfa başka bir yerden (ör. GitHub Pages) açılırsa sağ üstteki durum düğmesinden sunucu adresi girilir.

## Sonuçlar

_Final sonuçlar ve model karşılaştırma tablosu proje sonunda eklenecek._

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | Eğitim süresi |
|---|---|---|---|---|---|---|
| Baseline CNN | | | | | | |
| ResNet50 | | | | | | |
| DenseNet121 | | | | | | |
| EfficientNet-B0 | | | | | | |

## Sınırlılıklar

- Sistem tıbbi teşhis aracı değildir.
- Tek bir veri setiyle eğitilmiştir; başka hastanelerdeki görüntülerde başarısı düşebilir.
