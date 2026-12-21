# Sunum

Proje, slayt yerine bu sayfa üzerinden sunulur: bölüm bölüm sonuçlar ve en sonda canlı demo.
Model **sunumu yapan bilgisayarda** çalışır; internet, Colab veya Gradio linki gerekmez.

## Başlatma

`sunum\baslat.bat` dosyasına çift tıklayın. Tarayıcıda `http://localhost:8000` açılır.
Kapatmak için siyah pencerede `Ctrl + C`.

Bölümler arasında `↓` `↑` veya `Boşluk` ile geçilir. Sağ üstteki **Tema** düğmesi açık / koyu temayı değiştirir
(projeksiyonda genellikle açık tema daha okunaklıdır).

## İlk kurulum (bir kez)

1. **Python ortamı:** depo klasöründe `.venv` olmalı. Yoksa terminalde:
   ```
   python -m venv .venv
   .venv\Scripts\python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
   .venv\Scripts\python -m pip install pillow matplotlib numpy
   ```
2. **Model dosyaları → `sunum/modeller/`:** Drive'daki `pneumonia/models/` klasöründen indirin.
   En az `resnet50.pth`; `baseline.pth`, `densenet121.pth`, `efficientnet_b0.pth` de konursa demoda seçilebilir.
3. **Grafikler → `sunum/img/`:** Drive'daki `pneumonia/results/karsilastirma/gradcam_karsilastirma.png`.
4. **Örnek röntgenler → `sunum/ornekler/` (isteğe bağlı):** demoda tıklanarak denenecek 4-6 röntgen.
   Doğrulama setinden normal, bakteriyel ve viral örnekler seçin.

Model dosyaları ve örnek röntgenler GitHub'a yüklenmez (`.gitignore`).

## Sonuçları güncelleme

Sayılar `index.html` içindeki `DATA` bloğundadır. Test ve ablasyon sonuçları gelince
`test: null` ve `ablation: null` satırlarını oradaki örneğe göre doldurun; sayfa tabloları kendisi çizer.
Eşikler değişirse `server.py` içindeki `MODELS` sözlüğünü de güncelleyin.
