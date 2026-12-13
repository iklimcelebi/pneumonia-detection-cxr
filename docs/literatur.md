# Literatür Taraması

Raporun "İlgili Çalışmalar" bölümü için taslak. Sayılar makalelerin kendi raporladığı değerlerdir; farklı veri bölünmeleri ve metrikler kullanıldığı için doğrudan karşılaştırılamazlar.

> Not: Kermany ve ark. (2018) makalesinin göğüs röntgeni sonuçlarına erişilemediği için bu çalışma yalnızca veri setinin kaynağı ve yöntemi için anılmış, sayısal sonuç verilmemiştir. Stephen ve ark. (2019) değerleri birden fazla ikincil kaynakla tutarlıdır.

## Özet tablo

| Çalışma | Veri seti | Model | Bölünme | Sonuç (normal / zatürre) | Bizim çalışmayla ilişkisi |
|---|---|---|---|---|---|
| Rajpurkar ve ark. (2017), **CheXNet** | ChestX-ray14 (112.120 yetişkin röntgeni, 14 hastalık) | DenseNet-121 (121 katman) | 420 görüntülük test seti, 4 radyolog etiketledi | F1 = 0,435 (radyolog ortalaması 0,387) | DenseNet121 seçimimizin dayanağı; sınıf aktivasyon haritası (CAM) ile açıklanabilirlik |
| Kermany ve ark. (2018) | **Bizim veri setimiz** (çocuk göğüs röntgenleri) | InceptionV3, ImageNet'ten transfer öğrenme | Hazır train / test klasörleri | Normal / zatürre ve bakteriyel / viral ayrımı yapıldı (sayılar burada verilmedi) | Veri setinin kaynağı; transfer öğrenmenin bu veride işe yaradığını gösteren ilk çalışma |
| Stephen ve ark. (2019) | Bizim veri setimiz (5.856 görüntü) | Sıfırdan eğitilmiş basit CNN | Tüm veri birleştirilip 3.722 eğitim / 2.134 doğrulama olarak yeniden bölündü | Doğrulama doğruluğu %93,73 (eğitim %95,31) | Baseline CNN'imize benzer yaklaşım; ayrı test seti yok |
| Rahman ve ark. (2020) | Bizim veri setimiz (5.247 görüntü) | AlexNet, ResNet18, **DenseNet201**, SqueezeNet | 5 katlı çapraz doğrulama; döndürme, ölçekleme, kaydırma ile augmentation | DenseNet201: doğruluk %98, precision %97, recall %99. Bakteriyel / viral: doğruluk %95 | Transfer öğrenme karşılaştırması; bakteriyel / viral ayrımının daha zor olduğunu gösteriyor |
| Zech ve ark. (2018) | 3 hastaneden 158.323 röntgen (NIH, Mount Sinai, Indiana) | DenseNet-121 tabanlı CNN | Hastaneler arası (dış) test | 5 karşılaştırmanın 3'ünde dış hastane başarımı anlamlı düşük; model hastaneyi %99,95 doğrulukla tanıyabiliyor | Kestirme öğrenme (shortcut) riski; Grad-CAM ve NORMAL2 analizimizin gerekçesi |

## Çalışmaların kısa özetleri

**CheXNet (Rajpurkar ve ark., 2017).** 121 katmanlı bir DenseNet, 14 hastalık etiketli ChestX-ray14 veri setiyle eğitilmiş ve zatürre tespitinde dört radyoloğun ortalamasını F1 ölçütünde geçmiştir (0,435'e karşı 0,387). Model kararını sınıf aktivasyon haritalarıyla görselleştirir. Bizim çalışmamızla iki bağlantısı var: DenseNet121'i karşılaştırmaya dahil etmemizin dayanağıdır ve açıklanabilirlik için ısı haritası kullanma fikrinin klinik görüntülemedeki öncülüdür. Ancak yetişkin röntgenleri ve çok etiketli bir görev kullandığı için sayıları bizimkiyle doğrudan karşılaştırılamaz.

**Kermany ve ark. (2018).** Kullandığımız Kaggle veri setini yayımlayan çalışmadır. Guangzhou Kadın ve Çocuk Sağlığı Merkezi'nde 1-5 yaş arası çocuklardan alınan röntgenlerde, ImageNet üzerinde önceden eğitilmiş InceptionV3 ağını transfer öğrenmeyle uyarlamıştır. Asıl olarak retina (OCT) görüntüleri için geliştirilen yöntemin göğüs röntgenlerine de uygulanabildiğini göstermiş; normal / zatürre ve bakteriyel / viral zatürre ayrımı yapmıştır.

**Stephen ve ark. (2019).** Aynı veri setinde sıfırdan eğitilmiş basit bir CNN ile %93,73 doğrulama doğruluğu raporlar. Veriyi eğitim ve doğrulama olarak yeniden bölmüş, ayrı bir test seti kullanmamıştır. Bu nedenle sonuç, modelin hiç görmediği veride nasıl performans göstereceğini tam yansıtmayabilir.

**Rahman ve ark. (2020).** Dört ön-eğitimli CNN'i aynı veri setinde karşılaştırmış, en iyi sonucu DenseNet201 ile almıştır. Normal / zatürre ayrımında %98 doğruluk ve %99 recall, bakteriyel / viral ayrımında ise %95 doğruluk raporlar. Viral / bakteriyel ayrımının normal / zatürre ayrımından daha zor olması, bizim baseline modelimizde viral zatürrenin daha sık kaçırılması bulgusuyla uyumludur.

**Zech ve ark. (2018).** Üç hastaneden toplanan röntgenlerle eğitilen CNN'lerin, eğitimde görmedikleri hastanelerin verisinde anlamlı derecede daha kötü performans gösterdiğini bulmuştur. Modeller, görüntünün hangi hastaneden geldiğini neredeyse kusursuz biçimde tanıyabilmiş ve bu bilgiyi zatürre tahmininde bir kestirme olarak kullanabilmiştir. Bu çalışma, yüksek doğruluk sayılarının kendi başına yeterli olmadığını gösterir. Bizim çalışmamızda Grad-CAM, kapatma testi ve NORMAL2 alt grup analizinin gerekçesi budur.

## Literatürden çıkan ve raporda kullanılabilecek noktalar

1. **Transfer öğrenme bu veri setinde standart yaklaşımdır.** ImageNet ile ön-eğitilmiş ağlar (InceptionV3, DenseNet) sıfırdan eğitilen ağlardan genellikle daha iyi sonuç verir. Bu, baseline'a ek olarak üç transfer modelini denememizin gerekçesidir.
2. **Bölünme yöntemi sonuçları büyük ölçüde etkiler.** İncelenen çalışmaların bir kısmı hazır test klasörü yerine veriyi yeniden bölmüş ve bölünmenin hasta bazlı yapılıp yapılmadığını belirtmemiştir. Aynı hastanın görüntüleri hem eğitimde hem değerlendirmede yer alırsa sonuçlar olduğundan iyi görünebilir. Bizim çalışmamızda doğrulama seti hasta numarasına göre ayrılmış, test klasörüne yalnızca en sonda bir kez dokunulmuştur.
3. **Yüksek doğruluk, doğru nedenle öğrenildiği anlamına gelmez** (Zech ve ark., 2018). Bu yüzden yalnızca metrik raporlamak yerine Grad-CAM ve alt grup analizi yapılmıştır.
4. **Bakteriyel / viral ayrımı daha zordur** (Rahman ve ark., 2020: normal / zatürre için %98, bakteriyel / viral için %95 doğruluk). Bizim alt grup bulgumuz (viral %4,9 / bakteriyel %0,8 kaçırma oranı) bu gözlemle tutarlıdır.

## Kaynakça

- Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., ... Ng, A. Y. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. *arXiv:1711.05225*. https://arxiv.org/abs/1711.05225
- Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C. S., Liang, H., Baxter, S. L., ... Zhang, K. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell, 172*(5), 1122-1131. https://doi.org/10.1016/j.cell.2018.02.010
- Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. *PLOS Medicine, 15*(11), e1002683. https://doi.org/10.1371/journal.pmed.1002683
- Stephen, O., Sain, M., Maduh, U. J., & Jeong, D.-U. (2019). An efficient deep learning approach to pneumonia classification in healthcare. *Journal of Healthcare Engineering, 2019*, 4180949. https://doi.org/10.1155/2019/4180949
- Rahman, T., Chowdhury, M. E. H., Khandakar, A., Islam, K. R., Islam, K. F., Mahbub, Z. B., Kadir, M. A., & Kashem, S. (2020). Transfer learning with deep convolutional neural network (CNN) for pneumonia detection using chest X-ray. *Applied Sciences, 10*(9), 3233. https://doi.org/10.3390/app10093233

**Yöntem bölümü için (kullanılan mimariler ve Grad-CAM):**

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*, 770-778. (ResNet)
- Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *CVPR*, 4700-4708. (DenseNet)
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 6105-6114.
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 618-626.
