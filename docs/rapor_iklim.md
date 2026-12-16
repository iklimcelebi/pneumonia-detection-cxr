# Rapor bölümleri: İklim (taslak)

> **Kullanım:** Bu metin rapora kopyalanacak taslaktır. Önerilen rapor yapısı: 1 Giriş (ortak) · 2 İlgili Çalışmalar (İklim) · 3 Veri Seti (Beyza) · 4 Yöntem (Beyza) · 5 Sonuçlar (İklim) · 6 Tartışma (İklim) · 7 Sınırlılıklar (İklim) · 8 Sonuç (ortak) · Kaynakça.
> `[TEST: ...]` ile işaretli yerler test seti çalıştırıldıktan sonra doldurulacak. `[Şekil: dosya]` ile işaretli görseller Drive'daki `pneumonia/results/` klasöründedir.

---

## 2. İlgili Çalışmalar

Göğüs röntgeninden zatürre tespiti, derin öğrenmenin tıbbi görüntülemedeki en çok çalışılan uygulamalarından biridir. Bu alandaki en bilinen çalışmalardan biri olan CheXNet (Rajpurkar ve ark., 2017), 121 katmanlı bir DenseNet'i 14 hastalık etiketi taşıyan 112.120 yetişkin göğüs röntgeninden oluşan ChestX-ray14 veri setiyle eğitmiştir. Model, zatürre tespitinde dört radyoloğun ortalamasını F1 ölçütünde geçmiştir (0,435'e karşı 0,387). Çalışma, modelin kararını sınıf aktivasyon haritalarıyla görselleştirerek açıklanabilirliğin klinik görüntülemedeki önemine de dikkat çekmiştir.

Bu projede kullanılan veri seti Kermany ve ark. (2018) tarafından yayımlanmıştır. Yazarlar, 1-5 yaş arası çocuklardan alınan göğüs röntgenlerinde ImageNet ile ön-eğitilmiş InceptionV3 ağını transfer öğrenmeyle uyarlamış; normal / zatürre ve bakteriyel / viral zatürre ayrımı yapmıştır. Aynı veri seti üzerinde sonraki çalışmalar farklı yaklaşımlar denemiştir. Stephen ve ark. (2019) sıfırdan eğitilen basit bir evrişimli sinir ağı (CNN) ile %93,73 doğrulama doğruluğu raporlamıştır. Rahman ve ark. (2020) ise dört ön-eğitimli ağı (AlexNet, ResNet18, DenseNet201, SqueezeNet) karşılaştırmış ve en iyi sonucu DenseNet201 ile almıştır: normal / zatürre ayrımında %98, bakteriyel / viral ayrımında %95 doğruluk. Bu çalışmalar, ImageNet ile ön-eğitilmiş ağların bu veri setinde sıfırdan eğitilen ağlardan daha iyi sonuç verdiğini ve viral / bakteriyel ayrımının normal / zatürre ayrımından daha zor olduğunu göstermektedir.

Bu çalışmaların sonuçları doğrudan karşılaştırılamaz, çünkü veriyi farklı biçimlerde bölmüşlerdir. Örneğin Stephen ve ark. (2019) tüm veriyi birleştirip yalnızca eğitim ve doğrulama olarak yeniden bölmüş, ayrı bir test seti kullanmamıştır. İncelenen çalışmalarda bölünmenin hasta bazlı yapılıp yapılmadığı açıkça belirtilmemiştir. Aynı hastanın görüntüleri hem eğitimde hem değerlendirmede bulunursa model başarısı olduğundan yüksek görünebilir. Bu nedenle bu projede doğrulama seti hasta numarasına göre ayrılmış, test setine ise yalnızca en sonda bir kez başvurulmuştur.

Yüksek doğruluk değerleri, modelin doğru nedenlerle karar verdiğini tek başına göstermez. Zech ve ark. (2018), üç hastaneden toplanan 158.323 röntgenle eğitilen CNN'lerin, eğitimde görmedikleri hastanelerin verisinde beş karşılaştırmanın üçünde anlamlı derecede kötü sonuç verdiğini bulmuştur. Modeller görüntünün hangi hastaneden geldiğini neredeyse kusursuz biçimde (%99,95) tanıyabilmiş ve bu bilgiyi zatürre tahmininde bir kestirme olarak kullanabilmiştir. Bu bulgu, bu projede yalnızca metrik raporlamakla yetinilmeyip Grad-CAM (Selvaraju ve ark., 2017), kapatma testi ve alt grup analizi yapılmasının temel gerekçesidir.

---

## 5. Sonuçlar

### 5.1 Değerlendirme yöntemi

Tüm modeller aynı hasta bazlı doğrulama setinde (790 görüntü: 203 normal, 587 zatürre; 430 hasta) değerlendirilmiştir. Pozitif sınıf zatürre (PNEUMONIA) olarak alınmış; precision, recall ve F1 bu sınıf için hesaplanmıştır. Sınıflar dengesiz olduğundan (zatürre ≈ normalin 3 katı) yalnızca doğruluk (accuracy) yeterli görülmemiş, F1 ve ROC eğrisi altındaki alan (ROC-AUC) da raporlanmıştır.

Modeller sınıf ağırlıklı kayıp fonksiyonuyla eğitildiğinden çıkış olasılıkları normal sınıfa doğru kayabilir. Bu nedenle her model için karar eşiği sabit 0,5 yerine doğrulama setinde zatürre sınıfının F1 değerini en yükselten değer olarak seçilmiştir (0,05-0,95 aralığında 0,01 adımla). Test seti eşik ve model seçiminde kullanılmamıştır.

Modelin kararlarını açıklamak için Grad-CAM (Selvaraju ve ark., 2017) uygulanmıştır. Isı haritaları zatürre sınıfı için, her mimarinin son evrişim bloğundan üretilmiştir: ResNet50'de `layer4`, DenseNet121'de `denseblock4`, EfficientNet-B0'da son özellik bloğu, baseline CNN'de son evrişim bloğu. Her harita kendi içinde 0-1 aralığına ölçeklendiğinden düşük olasılıklı bir görüntüde de kırmızı bölge görülebilir; bu bölge güçlü bir kanıt değil, o görüntüdeki en güçlü sinyaldir.

Grad-CAM'e ek olarak iki nicel analiz yapılmıştır:
- **Kapatma testi:** Görüntünün bir kenar şeridi (%15) siyahla kapatılarak tahminlerin ne kadar değiştiği ölçülmüştür.
- **Alt grup analizi:** Normal görüntüler dosya adı önekine göre `IM` ve `NORMAL2`, zatürre görüntüleri ise bakteriyel ve viral olarak gruplanmış; gruplar arası hata oranları Fisher kesin testiyle karşılaştırılmıştır.

### 5.2 Doğrulama sonuçları

**Tablo 5.1.** Dört modelin hasta bazlı doğrulama setindeki sonuçları (her model kendi eşiğiyle).

| Model | Eşik | Accuracy | Precision | Recall | F1 | ROC-AUC | Hata sayısı | Eğitim süresi |
|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 0,19 | 0,952 | 0,958 | 0,978 | 0,968 | 0,988 | 38 | 38,5 dk\* |
| ResNet50 | 0,45 | **0,986** | **0,992** | **0,990** | **0,991** | 0,997 | **11** | 9,4 dk |
| DenseNet121 | 0,11 | 0,976 | 0,980 | 0,988 | 0,984 | **0,997** | 19 | 12,4 dk |
| EfficientNet-B0 | 0,17 | 0,981 | 0,985 | **0,990** | 0,987 | 0,996 | 15 | 9,7 dk |

\* `[BEYZA'YA SORULDU: Baseline, görüntü önbelleği eklenmeden önce eğitildiyse süreler aynı koşullarda ölçülmemiştir; dipnot buna göre güncellenecek.]`

`[Şekil 5.1: karsilastirma/roc_karsilastirma.png — dört modelin ROC eğrileri]`

Üç transfer öğrenme modeli de baseline CNN'den belirgin biçimde daha iyi sonuç vermiştir: hata sayısı 38'den 11-19'a inmiştir. En yüksek F1 (0,991) ve precision (0,992) değerlerine ResNet50 ulaşmış, 790 doğrulama görüntüsünün yalnızca 11'inde hata yapmıştır. ResNet50'nin karar eşiği (0,45) 0,5'e en yakın olan eşiktir; bu, modelin olasılıklarının daha dengeli olduğunu ve eşikteki küçük değişikliklere daha az duyarlı olduğunu gösterir. Bu nedenlerle ResNet50 final model olarak seçilmiş ve ablasyon deneyleri bu model üzerinde yapılmıştır. Transfer modelleri arasındaki F1 farklarının (0,984-0,991) yalnızca birkaç görüntüye karşılık geldiği ve küçük olduğu belirtilmelidir.

### 5.3 Test seti sonuçları

`[TEST: Model seçimi tamamlandıktan sonra dört model test setinde (624 görüntü: 234 normal, 390 zatürre) tek seferde değerlendirilecek. Buraya Tablo 5.2 (test metrikleri), ResNet50'nin karışıklık matrisi ve ROC eğrisi gelecek. Doğrulama ile test arasındaki fark yorumlanacak.]`

### 5.4 Ablasyon sonuçları

`[BEYZA: 06_ablasyon sonuçları (augmentation açık/kapalı, sınıf ağırlığı açık/kapalı, öğrenme oranı) buraya tablolanacak.]`

### 5.5 Alt grup analizi

**Tablo 5.3.** Alt gruplara göre hata sayıları (doğrulama seti). Normal gruplarda hata = yanlış alarm, zatürre gruplarında hata = kaçırılan zatürre.

| Grup | n | Baseline | ResNet50 | DenseNet121 | EfficientNet-B0 |
|---|---|---|---|---|---|
| Normal: IM | 95 | 5 (%5,3) | 0 | 0 | 0 |
| Normal: NORMAL2 | 108 | 20 (%18,5) | 5 (%4,6) | 12 (%11,1) | 9 (%8,3) |
| Zatürre: bakteriyel | 382 | 3 (%0,8) | 0 | 1 (%0,3) | 1 (%0,3) |
| Zatürre: viral | 205 | 10 (%4,9) | 6 (%2,9) | 6 (%2,9) | 5 (%2,4) |

İki tutarlı örüntü gözlenmiştir:

1. **Yanlış alarmlar NORMAL2 grubunda yoğunlaşmaktadır.** Baseline modelde NORMAL2 grubundaki yanlış alarm oranı (%18,5) diğer normal görüntülerin (%5,3) yaklaşık 3,5 katıdır (Fisher kesin testi, p = 0,005). Transfer modellerinde IM grubundaki yanlış alarmlar tamamen ortadan kalkmış, ancak üç modelin de yanlış alarmlarının tamamı NORMAL2 grubundan gelmiştir. Fark DenseNet121 (p < 0,001) ve EfficientNet-B0'da (p = 0,004) anlamlı, ResNet50'de sınırda anlamlıdır (p = 0,06; yalnızca 5 hata).
2. **Viral zatürre daha sık kaçırılmaktadır.** Baseline modelde viral zatürrelerin %4,9'u, bakteriyel zatürrelerin %0,8'i kaçırılmıştır (p = 0,002). ResNet50 bakteriyel zatürrelerin tamamını doğru sınıflandırırken viral zatürrelerin %2,9'unu kaçırmıştır (p = 0,002).

### 5.6 Grad-CAM ve kapatma testi

`[Şekil 5.2: baseline_gradcam_grid.png — baseline modelin doğru ve yanlış tahminlerinden örnekler]`

Baseline modelde ısı haritalarının görüntü köşelerindeki "R" işaretleri ve yazılar üzerinde yoğunlaşmadığı görülmüştür. Ancak modelin dikkati büyük ölçüde mediasten (kalp ve orta hat) ile diyafram altı bölgede toplanmakta, zatürre bulgularının görüldüğü akciğer alanları daha zayıf vurgulanmaktadır. Haritaların önemli bir kısmında görüntünün alt kenarında yatay bir yoğunlaşma bulunmaktadır.

Bu yoğunlaşmanın modelin kararını etkileyip etkilemediği kapatma testiyle sınanmıştır (Tablo 5.4). Görüntünün alt %15'i kapatıldığında F1 değişmemiş (0,968 → 0,972) ve tahminlerin yalnızca %1,9'u değişmiştir. Kontrol olarak üst %15 kapatıldığında değişen tahmin oranı (%3,7) daha yüksek olmuştur. Buna göre alt kenardaki yoğunlaşma modelin kararında belirleyici değildir ve büyük olasılıkla Grad-CAM'in bir yan etkisidir.

**Tablo 5.4.** Kapatma testi (baseline, doğrulama seti, eşik 0,19).

| Kapatılan bölge | F1 | Recall | Ortalama olasılık değişimi | Değişen tahmin |
|---|---|---|---|---|
| Yok (orijinal) | 0,968 | 0,978 | — | — |
| Alt %15 | 0,972 | 0,976 | 0,030 | 15 (%1,9) |
| Üst %15 (kontrol) | 0,960 | 0,988 | 0,054 | 29 (%3,7) |

`[Şekil 5.3: karsilastirma/gradcam_karsilastirma.png — aynı röntgenlerde dört modelin Grad-CAM haritası]`

Şekil 5.3'te baseline modelin yanlış sınıflandırdığı iki NORMAL2 ve iki viral zatürre görüntüsü ile doğru sınıflandırdığı birer normal ve bakteriyel zatürre görüntüsü, dört modelde karşılaştırılmıştır. Baseline modelin kaçırdığı iki viral zatürre görüntüsünü üç transfer modeli de doğru sınıflandırmıştır. ResNet50'nin ısı haritaları akciğer alanlarında daha fazla yoğunlaşmaktadır; viral zatürre örneklerinden birinde her iki akciğerde de işaretlenmiş bölgeler vardır. DenseNet121'in haritaları göğüs ortasına yayılmakta, EfficientNet-B0'ın haritaları ise sıklıkla akciğer dışında kalan üst göğüs ve boyun bölgesine odaklanmaktadır. Hiçbir modelde "R" işaretine odaklanma görülmemiştir. Bu gözlemler az sayıda örneğe dayanan niteliksel bulgulardır.

---

## 6. Tartışma

**Transfer öğrenmenin katkısı.** ImageNet ile ön-eğitilmiş üç modelin de baseline CNN'den belirgin biçimde iyi sonuç vermesi (F1 0,968'e karşı 0,984-0,991), yaklaşık 4.400 eğitim görüntüsünün sıfırdan eğitilen bir ağ için sınırlı olduğunu ve genel görsel özelliklerin röntgen görüntülerine iyi aktarılabildiğini göstermektedir. Bu sonuç, aynı veri setindeki önceki çalışmalarla uyumludur (Kermany ve ark., 2018; Rahman ve ark., 2020). Transfer modelleri arasındaki farklar ise küçüktür. Doğrulama seti 790 görüntüden oluştuğu ve modeller tek bir tohum değeriyle eğitildiği için bu farkların farklı bir bölünmede veya tekrarlı eğitimde korunup korunmayacağı belirsizdir. ResNet50'nin seçiminde F1'in yanında eşiğin kararlılığı ve eğitim süresi de dikkate alınmıştır.

**Eşik seçimi ve klinik öncelik.** Baseline, DenseNet121 ve EfficientNet-B0'da en iyi eşik 0,11-0,19 aralığında çıkmıştır. Bu, sınıf ağırlıklı eğitimin model olasılıklarını normal sınıfa doğru kaydırdığını gösterir. Düşük eşik, zatürreyi kaçırmamayı (recall) öne çıkarırken daha fazla yanlış alarma yol açar. Tarama amaçlı bir sistemde zatürreyi kaçırmak, yanlış alarmdan daha maliyetli olduğu için bu denge kabul edilebilir. ResNet50 ise 0,45 eşikle hem yüksek recall (0,990) hem yüksek precision (0,992) elde etmiştir.

**Veri kaynağına bağlı yanlılık.** Alt grup analizinin en önemli bulgusu, yanlış alarmların NORMAL2 önekli görüntülerde yoğunlaşmasıdır. Bu örüntü dört farklı mimaride de gözlenmiştir; transfer modellerinde diğer normal görüntülerde hiç yanlış alarm yoktur. Farklı modellerde tutarlı biçimde ortaya çıkması, nedenin belirli bir mimariden çok verinin kendisinde olduğunu düşündürmektedir. Veri setinin açıklamasında bu grubun kaynağı belirtilmemektedir. Bu nedenle kesin bir neden ileri sürülemez; ancak farklı bir çekim dönemi, cihaz veya ön işleme gibi bir farklılık olası açıklamalardır. Bu bulgu, Zech ve ark.'nın (2018) modellerin görüntünün kaynağına ilişkin ipuçlarını öğrenebildiği yönündeki gözlemiyle uyumludur ve sistemin farklı bir hastanenin verisinde daha düşük başarı gösterebileceğine işaret etmektedir.

**Viral zatürrenin zorluğu.** Tüm modellerde kaçırılan zatürrelerin çoğu viral zatürredir. Viral zatürre röntgende genellikle daha silik ve yaygın bulgular verirken bakteriyel zatürre çoğunlukla belirgin, yoğun gölgelenmelerle kendini gösterir. Rahman ve ark.'nın (2020) bakteriyel / viral ayrımında normal / zatürre ayrımına göre daha düşük doğruluk bulması da bu zorluğa işaret etmektedir.

**Açıklanabilirlik.** Grad-CAM ve kapatma testi, modellerin görüntü köşelerindeki "R" işaretleri gibi bariz kestirmelere dayanmadığını göstermiştir. Bununla birlikte yüksek doğruluk, modelin anatomik olarak anlamlı bölgelere baktığı anlamına gelmemektedir: EfficientNet-B0, ResNet50'ye yakın bir F1 değerine sahip olduğu hâlde dikkatini sık sık akciğer dışındaki bölgelere yöneltmiştir. Bu durum, model seçiminde yalnızca metriklere değil açıklanabilirlik analizine de bakılmasının önemini göstermektedir.

`[TEST: Test sonuçları geldiğinde doğrulama ile test arasındaki fark burada tartışılacak.]`

---

## 7. Sınırlılıklar

1. **Bu sistem tıbbi teşhis aracı değildir.** Yalnızca eğitim amacıyla geliştirilmiştir ve klinik kullanım için doğrulanmamıştır.
2. **Tek veri seti, tek merkez.** Modeller yalnızca bir merkezden alınmış, 1-5 yaş arası çocuk hastalara ait göğüs röntgenleriyle eğitilmiş ve değerlendirilmiştir. Yetişkin hastalarda veya farklı hastanelerin görüntülerinde başarı düşebilir (Zech ve ark., 2018).
3. **Veri kaynağına bağlı yanlılık.** NORMAL2 grubundaki yüksek yanlış alarm oranının nedeni bilinmemektedir. Modelin bu gruba özgü görüntü özelliklerinden etkilendiği dışlanamamaktadır.
4. **Etiketlerin doğruluğu.** Etiketler veri setinde verildiği gibi kullanılmış, bağımsız bir radyolog tarafından yeniden doğrulanmamıştır.
5. **Sınırlı istatistiksel güç.** Doğrulama seti 790 görüntüden oluşmaktadır. Modeller tek bir tohum değeriyle eğitilmiş, sonuçlar için güven aralığı hesaplanmamıştır. Transfer modelleri arasındaki küçük farklar bu nedenle temkinle yorumlanmalıdır.
6. **Açıklanabilirliğin sınırları.** Grad-CAM haritaları kaba çözünürlüklü bir katmandan büyütülerek üretilir ve yalnızca niteliksel bilgi verir. Lezyon konumlarını gösteren uzman işaretlemesi olmadığı için modelin doğru bölgeye baktığı nicel olarak doğrulanamamıştır.
7. **Eğitim süresi karşılaştırması.** `[BEYZA'NIN CEVABINA GÖRE: Baseline modelin eğitim süresi, transfer modellerinden farklı veri yükleme koşullarında ölçülmüştür.]`
8. **Görev kapsamı.** Sistem yalnızca normal / zatürre ayrımı yapar. Bakteriyel / viral ayrımı veya diğer akciğer hastalıkları kapsam dışındadır. Görüntüler 224×224 piksele küçültüldüğü için ince ayrıntılar kaybolabilir.

---

## Kaynakça (İklim'in bölümlerinde kullanılanlar)

- Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C. S., Liang, H., Baxter, S. L., ... Zhang, K. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell, 172*(5), 1122-1131. https://doi.org/10.1016/j.cell.2018.02.010
- Rahman, T., Chowdhury, M. E. H., Khandakar, A., Islam, K. R., Islam, K. F., Mahbub, Z. B., Kadir, M. A., & Kashem, S. (2020). Transfer learning with deep convolutional neural network (CNN) for pneumonia detection using chest X-ray. *Applied Sciences, 10*(9), 3233. https://doi.org/10.3390/app10093233
- Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., ... Ng, A. Y. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. *arXiv:1711.05225*. https://arxiv.org/abs/1711.05225
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 618-626.
- Stephen, O., Sain, M., Maduh, U. J., & Jeong, D.-U. (2019). An efficient deep learning approach to pneumonia classification in healthcare. *Journal of Healthcare Engineering, 2019*, 4180949. https://doi.org/10.1155/2019/4180949
- Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. *PLOS Medicine, 15*(11), e1002683. https://doi.org/10.1371/journal.pmed.1002683
