# Rapor bölümleri: İklim (taslak)

> **Kullanım:** Bu metin rapora kopyalanacak taslaktır. Önerilen rapor yapısı: 1 Giriş (ortak) · 2 İlgili Çalışmalar (İklim) · 3 Veri Seti (Beyza) · 4 Yöntem (Beyza) · 5 Sonuçlar (İklim) · 6 Tartışma (İklim) · 7 Sınırlılıklar (İklim) · 8 Sonuç (ortak) · Kaynakça.
> `[Şekil: dosya]` ile işaretli görseller Drive'daki `pneumonia/results/` klasöründedir.

---

## 2. İlgili Çalışmalar

Göğüs röntgeninden zatürre tespiti, derin öğrenmenin tıbbi görüntülemedeki en çok çalışılan uygulamalarından biridir. Bu alandaki en bilinen çalışmalardan biri olan CheXNet (Rajpurkar ve ark., 2017), 121 katmanlı bir DenseNet'i 14 hastalık etiketi taşıyan 112.120 yetişkin göğüs röntgeninden oluşan ChestX-ray14 veri setiyle eğitmiştir. Model, zatürre tespitinde dört radyoloğun ortalamasını F1 ölçütünde geçmiştir (0,435'e karşı 0,387). Çalışma, modelin kararını sınıf aktivasyon haritalarıyla görselleştirerek açıklanabilirliğin klinik görüntülemedeki önemine de dikkat çekmiştir.

Bu projede kullanılan veri seti Kermany ve ark. (2018) tarafından yayımlanmıştır. Yazarlar, 1-5 yaş arası çocuklardan alınan göğüs röntgenlerinde ImageNet ile ön-eğitilmiş InceptionV3 ağını transfer öğrenmeyle uyarlamış; normal / zatürre ve bakteriyel / viral zatürre ayrımı yapmıştır. Aynı veri seti üzerinde sonraki çalışmalar farklı yaklaşımlar denemiştir. Stephen ve ark. (2019) sıfırdan eğitilen basit bir evrişimli sinir ağı (CNN) ile %93,73 doğrulama doğruluğu raporlamıştır. Rahman ve ark. (2020) ise dört ön-eğitimli ağı (AlexNet, ResNet18, DenseNet201, SqueezeNet) karşılaştırmış ve en iyi sonucu DenseNet201 ile almıştır: normal / zatürre ayrımında %98, bakteriyel / viral ayrımında %95 doğruluk. Bu çalışmalar, ImageNet ile ön-eğitilmiş ağların bu veri setinde sıfırdan eğitilen ağlardan daha iyi sonuç verdiğini ve viral / bakteriyel ayrımının normal / zatürre ayrımından daha zor olduğunu göstermektedir.

Bu çalışmaların sonuçları doğrudan karşılaştırılamaz, çünkü veriyi farklı biçimlerde bölmüşlerdir. Örneğin Stephen ve ark. (2019) tüm veriyi birleştirip yalnızca eğitim ve doğrulama olarak yeniden bölmüş, ayrı bir test seti kullanmamıştır. İncelenen çalışmalarda bölünmenin hasta bazlı yapılıp yapılmadığı açıkça belirtilmemiştir. Aynı hastanın görüntüleri hem eğitimde hem değerlendirmede bulunursa model başarısı olduğundan yüksek görünebilir. Bu nedenle bu projede doğrulama seti hasta numarasına göre ayrılmış, test seti model ve eşik seçiminde kullanılmamış, nicel değerlendirme en sonda bir kez yapılmıştır.

Yüksek doğruluk değerleri, modelin doğru nedenlerle karar verdiğini tek başına göstermez. Zech ve ark. (2018), üç hastaneden toplanan 158.323 röntgenle eğitilen CNN'lerin, eğitimde görmedikleri hastanelerin verisinde beş karşılaştırmanın üçünde anlamlı derecede kötü sonuç verdiğini bulmuştur. Modeller görüntünün hangi hastaneden geldiğini neredeyse kusursuz biçimde (%99,95) tanıyabilmiş ve bu bilgiyi zatürre tahmininde bir kestirme olarak kullanabilmiştir. Bu bulgu, bu projede yalnızca metrik raporlamakla yetinilmeyip Grad-CAM (Selvaraju ve ark., 2017), kapatma testi ve alt grup analizi yapılmasının temel gerekçesidir.

---

## 5. Sonuçlar

### 5.1 Değerlendirme yöntemi

Tüm modeller aynı hasta bazlı doğrulama setinde (790 görüntü: 203 normal, 587 zatürre; 430 hasta) değerlendirilmiştir. Pozitif sınıf zatürre (PNEUMONIA) olarak alınmış; precision, recall ve F1 bu sınıf için hesaplanmıştır. Sınıflar dengesiz olduğundan (zatürre ≈ normalin 3 katı) yalnızca doğruluk (accuracy) yeterli görülmemiş, F1 ve ROC eğrisi altındaki alan (ROC-AUC) da raporlanmıştır.

Modellerin ürettiği olasılıklar iyi kalibre olmayabileceğinden en uygun karar eşiği her zaman 0,5 değildir. Bu nedenle her model için karar eşiği sabit 0,5 yerine doğrulama setinde zatürre sınıfının F1 değerini en yükselten değer olarak seçilmiştir (0,05-0,95 aralığında 0,01 adımla). Test seti eşik ve model seçiminde kullanılmamıştır.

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

\* Baseline CNN, görüntü önbelleği eklenmeden önce eğitilmiştir; görüntüler her epoch'ta orijinal çözünürlüklerinden okunup küçültüldüğünden eğitim süresi transfer öğrenme modelleriyle aynı koşullarda ölçülmemiştir ve doğrudan karşılaştırılamaz.

`[Şekil 5.1: karsilastirma/roc_karsilastirma.png — dört modelin ROC eğrileri]`

Üç transfer öğrenme modeli de baseline CNN'den belirgin biçimde daha iyi sonuç vermiştir: hata sayısı 38'den 11-19'a inmiştir. En yüksek F1 (0,991) ve precision (0,992) değerlerine ResNet50 ulaşmış, 790 doğrulama görüntüsünün yalnızca 11'inde hata yapmıştır. ResNet50, doğrulama F1 ölçütüne göre final model olarak seçilmiş ve ablasyon deneyleri bu model üzerinde yapılmıştır. Transfer modelleri arasındaki F1 farklarının (0,984-0,991) yalnızca birkaç görüntüye karşılık geldiği ve küçük olduğu belirtilmelidir.

### 5.3 Test seti sonuçları

Model seçimi ve eşikler dondurulduktan sonra dört model test setinde (624 görüntü: 234 normal, 390 zatürre) tek seferde değerlendirilmiştir. Her model doğrulama setinde seçilen kendi eşiğiyle kullanılmış, sonuçlar görüldükten sonra hiçbir ayar değiştirilmemiştir. F1 için %95 güven aralığı, hastalar yeniden örneklenerek (hasta bazlı bootstrap, 2.000 tekrar) hesaplanmıştır.

**Tablo 5.2.** Dört modelin test setindeki sonuçları. Özgüllük: normal görüntülerin doğru sınıflandırılma oranı.

| Model | Eşik | Accuracy | Precision | Recall | Özgüllük | F1 (%95 GA) | ROC-AUC | Yanlış alarm | Kaçırılan zatürre | Hata |
|---|---|---|---|---|---|---|---|---|---|---|
| Baseline CNN | 0,19 | 0,867 | 0,830 | 0,990 | 0,662 | 0,903 (0,877-0,925) | 0,958 | 79 | 4 | 83 |
| **ResNet50 (final)** | 0,45 | **0,913** | **0,882** | 0,995 | **0,778** | **0,935** (0,913-0,953) | 0,982 | **52** | 2 | **54** |
| DenseNet121 | 0,11 | 0,880 | 0,840 | **0,997** | 0,684 | 0,912 (0,887-0,934) | **0,991** | 74 | **1** | 75 |
| EfficientNet-B0 | 0,17 | 0,897 | 0,861 | **0,997** | 0,731 | 0,924 (0,900-0,945) | 0,984 | 63 | **1** | 64 |

`[Şekil 5.2: test/resnet50_confusion_matrix.png — ResNet50'nin test setindeki karışıklık matrisi]`

`[Şekil 5.3: test/test_roc.png — dört modelin test setindeki ROC eğrileri]`

Final model ResNet50 test setinde 0,935 F1 ve 0,913 doğruluk elde etmiş, proje başında belirlenen F1 ≥ 0,90 hedefine ulaşmıştır. 390 zatürre görüntüsünün 388'ini yakalamış, buna karşılık 234 normal görüntünün 52'sini zatürre olarak sınıflandırmıştır.

**Test başarısı doğrulamanın altındadır ve fark yanlış alarmlardan kaynaklanmaktadır.** ResNet50'nin F1 değeri 0,991'den 0,935'e inmiştir. Recall düşmemiş (0,990 → 0,995), özgüllük ise 0,975'ten 0,778'e gerilemiştir. Aynı örüntü dört modelde de görülmektedir: özgüllük baseline'da 0,877'den 0,662'ye, DenseNet121'de 0,941'den 0,684'e, EfficientNet-B0'da 0,956'dan 0,731'e inmiştir (Fisher kesin testi, dört modelde de p < 0,001).

**Modellerin F1 sıralaması korunmuştur.** Doğrulamada olduğu gibi test setinde de en yüksek F1 ResNet50'ye aittir; onu EfficientNet-B0, DenseNet121 ve baseline izlemektedir. Ancak güven aralıkları kısmen örtüştüğünden modeller arasındaki farklar temkinle yorumlanmalıdır. En yüksek ROC-AUC (0,991) DenseNet121'e aittir; bu model görüntüleri iyi sıralamakta, fakat doğrulamada seçilen düşük eşiği (0,11) test setinde çok sayıda yanlış alarma yol açmaktadır.

### 5.4 Ablasyon sonuçları

Eğitim ayarlarının katkısını ölçmek için final model ResNet50, ayarlarından yalnızca biri değiştirilerek dört kez daha eğitilmiştir. Mimari, veri bölünmesi, seed (42) ve diğer tüm ayarlar referans modelle aynıdır. Her deneyde karar eşiği, referans modelde olduğu gibi doğrulama setinde F1'i en yükselten değer olarak seçilmiştir.

**Tablo 5.3:** Ablasyon deneyleri (doğrulama seti, 790 görüntü: 203 normal, 587 zatürre).

| Deney | Değişen ayar | Eşik | F1 | ΔF1 | Precision | Recall | ROC-AUC | Yanlış alarm | Kaçırılan zatürre | Epoch (en iyi / toplam) | Süre |
|---|---|---|---|---|---|---|---|---|---|---|---|
| **Referans** | — | 0,45 | **0,9906** | — | 0,992 | 0,990 | 0,997 | 5 | 6 | 10 / 16 | 9,4 dk |
| Augmentation kapalı | augmentation yok | 0,38 | 0,9932 | +0,0026 | 0,998 | 0,988 | 0,998 | 1 | 7 | 9 / 15 | 7,2 dk |
| Sınıf ağırlığı kapalı | ağırlıksız kayıp | 0,19 | 0,9873 | −0,0033 | 0,982 | 0,993 | 0,998 | 11 | 4 | 14 / 20 | 11,6 dk |
| Öğrenme oranı 1e-3 | 1e-4 → 1e-3 | 0,10 | 0,9856 | −0,0050 | 0,978 | 0,993 | 0,997 | 13 | 4 | 11 / 17 | 9,9 dk |
| Öğrenme oranı 1e-5 | 1e-4 → 1e-5 | 0,22 | 0,9821 | −0,0085 | 0,981 | 0,983 | 0,997 | 11 | 10 | 17 / 20 | 11,8 dk |

ΔF1: deneyin F1'i ile referansın F1'i arasındaki fark. F1 farkları küçük olduğu için dört basamakla verilmiştir.

`[Şekil 5.4: ablation_resnet50_val_loss.png — ablasyon deneylerinde epoch'a göre doğrulama kaybı]`

**En büyük etki öğrenme oranında görülmüştür.** Öğrenme oranı 1e-5'e düşürüldüğünde eğitim, erken durdurma devreye girmeden 20 epoch sınırında sona ermiştir. Doğrulama kaybı 0,45'ten yavaşça 0,08'e inmiş, ancak diğer deneylerin ulaştığı seviyeye (0,05-0,06) inememiştir; model bu sürede yeterince öğrenememiştir. Bu deney en düşük F1'e (0,982) ve en fazla hataya (21) sahiptir. 1e-3'te ise doğrulama kaybı en yüksek değerden başlamış (0,59) ve ilk sekiz epoch içinde iki kez daha sert sıçrama göstermiştir (0,37 ve 0,32). Referans modelde de tek bir sıçrama görülmekle birlikte (9. epoch, 0,29), 1e-3'teki eğitim belirgin biçimde daha kararsızdır; büyük adımlar ImageNet'ten aktarılan ağırlıkları bozmuş, model 17 hata yapmıştır. Kullanılan 1e-4 değeri iki uç arasında en iyi sonucu vermiştir.

**Sınıf ağırlığı yanlış alarmları azaltır.** Ağırlıksız kayıpla eğitilen model normal görüntülerde 11 yanlış alarm vermiştir; referans modelde bu sayı 5'tir. Eğitim setinde zatürre görüntüleri normallerin yaklaşık üç katı olduğundan, ağırlık kullanılmadığında model çoğunluk sınıfına kaymakta ve normal görüntüleri daha sık zatürre olarak sınıflandırmaktadır. Buna karşılık kaçırılan zatürre sayısı 6'dan 4'e inmiştir. Eşik ayarı bu farkı kapatamamıştır: doğrulamada seçilen eşikle bile yanlış alarm sayısı referans modelin iki katıdır ve F1, sabit 0,5 eşiğine göre yalnızca 0,9855'ten 0,9873'e çıkmıştır. Yani sınıf ağırlığının yerini eşik ayarı tutmamaktadır.

**Augmentation doğrulama setinde belirgin bir fayda göstermemiştir.** Augmentation kapatıldığında F1 0,991'den 0,993'e çıkmış, hata sayısı 11'den 8'e inmiştir. Ancak bu fark üç görüntüye karşılık gelir ve tek seed ile yapılan deneylerde rastgele dalgalanma sınırındadır. Ayrıca augmentation'ın asıl amacı, eğitimde görülmeyen çekim koşullarına (farklı pozisyon, pozlama, cihaz) genellemedir; eğitim setiyle aynı dağılımdan gelen doğrulama seti bu etkiyi ölçmek için uygun değildir. Augmentation kapalıyken eğitim kaybı neredeyse sıfıra inmiştir (yaklaşık 0,001); model eğitim görüntülerini ezberleme eğilimindedir, ancak bu durum doğrulama başarısını düşürmemiştir. Augmentation'ın gerçek katkısı, eğitimden farklı koşullarda çekilmiş görüntülerde ortaya çıkabilir.

**Ayarlar modelin ayırt etme gücünü değil, olasılık dengesini etkiler.** ROC-AUC tüm deneylerde 0,997-0,998 aralığındadır; yani beş model de zatürre ve normal görüntüleri neredeyse aynı başarıyla sıralamaktadır. Farklar, karar eşiği ve olasılıkların hangi sınıfa kaydığında ortaya çıkmaktadır. Eşiklerin 0,10 ile 0,45 arasında değişmesi de bunu göstermektedir.

**Test setinde kullanılacak model.** Ablasyon deneyleri model seçmek için değil, ayarların katkısını ölçmek için yapılmıştır. Test setinde hangi modelin kullanılacağı ablasyon sonuçları görülmeden önce belirlenmiş ve referans ResNet50 seçilmiştir. Augmentation kapalı modelin doğrulamadaki küçük üstünlüğü bu kararı değiştirmemiştir. Sonuçlara bakarak model değiştirmek, gürültü sınırındaki bir farka dayanarak seçim yapmak ve doğrulama setine aşırı uyum riskini artırmak anlamına gelirdi.

**Sınırlılık.** Her deney tek seed ile bir kez eğitilmiştir. F1'deki 0,005'in altındaki farklar (augmentation ve sınıf ağırlığı deneyleri) rastgele dalgalanmadan kaynaklanıyor olabilir; bu ayarlar için kesin bir sonuç çıkarmak birden fazla seed ile tekrarlanan deneyler gerektirir. Öğrenme oranı deneylerindeki farklar ise bu sınırın üzerindedir ve eğitim eğrileriyle de desteklenmektedir.

### 5.5 Alt grup analizi

**Tablo 5.4.** Alt gruplara göre hata sayıları (doğrulama seti). Normal gruplarda hata = yanlış alarm, zatürre gruplarında hata = kaçırılan zatürre.

| Grup | n | Baseline | ResNet50 | DenseNet121 | EfficientNet-B0 |
|---|---|---|---|---|---|
| Normal: IM | 95 | 5 (%5,3) | 0 | 0 | 0 |
| Normal: NORMAL2 | 108 | 20 (%18,5) | 5 (%4,6) | 12 (%11,1) | 9 (%8,3) |
| Zatürre: bakteriyel | 382 | 3 (%0,8) | 0 | 1 (%0,3) | 1 (%0,3) |
| Zatürre: viral | 205 | 10 (%4,9) | 6 (%2,9) | 6 (%2,9) | 5 (%2,4) |

Doğrulama setinde iki örüntü gözlenmiştir:

1. **Yanlış alarmlar NORMAL2 grubunda yoğunlaşmaktadır.** Baseline modelde NORMAL2 grubundaki yanlış alarm oranı (%18,5) diğer normal görüntülerin (%5,3) yaklaşık 3,5 katıdır (Fisher kesin testi, p = 0,005). Transfer modellerinde IM grubundaki yanlış alarmlar tamamen ortadan kalkmış, ancak üç modelin de yanlış alarmlarının tamamı NORMAL2 grubundan gelmiştir. Fark DenseNet121 (p < 0,001) ve EfficientNet-B0'da (p = 0,004) anlamlı, ResNet50'de sınırda anlamlıdır (p = 0,06; yalnızca 5 hata).
2. **Viral zatürre daha sık kaçırılmaktadır.** Baseline modelde viral zatürrelerin %4,9'u, bakteriyel zatürrelerin %0,8'i kaçırılmıştır (p = 0,002). ResNet50 bakteriyel zatürrelerin tamamını doğru sınıflandırırken viral zatürrelerin %2,9'unu kaçırmıştır (p = 0,002).

**Test setinde aynı analiz.** Alt grup analizi test setinde tekrarlandığında örüntülerden yalnızca biri doğrulanmıştır (Tablo 5.5).

**Tablo 5.5.** Alt gruplara göre hata sayıları (test seti).

| Grup | n | Baseline | ResNet50 | DenseNet121 | EfficientNet-B0 |
|---|---|---|---|---|---|
| Normal: IM | 69 | 6 (%8,7) | 8 (%11,6) | 12 (%17,4) | 11 (%15,9) |
| Normal: NORMAL2 | 165 | 73 (%44,2) | 44 (%26,7) | 62 (%37,6) | 52 (%31,5) |
| Zatürre: bakteriyel | 242 | 4 (%1,7) | 2 (%0,8) | 1 (%0,4) | 0 |
| Zatürre: viral | 148 | 0 | 0 | 0 | 1 (%0,7) |

- **NORMAL2 örüntüsü doğrulanmıştır.** Dört modelde de yanlış alarm oranı NORMAL2 grubunda daha yüksektir (ResNet50 p = 0,015; EfficientNet-B0 p = 0,015; DenseNet121 p = 0,003; baseline p < 0,001). Ancak transfer modelleri test setinde, doğrulamadan farklı olarak IM grubunda da yanlış alarm vermiştir.
- **Viral zatürre örüntüsü doğrulanmamıştır.** Final model test setindeki 148 viral zatürrenin tamamını yakalamıştır; kaçırdığı iki görüntü bakteriyeldir. Doğrulama setindeki fark az sayıda hataya dayandığından genellenemez.

### 5.6 Grad-CAM ve kapatma testi

`[Şekil 5.5: baseline_gradcam_grid.png — baseline modelin doğru ve yanlış tahminlerinden örnekler]`

Baseline modelde ısı haritalarının görüntü köşelerindeki "R" işaretleri ve yazılar üzerinde yoğunlaşmadığı görülmüştür. Ancak modelin dikkati büyük ölçüde mediasten (kalp ve orta hat) ile diyafram altı bölgede toplanmakta, zatürre bulgularının görüldüğü akciğer alanları daha zayıf vurgulanmaktadır. Haritaların önemli bir kısmında görüntünün alt kenarında yatay bir yoğunlaşma bulunmaktadır.

Bu yoğunlaşmanın modelin kararını etkileyip etkilemediği kapatma testiyle sınanmıştır (Tablo 5.6). Görüntünün alt %15'i kapatıldığında F1 değişmemiş (0,968 → 0,972) ve tahminlerin yalnızca %1,9'u değişmiştir. Kontrol olarak üst %15 kapatıldığında değişen tahmin oranı (%3,7) daha yüksek olmuştur. Buna göre alt kenardaki yoğunlaşma modelin kararında belirleyici değildir ve büyük olasılıkla Grad-CAM'in bir yan etkisidir.

**Tablo 5.6.** Kapatma testi (baseline, doğrulama seti, eşik 0,19).

| Kapatılan bölge | F1 | Recall | Ortalama olasılık değişimi | Değişen tahmin |
|---|---|---|---|---|
| Yok (orijinal) | 0,968 | 0,978 | — | — |
| Alt %15 | 0,972 | 0,976 | 0,030 | 15 (%1,9) |
| Üst %15 (kontrol) | 0,960 | 0,988 | 0,054 | 29 (%3,7) |

`[Şekil 5.6: karsilastirma/gradcam_karsilastirma.png — aynı röntgenlerde dört modelin Grad-CAM haritası]`

Şekil 5.6'da baseline modelin yanlış sınıflandırdığı iki NORMAL2 ve iki viral zatürre görüntüsü ile doğru sınıflandırdığı birer normal ve bakteriyel zatürre görüntüsü, dört modelde karşılaştırılmıştır. Baseline modelin kaçırdığı iki viral zatürre görüntüsünü üç transfer modeli de doğru sınıflandırmıştır. ResNet50'nin ısı haritaları akciğer alanlarında daha fazla yoğunlaşmaktadır; viral zatürre örneklerinden birinde her iki akciğerde de işaretlenmiş bölgeler vardır. DenseNet121'in haritaları göğüs ortasına yayılmakta, EfficientNet-B0'ın haritaları ise sıklıkla akciğer dışında kalan üst göğüs ve boyun bölgesine odaklanmaktadır. Hiçbir modelde "R" işaretine odaklanma görülmemiştir. Bu gözlemler az sayıda örneğe dayanan niteliksel bulgulardır.

---

## 6. Tartışma

**Transfer öğrenmenin katkısı.** ImageNet ile ön-eğitilmiş üç modelin de baseline CNN'den belirgin biçimde iyi sonuç vermesi (F1 0,968'e karşı 0,984-0,991), yaklaşık 4.400 eğitim görüntüsünün sıfırdan eğitilen bir ağ için sınırlı olduğunu ve genel görsel özelliklerin röntgen görüntülerine iyi aktarılabildiğini göstermektedir. Bu sonuç, aynı veri setindeki önceki çalışmalarla uyumludur (Kermany ve ark., 2018; Rahman ve ark., 2020). Transfer modelleri arasındaki farklar ise küçüktür. Doğrulama seti 790 görüntüden oluştuğu ve modeller tek bir tohum değeriyle eğitildiği için bu farkların farklı bir bölünmede veya tekrarlı eğitimde korunup korunmayacağı belirsizdir.

**Eşik seçimi ve klinik öncelik.** Doğrulamada seçilen eşikler modelden modele belirgin biçimde değişmiştir (0,11-0,45). Bu farklılık yalnızca sınıf ağırlığıyla açıklanamaz: ablasyonda ağırlıksız eğitilen ResNet50'nin eşiği (0,19), ağırlıklı referans modelinkinden (0,45) daha düşük çıkmıştır. Aynı mimaride bile eşik eğitim ayarlarına göre 0,10 ile 0,45 arasında değiştiğinden, eşik değeri tek başına bir model kalitesi ölçütü olarak yorumlanmamalı ve her model için ayrı seçilmelidir. Eşiği düşürmek zatürreyi kaçırma olasılığını azaltır, buna karşılık yanlış alarmları artırır. Tarama amaçlı bir sistemde zatürreyi kaçırmak genellikle daha maliyetli olduğundan eşik seçiminde klinik öncelik de gözetilmelidir.

**Veri kaynağına bağlı yanlılık.** Alt grup analizinin en önemli bulgusu, yanlış alarmların NORMAL2 önekli görüntülerde yoğunlaşmasıdır. Bu örüntü dört farklı mimaride ve hem doğrulama hem test setinde gözlenmiştir. Farklı modellerde tutarlı biçimde ortaya çıkması, nedenin belirli bir mimariden çok verinin kendisinde olduğunu düşündürmektedir. Veri setinin açıklamasında bu grubun kaynağı belirtilmemektedir. Bu nedenle kesin bir neden ileri sürülemez; iki normal alt grubu boyut, renk modu ve parlaklık bakımından neredeyse aynı olduğundan (Tablo 3.4), görüntü içeriğindeki daha ince farklar (çekim tekniği, cihaz ayarları gibi) olası açıklamalardır. Bu bulgu, Zech ve ark.'nın (2018) modellerin görüntünün kaynağına ilişkin ipuçlarını öğrenebildiği yönündeki gözlemiyle uyumludur ve sistemin farklı bir hastanenin verisinde daha düşük başarı gösterebileceğine işaret etmektedir.

**Viral zatürre.** Doğrulama setinde kaçırılan zatürrelerin çoğu viraldir. Bu gözlem, viral zatürrenin röntgende genellikle daha silik ve yaygın bulgular vermesiyle ve Rahman ve ark.'nın (2020) bakteriyel / viral ayrımında daha düşük doğruluk bulmasıyla uyumlu görünmektedir. Ancak test setinde aynı örüntü ortaya çıkmamıştır: final model 148 viral zatürrenin hiçbirini kaçırmamıştır. Bu nedenle viral zatürrenin model için daha zor olduğu sonucuna varılamaz. Bu durum, az sayıda hataya dayanan alt grup bulgularının bağımsız bir veride sınanmasının önemini göstermektedir.

**Açıklanabilirlik.** Grad-CAM ve kapatma testi, modellerin görüntü köşelerindeki "R" işaretleri gibi bariz kestirmelere dayanmadığını göstermiştir. Bununla birlikte yüksek doğruluk, modelin anatomik olarak anlamlı bölgelere baktığı anlamına gelmemektedir: EfficientNet-B0, ResNet50'ye yakın bir F1 değerine sahip olduğu hâlde dikkatini sık sık akciğer dışındaki bölgelere yöneltmiştir. Bu durum, model seçiminde yalnızca metriklere değil açıklanabilirlik analizine de bakılmasının önemini göstermektedir.

**Doğrulama ile test arasındaki fark.** Çalışmanın en önemli sonuçlarından biri, doğrulamadaki başarının test setine tam olarak taşınmamasıdır. Modeller zatürreyi yakalamayı sürdürmüş, ancak normal görüntülerde çok daha fazla yanlış alarm vermiştir. Bu fark için üç nokta öne çıkmaktadır:

- *Alt grup dağılımı farkın yalnızca küçük bir kısmını açıklar.* Test setindeki normal görüntülerin %71'i, doğrulamadakilerin ise %53'ü NORMAL2 grubundandır. ResNet50 test setinde alt grup hata oranlarını doğrulamadaki gibi korusaydı yaklaşık 8 yanlış alarm beklenirdi; gözlenen sayı 52'dir. Yani yanlış alarm oranı alt grupların içinde de artmıştır.
- *Test setinin normal görüntüleri eğitim verisinden farklı olabilir.* Doğrulama seti, eğitimle aynı klasörden ayrılmıştır; test seti ise veri setinin ayrı bir bölümüdür. Dört farklı mimarinin aynı yönde etkilenmesi, nedenin tek bir modelden çok verideki bir dağılım farkı olduğunu düşündürmektedir. Bu farkın kaynağı belirlenememiştir.
- *Eşik yeni veriye taşınmamıştır.* Modeller test setinde de iki sınıfı büyük ölçüde doğru sıralamakta, ancak doğrulamada seçilen eşik test setindeki normaller için düşük kalmaktadır. Sorun yalnızca eşikte değildir: ResNet50'nin ROC-AUC değeri de 0,997'den 0,982'ye inmiştir, yani modelin ayırt etme gücü de bir miktar azalmıştır. Eşiği test setine bakarak yeniden ayarlamak sonucu yapay olarak iyileştireceğinden yapılmamıştır. Gerçek kullanımda eşiğin, sistemin çalışacağı kurumun verisiyle yeniden ayarlanması gerekir.

Bu davranış, zatürreyi kaçırmamanın öncelikli olduğu bir ön tarama senaryosunda kısmen kabul edilebilir; ancak yaklaşık her dört-beş normal görüntüden birinde yanlış alarm verilmesi, uzman değerlendirmesinin yerini alamayacağını göstermektedir.

---

## 7. Sınırlılıklar

1. **Bu sistem tıbbi teşhis aracı değildir.** Yalnızca eğitim amacıyla geliştirilmiştir ve klinik kullanım için doğrulanmamıştır.
2. **Tek veri seti, tek merkez.** Modeller yalnızca bir merkezden alınmış, 1-5 yaş arası çocuk hastalara ait göğüs röntgenleriyle eğitilmiş ve değerlendirilmiştir. Yetişkin hastalarda veya farklı hastanelerin görüntülerinde başarı düşebilir (Zech ve ark., 2018).
3. **Yüksek yanlış alarm oranı ve veri kaynağına bağlı yanlılık.** Final model test setindeki normal görüntülerin %22,2'sinde yanlış alarm vermiştir. NORMAL2 grubundaki yüksek yanlış alarm oranının nedeni bilinmemektedir; bu durum boyut, renk modu ve parlaklık gibi temel görüntü özellikleriyle açıklanamamaktadır (Tablo 3.4). Modelin bu gruba özgü görüntü özelliklerinden etkilendiği dışlanamamaktadır.
4. **Etiketlerin doğruluğu.** Etiketler veri setinde verildiği gibi kullanılmış, bağımsız bir radyolog tarafından yeniden doğrulanmamıştır.
5. **Sınırlı istatistiksel güç.** Doğrulama seti 790 görüntüden oluşmaktadır. Modeller tek bir tohum değeriyle eğitilmiştir. Güven aralığı yalnızca test F1'i için hesaplanmıştır ve eğitimin rastgeleliğini kapsamaz. Transfer modelleri arasındaki küçük farklar bu nedenle temkinle yorumlanmalıdır.
6. **Açıklanabilirliğin sınırları.** Grad-CAM haritaları kaba çözünürlüklü bir katmandan büyütülerek üretilir ve yalnızca niteliksel bilgi verir. Lezyon konumlarını gösteren uzman işaretlemesi olmadığı için modelin doğru bölgeye baktığı nicel olarak doğrulanamamıştır.
7. **Eğitim süresi karşılaştırması.** Baseline CNN, görüntü önbelleği eklenmeden önce eğitilmiştir; görüntüler her epoch'ta orijinal çözünürlüklerinden okunup küçültüldüğünden eğitim süresi transfer öğrenme modelleriyle aynı koşullarda ölçülmemiştir ve doğrudan karşılaştırılamaz.
8. **Test setinde hasta numarası çakışması.** Test setindeki 427 hasta numarasının 170'i eğitim veya doğrulama setinde de geçmektedir. Bu durum 320 test görüntüsünü etkilemekte ve bu görüntülerin tamamı zatürre sınıfına aittir. Klasörler ayrı numaralandırılmış olabileceğinden aynı numaranın aynı hastayı gösterip göstermediği bilinmemektedir. Aynı hastaysalar test recall değeri olduğundan iyimser olabilir. Çakışan görüntüler çıkarıldığında ResNet50 kalan 70 zatürre görüntüsünün tamamını yakalamıştır (%95 GA: 0,949-1,000); yani recall'da bir düşüş gözlenmemiştir, ancak bu örnek küçüktür. Aynı alt kümede F1'in 0,729'a inmesi, yanlış alarm sayısı değişmezken (52) zatürre görüntülerinin 390'dan 70'e düşmesinden kaynaklanır ve tek başına sızıntı göstergesi değildir. Normal görüntülerde çakışma olmadığından yanlış alarm sonuçları bu durumdan etkilenmemektedir.
9. **Olası geometrik kestirme.** Normal ve zatürre görüntülerinin en-boy oranları farklıdır (yaklaşık 1,23'e karşı 1,47; Tablo 3.4). Görüntüler en-boy oranı korunmadan 224×224 piksele getirildiğinden modelin bu farkı hastalık bulgularının yanında bir ipucu olarak kullanmış olması mümkündür. Bu olasılık test edilmemiştir; en-boy oranını koruyan bir ön işlemeyle sınanması gelecek çalışmalar için önerilir.
10. **Görev kapsamı.** Sistem yalnızca normal / zatürre ayrımı yapar. Bakteriyel / viral ayrımı veya diğer akciğer hastalıkları kapsam dışındadır. Görüntüler 224×224 piksele küçültüldüğü için ince ayrıntılar kaybolabilir.

---

## Kaynakça (ortak; birleştirirken alfabetik sıralayın)

- Kermany, D. S., Goldbaum, M., Cai, W., Valentim, C. C. S., Liang, H., Baxter, S. L., ... Zhang, K. (2018). Identifying medical diagnoses and treatable diseases by image-based deep learning. *Cell, 172*(5), 1122-1131. https://doi.org/10.1016/j.cell.2018.02.010
- Rahman, T., Chowdhury, M. E. H., Khandakar, A., Islam, K. R., Islam, K. F., Mahbub, Z. B., Kadir, M. A., & Kashem, S. (2020). Transfer learning with deep convolutional neural network (CNN) for pneumonia detection using chest X-ray. *Applied Sciences, 10*(9), 3233. https://doi.org/10.3390/app10093233
- Rajpurkar, P., Irvin, J., Zhu, K., Yang, B., Mehta, H., Duan, T., ... Ng, A. Y. (2017). CheXNet: Radiologist-level pneumonia detection on chest X-rays with deep learning. *arXiv:1711.05225*. https://arxiv.org/abs/1711.05225
- Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual explanations from deep networks via gradient-based localization. *ICCV*, 618-626.
- Stephen, O., Sain, M., Maduh, U. J., & Jeong, D.-U. (2019). An efficient deep learning approach to pneumonia classification in healthcare. *Journal of Healthcare Engineering, 2019*, 4180949. https://doi.org/10.1155/2019/4180949
- Zech, J. R., Badgeley, M. A., Liu, M., Costa, A. B., Titano, J. J., & Oermann, E. K. (2018). Variable generalization performance of a deep learning model to detect pneumonia in chest radiographs: A cross-sectional study. *PLOS Medicine, 15*(11), e1002683. https://doi.org/10.1371/journal.pmed.1002683
- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*, 770-778. https://doi.org/10.1109/CVPR.2016.90
- Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *CVPR*, 4700-4708. https://doi.org/10.1109/CVPR.2017.243
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 6105-6114. https://arxiv.org/abs/1905.11946
