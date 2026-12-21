# Rapor bölümleri: Beyza (taslak)

> **Kullanım:** Bu metin rapora kopyalanacak taslaktır. Rapor yapısı İklim'in taslağıyla aynıdır (`docs/rapor_iklim.md`): 3 Veri Seti (Beyza) · 4 Yöntem (Beyza) · 5.4 Ablasyon sonuçları (Beyza). `[Şekil: dosya]` ile işaretli görseller Drive'daki `pneumonia/results/` klasöründedir.

---

## 3. Veri Seti

### 3.1 Kaynak ve içerik

Çalışmada Kaggle'da yayımlanan "Chest X-Ray Images (Pneumonia)" veri seti kullanılmıştır. Veri seti Kermany ve ark. (2018) tarafından hazırlanmış olup Guangzhou Kadın ve Çocuk Sağlığı Merkezi'nde (Çin) 1-5 yaş arası çocuk hastalardan çekilmiş ön-arka (anterior-posterior) göğüs röntgenlerinden oluşmaktadır. Görüntüler iki sınıfa ayrılmıştır: normal (NORMAL) ve zatürre (PNEUMONIA). Zatürre görüntüleri dosya adlarında ayrıca bakteriyel ve viral olarak işaretlenmiştir; bu çalışmada iki tür tek bir zatürre sınıfı altında ele alınmış, ayrım yalnızca hata analizinde kullanılmıştır.

Veri seti toplam 5.856 görüntüden ve 3.118 farklı hastadan oluşmaktadır (Tablo 3.1). Zatürre sınıfında hasta başına ortalama 2,55 görüntü bulunurken normal sınıfında bu sayı 1,1'dir; yani zatürre hastalarının çoğunun birden fazla röntgeni vardır.

**Tablo 3.1:** Veri setinin orijinal klasörlere göre dağılımı.

| Klasör | Normal | Zatürre | Toplam | Zatürre / normal |
|---|---|---|---|---|
| train | 1.341 | 3.875 | 5.216 | 2,89 |
| val | 8 | 8 | 16 | 1,00 |
| test | 234 | 390 | 624 | 1,67 |
| **Toplam** | **1.583** | **4.273** | **5.856** | **2,70** |

`[Şekil 3.1: class_distribution.png — klasörlere göre sınıf dağılımı]`

Tablodan iki sorun ortaya çıkmaktadır. Birincisi **sınıf dengesizliğidir**: eğitim klasöründe zatürre görüntüleri normallerin yaklaşık üç katıdır. Bu durumda her görüntüye "zatürre" diyen bir model bile %74 doğruluğa ulaşır; bu yüzden değerlendirmede yalnızca doğruluk yeterli değildir ve eğitimde sınıf ağırlıklı kayıp kullanılmıştır (Bölüm 4.3). İkincisi, hazır doğrulama klasörü yalnızca **16 görüntü** içermektedir; bu sayı model seçimi ve erken durdurma için güvenilir bir ölçüm sağlamaz (Bölüm 3.3).

### 3.2 Görüntü özellikleri

`[Şekil 3.2: sample_images.png — eğitim setinden örnek normal ve zatürre röntgenleri]`

Görüntülerin boyutları büyük farklılık göstermektedir. Rastgele seçilen 500 görüntüde genişlik 437-2.694 piksel, yükseklik 132-2.625 piksel arasında değişmekte; ortanca boyut 1.296 × 904 pikseldir. Görüntülerin büyük çoğunluğu gri tonlamalı (473/500), küçük bir kısmı ise üç kanallı (RGB) kaydedilmiştir (27/500). Bu farklılıklar nedeniyle tüm görüntüler ortak bir boyuta ve üç kanala dönüştürülmüştür (Bölüm 4.1).

### 3.3 Hasta bazlı veri bölünmesi

Hazır doğrulama klasörü çok küçük olduğundan orijinal eğitim (5.216) ve doğrulama (16) görüntüleri birleştirilmiş ve bu havuzun yaklaşık %15'i yeni bir doğrulama seti olarak ayrılmıştır. Bölünme **hasta bazında** yapılmıştır: hasta numarası dosya adından çıkarılmış (örneğin `person1_bacteria_1.jpeg` ve `person1_virus_6.jpeg` → `PERSON1`; `IM-0115-0001.jpeg` → `IM-0115`) ve aynı hastanın tüm görüntüleri yalnızca bir tarafa atanmıştır. Görüntü bazında rastgele bölme yapılsaydı aynı hastanın röntgenleri hem eğitimde hem doğrulamada yer alabilir ve model hastayı tanıyarak doğrulama başarısını olduğundan yüksek gösterebilirdi (hasta sızıntısı). Bölünme her sınıf için ayrı yapıldığından sınıf oranları da korunmuştur. Orijinal test klasörüne dokunulmamış, test seti yalnızca en sonda, seçilen modellerle bir kez kullanılmıştır. Bölünme sabit bir rastgelelik tohumuyla (seed = 42) üretilmiş, bir dosyaya (`split.csv`) kaydedilmiş ve tüm deneylerde aynı bölünme kullanılmıştır.

**Tablo 3.2:** Çalışmada kullanılan bölünme.

| Küme | Normal | Zatürre | Toplam | Zatürre oranı | Hasta sayısı |
|---|---|---|---|---|---|
| Eğitim | 1.146 | 3.296 | 4.442 | 0,742 | 2.431 |
| Doğrulama | 203 | 587 | 790 | 0,743 | 430 |
| Test | 234 | 390 | 624 | 0,625 | 427 |
| **Toplam** | **1.583** | **4.273** | **5.856** | **0,730** | **3.118** |

`[Şekil 3.3: split_distribution.png — kullanılan bölünmede sınıf dağılımı]`

Eğitim ve doğrulama setlerinde ortak hasta bulunmadığı programla doğrulanmıştır. Doğrulama seti, birleştirilmiş havuzun %15,1'ine karşılık gelmektedir. Test setinde zatürre oranının (0,625) eğitim ve doğrulamadakinden (0,74) düşük olduğuna dikkat edilmelidir; test sonuçları yorumlanırken bu fark göz önünde bulundurulmalıdır.

### 3.4 Alt gruplar ve olası veri kaynağı yanlılığı

Dosya adları, normal görüntülerin iki gruptan oluştuğunu göstermektedir: `IM-` önekiyle başlayanlar ve `NORMAL2-IM-` önekiyle başlayanlar. Veri seti tek bir merkezden derlenmiş olarak tanımlansa da bu önek ayrımı, normal görüntülerin farklı zamanlarda veya farklı kaynaklardan derlenerek veri setine eklenmiş olabileceğini düşündürmektedir.

**Tablo 3.3:** Alt grupların kümelere göre dağılımı (parantez içinde: o kümedeki sınıfın yüzde kaçı bu alt gruptan).

| Sınıf | Alt grup | Eğitim | Doğrulama | Test | Hasta sayısı |
|---|---|---|---|---|---|
| Normal | `IM` | 502 (%43,8) | 95 (%46,8) | 69 (%29,5) | 583 |
| Normal | `NORMAL2` | 644 (%56,2) | 108 (%53,2) | 165 (%70,5) | 861 |
| Zatürre | Bakteriyel | 2.156 (%65,4) | 382 (%65,1) | 242 (%62,1) | 1.437 |
| Zatürre | Viral | 1.140 (%34,6) | 205 (%34,9) | 148 (%37,9) | 1.216 |

Zatürre hastalarının bir kısmının hem bakteriyel hem viral olarak işaretlenmiş görüntüsü bulunduğundan iki zatürre alt grubunun hasta sayılarının toplamı (2.653), zatürre sınıfındaki farklı hasta sayısından (1.674) fazladır.

Hasta bazlı bölünme sınıf oranlarını koruduğu için alt grup oranları eğitim ve doğrulama setlerinde birbirine çok yakındır. Hazır test klasöründe ise durum farklıdır: normal görüntülerin %70,5'i `NORMAL2` grubundandır (eğitimde %56,2). Bölüm 5.5'te gösterildiği gibi doğrulama setindeki yanlış alarmların neredeyse tamamı bu gruptan geldiğinden, alt grup karışımındaki bu fark tek başına bile test setinde yanlış alarm oranını artırır.

Bu farkın test sonucunu ne ölçüde açıkladığı hesaplanabilir. ResNet50'nin testteki yanlış alarm oranı %22,2'dir (52/234); doğrulamada bu oran %2,5'ti (5/203). Doğrulamadaki alt grup hata oranları (`NORMAL2`'de 5/108, `IM`'de 0/95) test setinin alt grup karışımına (165 `NORMAL2`, 69 `IM`) uygulandığında yaklaşık 8 yanlış alarm beklenir; gözlenen sayı ise 52'dir. Gerçekten de yanlış alarm oranı her iki alt grubun içinde artmıştır: `NORMAL2`'de %4,6'dan %26,7'ye (44/165), `IM`'de %0'dan %11,6'ya (8/69) (Tablo 5.5). Dolayısıyla alt grup karışımı artışın yalnızca küçük bir kısmını açıklar. Bu durum, hazır test klasörünün eğitim ve doğrulama verisinden yalnızca alt grup oranlarıyla değil, daha genel bir dağılım farkıyla ayrıldığını düşündürmektedir (Bölüm 6).

**Tablo 3.4:** Alt grupların temel görüntü özellikleri (her alt gruptan rastgele 150 görüntü).

| Alt grup | Ortanca genişlik | Ortanca yükseklik | En-boy oranı | RGB kaydedilmiş | Ortalama parlaklık (0-255) |
|---|---|---|---|---|---|
| Normal: `IM` | 1.680 | 1.368 | 1,23 | %0 | 122,5 |
| Normal: `NORMAL2` | 1.682 | 1.364 | 1,23 | %0 | 123,1 |
| Zatürre: bakteriyel | 1.136 | 768 | 1,48 | %1 | 118,3 |
| Zatürre: viral | 1.200 | 820 | 1,46 | %11 | 126,2 |

İki normal alt grubu boyut, renk modu ve parlaklık bakımından neredeyse aynıdır. Dolayısıyla modelin `NORMAL2` görüntülerinde daha sık yanlış alarm vermesi bu temel özelliklerle açıklanamaz; yanlılığın nedeni görüntü içeriğindeki daha ince farklar (çekim tekniği, hasta yaşı, cihaz ayarları gibi) olabilir.

Tablo 3.4 ayrıca beklenmedik bir **sınıflar arası fark** ortaya koymaktadır: normal görüntüler zatürre görüntülerinden belirgin biçimde büyüktür ve en-boy oranları farklıdır (yaklaşık 1,23'e karşı 1,47). Görüntüler en-boy oranı korunmadan 224 × 224 piksele getirildiğinden (Bölüm 4.1), zatürre röntgenleri yatay yönde normallerden daha fazla sıkıştırılmaktadır. Model, hastalık bulguları yerine bu geometrik farkı kısmen bir kestirme olarak kullanıyor olabilir. Bu çalışmada bu olasılık ayrıca test edilmemiştir; görüntülerin en-boy oranı korunarak (kenarlara dolgu eklenerek) boyutlandırılması ileride denenmesi gereken bir iyileştirmedir.

Bu ayrım model hataları açısından önemlidir: Bölüm 5.5'te gösterildiği gibi doğrulama setinde modellerin normal görüntülerdeki yanlış alarmları neredeyse tamamen `NORMAL2` grubundan gelmektedir ve bu durum farklı mimarilerde tekrarlanmaktadır. Test setinde transfer modelleri `IM` grubunda da yanlış alarm vermiştir, ancak yanlış alarm oranı dört modelde de `NORMAL2` grubunda daha yüksek kalmıştır. Bu, sorunun modelden değil veriden kaynaklandığına işaret eder. Benzer bir kaynak yanlılığı, farklı hastanelerden derlenen röntgenlerle eğitilen modellerin hastaneyi tanıyabildiğini gösteren Zech ve ark. (2018) tarafından da raporlanmıştır.

---

## 4. Yöntem

Bu bölüm modellerin nasıl eğitildiğini açıklar. Modellerin nasıl değerlendirildiği (metrikler, karar eşiğinin seçimi ve Grad-CAM) Bölüm 5.1'de verilmiştir.

Tüm deneyler Google Colab'da NVIDIA T4 GPU üzerinde, PyTorch ve torchvision ile yapılmıştır. Baseline, üç transfer öğrenme modeli ve ablasyon deneyleri **aynı eğitim fonksiyonu, aynı veri bölünmesi ve aynı ön işleme** ile eğitilmiştir; böylece modeller arasındaki farklar eğitim kodundan değil, mimariden veya incelenen ayardan kaynaklanır. Rastgelelik tohumu tüm deneylerde 42'ye sabitlenmiş, her eğitimin ayarları ve sonuçları otomatik olarak bir deney günlüğüne (`experiment_log.csv`) yazılmıştır.

### 4.1 Ön işleme

1. **Üç kanala dönüştürme:** Gri tonlamalı görüntüler RGB'ye çevrilmiştir, çünkü ImageNet'te önceden eğitilmiş modeller üç kanallı girdi bekler.
2. **Boyutlandırma:** Tüm görüntüler, en-boy oranı korunmadan 224 × 224 piksele getirilmiştir. Bu, kullanılan önceden eğitilmiş modellerin girdi boyutudur.
3. **Normalizasyon:** Piksel değerleri ImageNet'in kanal ortalaması ve standart sapmasıyla normalize edilmiştir (ortalama 0,485 / 0,456 / 0,406; standart sapma 0,229 / 0,224 / 0,225). Önceden eğitilmiş ağırlıklar bu ölçekteki girdilerle öğrenildiğinden aynı normalizasyon kullanılmalıdır.

Eğitimi hızlandırmak için görüntülerin en uzun kenarı 512 piksel olacak şekilde küçültülmüş kopyaları bir kez üretilip saklanmıştır. Orijinal görüntüler 1.000-2.000 piksel boyutundadır ve her epoch'ta yeniden açılıp küçültülmeleri eğitimin en yavaş adımıydı. Modeller zaten 224 piksellik girdi gördüğünden bu ara adım, piksel değerlerinde küçük farklar dışında modele verilen görüntüyü değiştirmez. (Baseline model bu önbellek eklenmeden önce eğitilmiştir; bu nedenle eğitim süresi transfer öğrenme modelleriyle doğrudan karşılaştırılamaz.)

### 4.2 Veri çoğaltma (augmentation)

Eğitim sırasında her görüntüye her epoch'ta rastgele aşağıdaki dönüşümler uygulanmıştır. Doğrulama ve test görüntülerine yalnızca Bölüm 4.1'deki adımlar uygulanmıştır.

| Dönüşüm | Değer | Amaç |
|---|---|---|
| Rastgele kırpma ve yakınlaştırma | Görüntü alanının %85-100'ü, en-boy oranı 0,9-1,1 | Çekim mesafesi ve hasta konumundaki farklar |
| Döndürme | ±10° | Hastanın hafif eğik durması |
| Parlaklık ve kontrast | ±%20 | Farklı cihaz ve pozlama koşulları |

Yatay çevirme bilerek kullanılmamıştır: kalp göğsün sol tarafındadır ve aynalanmış bir röntgen gerçek bir görüntüye karşılık gelmez.

`[Şekil 4.1: augmentation_examples.png — aynı görüntünün ön işlenmiş hali ve beş farklı augmentation sonucu]`

### 4.3 Sınıf dengesizliği

Eğitim setinde 1.146 normal ve 3.296 zatürre görüntüsü bulunmaktadır. Dengesizliği gidermek için kayıp fonksiyonu olarak **sınıf ağırlıklı çapraz entropi** kullanılmıştır. Her sınıfın ağırlığı, eğitim setindeki örnek sayısıyla ters orantılı olarak hesaplanmıştır:

ağırlık(sınıf) = toplam örnek sayısı / (sınıf sayısı × o sınıftaki örnek sayısı)

Bu formülle normal sınıfın ağırlığı 1,938, zatürre sınıfının ağırlığı 0,674 olmuştur. Böylece bir normal görüntünün yanlış sınıflandırılması, bir zatürre görüntüsünün yanlış sınıflandırılmasından yaklaşık 2,9 kat daha fazla cezalandırılır. Ağırlıklar yalnızca eğitim setinden hesaplanmış, doğrulama kaybı da aynı ağırlıklarla ölçülmüştür.

### 4.4 Modeller

**Baseline CNN.** Transfer öğrenmenin katkısını ölçmek için sıfırdan eğitilen küçük bir evrişimli sinir ağı kullanılmıştır. Model dört evrişim bloğundan ve bir sınıflandırıcıdan oluşur (Tablo 4.1).

**Tablo 4.1:** Baseline CNN mimarisi.

| Blok | Katmanlar | Çıktı boyutu |
|---|---|---|
| Girdi | | 3 × 224 × 224 |
| 1 | Evrişim 3×3 (32 filtre) → Batch normalizasyon → ReLU → Max pooling | 32 × 112 × 112 |
| 2 | Evrişim 3×3 (64) → Batch normalizasyon → ReLU → Max pooling | 64 × 56 × 56 |
| 3 | Evrişim 3×3 (128) → Batch normalizasyon → ReLU → Max pooling | 128 × 28 × 28 |
| 4 | Evrişim 3×3 (256) → Batch normalizasyon → ReLU → Max pooling | 256 × 14 × 14 |
| Sınıflandırıcı | Global ortalama havuzlama → Dropout (0,3) → Tam bağlantılı katman | 2 |

**Transfer öğrenme modelleri.** ImageNet veri setinde (yaklaşık 1,2 milyon doğal görüntü, 1.000 sınıf) önceden eğitilmiş üç mimari kullanılmıştır. Her modelin 1.000 sınıflı son katmanı, 2 sınıflı (normal, zatürre) yeni bir tam bağlantılı katmanla değiştirilmiş ve **tüm katmanlar** röntgen görüntüleriyle yeniden eğitilmiştir (ince ayar, fine-tuning). Yalnızca son katmanı eğitmek yerine tüm ağın eğitilmesi tercih edilmiştir, çünkü röntgenler ImageNet'teki doğal görüntülerden çok farklıdır ve alt katmanlardaki özelliklerin de bu yeni alana uyum sağlaması gerekir.

**Tablo 4.2:** Kullanılan modeller.

| Model | Temel fikir | Değiştirilen son katman | Parametre |
|---|---|---|---|
| Baseline CNN | 4 evrişim bloğu, sıfırdan eğitim | — | 0,39 milyon |
| ResNet50 (He ve ark., 2016) | **Artık bağlantılar** (skip connection): bir bloğun girdisi çıktısına eklenir; böylece çok derin ağlar kararlı biçimde eğitilebilir | 2.048 → 2 | 23,5 milyon |
| DenseNet121 (Huang ve ark., 2017) | Her katman önceki **tüm** katmanların çıktısını girdi olarak alır; özellikler yeniden kullanılır, parametre sayısı azalır. CheXNet'in temel mimarisidir | 1.024 → 2 | 7,0 milyon |
| EfficientNet-B0 (Tan ve Le, 2019) | Ağın derinliği, genişliği ve girdi çözünürlüğü birlikte, dengeli biçimde ölçeklenir; az parametreyle yüksek doğruluk | 1.280 → 2 | 4,0 milyon |

Bu üç model, farklı tasarım fikirlerini (artık bağlantı, yoğun bağlantı, bileşik ölçekleme) ve farklı model boyutlarını (4-23,5 milyon parametre) temsil ettiği için seçilmiştir. DenseNet121, bu alandaki öncü çalışma olan CheXNet'te (Rajpurkar ve ark., 2017) kullanıldığı için karşılaştırmaya dahil edilmiştir.

### 4.5 Eğitim

**Tablo 4.3:** Eğitim ayarları.

| Ayar | Baseline CNN | Transfer öğrenme modelleri |
|---|---|---|
| Başlangıç ağırlıkları | Rastgele | ImageNet |
| Optimizasyon | AdamW, weight decay 1e-4 | AdamW, weight decay 1e-4 |
| Öğrenme oranı | 1e-3 | 1e-4 |
| Öğrenme oranı planı | Doğrulama kaybı 2 epoch iyileşmezse yarıya iner | Aynı |
| Kayıp fonksiyonu | Sınıf ağırlıklı çapraz entropi | Aynı |
| Batch boyutu | 32 | 32 |
| En fazla epoch | 25 | 20 |
| Erken durdurma | 5 epoch iyileşme yoksa | 6 epoch iyileşme yoksa |
| Augmentation | Açık | Açık |

Transfer öğrenme modellerinde öğrenme oranı baseline'dan on kat küçük seçilmiştir: önceden öğrenilmiş ağırlıklar zaten iyi bir başlangıç noktasıdır ve büyük adımlar bu bilgiyi bozabilir. Bölüm 5.4'teki ablasyon deneyleri bu seçimi doğrulamaktadır.

Her epoch'tan sonra model doğrulama setinde değerlendirilmiş ve **doğrulama kaybının en düşük olduğu epoch'un ağırlıkları** kaydedilmiştir. Doğrulama kaybı belirli sayıda epoch boyunca iyileşmediğinde eğitim durdurulmuş (erken durdurma) ve kaydedilen en iyi ağırlıklar final model olarak kullanılmıştır. Böylece eğitim, doğrulama başarısı artık iyileşmediğinde sonlandırılır ve modelin eğitim verisini ezberlediği sonraki epoch'lar final modele yansımaz.

Transfer modellerinde erken durdurma sabrı başlangıçta 4 epoch olarak belirlenmişti. İlk denemede EfficientNet-B0'ın eğitimi, doğrulama kaybındaki geçici bir sıçrama nedeniyle 5. epoch'ta, doğrulama F1 ve ROC-AUC değerleri hâlâ yükselirken durmuştur. Bu nedenle sabır 6 epoch'a, en fazla epoch sayısı 20'ye çıkarılmış ve adil bir karşılaştırma için üç model de bu yeni ayarlarla yeniden eğitilmiştir. Raporlanan tüm sonuçlar bu ikinci eğitime aittir.

Eğitimi hızlandırmak ve GPU belleğini verimli kullanmak için karışık hassasiyetli (mixed precision) eğitim kullanılmıştır. Test seti eğitim sürecinin hiçbir aşamasında (erken durdurma, öğrenme oranı planı, model seçimi) kullanılmamıştır.

### 4.6 Ablasyon deneyleri

Eğitim ayarlarının sonuca katkısını ölçmek için, doğrulama setinde en iyi sonucu veren model (ResNet50) üzerinde ablasyon deneyleri yapılmıştır. Her deneyde referans modelin ayarlarından **yalnızca biri** değiştirilmiş, diğer her şey (veri bölünmesi, seed, epoch sınırı, erken durdurma) aynı tutulmuştur.

**Tablo 4.4:** Ablasyon deneyleri.

| Deney | Değişen ayar | Sorduğu soru |
|---|---|---|
| Augmentation kapalı | Augmentation açık → kapalı | Veri çoğaltma aşırı öğrenmeyi azaltıyor mu? |
| Sınıf ağırlığı kapalı | Ağırlıklı → ağırlıksız kayıp | Ağırlık olmadan model çoğunluk sınıfına (zatürre) kayıyor mu? |
| Öğrenme oranı 1e-3 | 1e-4 → 1e-3 | Büyük adımlar önceden öğrenilmiş ağırlıkları bozuyor mu? |
| Öğrenme oranı 1e-5 | 1e-4 → 1e-5 | Çok küçük adımlarla model 20 epoch'ta yeterince öğrenebiliyor mu? |

Ablasyon deneyleri model seçmek için değil, her ayarın katkısını ölçmek için yapılmıştır. Test setinde kullanılacak model, ablasyon sonuçları görülmeden önce referans ResNet50 olarak belirlenmiştir. Sonuçlar Bölüm 5.4'te verilmiştir.

### 4.7 Web arayüzü

Final model, PnömoNet adlı bir web arayüzü üzerinden kullanılabilir hâle getirilmiştir. Arayüz iki parçadan oluşur: HTML, CSS ve JavaScript ile yazılmış bir ön yüz ve modeli çalıştıran, FastAPI ile yazılmış bir sunucu. Kullanıcı bir röntgen yüklediğinde sunucu görüntüye Bölüm 4.1'deki ön işlemeyi uygular, ResNet50 ile zatürre olasılığını hesaplar ve doğrulamada seçilen eşiğe (0,45) göre kararını verir. Sayfada tahmin, karar eşiğiyle birlikte zatürre olasılığı ve röntgenin üzerine bindirilen Grad-CAM ısı haritası gösterilir; haritanın görünürlüğü ayarlanabilir. Isı haritası her zaman zatürre sınıfı için üretildiğinden, "normal" kararında da modelin zatürreye en çok benzettiği bölgeleri gösterir. Sayfada ayrıca modelin test setindeki sonuçları ve sistemin tıbbi teşhis aracı olmadığına ilişkin uyarı yer alır. Arayüz hem Google Colab üzerinden geçici bir internet adresiyle hem de yerel bilgisayarda çalıştırılabilir.

---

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

---

## Kaynakça (Beyza'nın bölümlerinde kullanılanlar)

İklim'in kaynakçasında zaten bulunanlar (Kermany ve ark., 2018; Rajpurkar ve ark., 2017; Zech ve ark., 2018) tekrar edilmemiştir. Rapor birleştirilirken aşağıdakiler ortak kaynakçaya eklenmelidir:

- He, K., Zhang, X., Ren, S., & Sun, J. (2016). Deep residual learning for image recognition. *CVPR*, 770-778. https://doi.org/10.1109/CVPR.2016.90
- Huang, G., Liu, Z., van der Maaten, L., & Weinberger, K. Q. (2017). Densely connected convolutional networks. *CVPR*, 4700-4708. https://doi.org/10.1109/CVPR.2017.243
- Tan, M., & Le, Q. V. (2019). EfficientNet: Rethinking model scaling for convolutional neural networks. *ICML*, 6105-6114. https://arxiv.org/abs/1905.11946
