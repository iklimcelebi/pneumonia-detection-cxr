# Rapor bölümleri: Özet, Giriş ve Sonuç (ortak, taslak)

> **Kullanım:** İklim ve Beyza birlikte gözden geçirecek. Özet raporun en başına, 1. bölüm İlgili Çalışmalar'dan önce, 8. bölüm Sınırlılıklar'dan sonra gelir.

---

## Özet

Bu çalışmada göğüs röntgenlerini normal ve zatürre olarak sınıflandıran, kararını Grad-CAM ısı haritalarıyla açıklayan bir derin öğrenme sistemi geliştirilmiştir. 1-5 yaş arası çocuklara ait 5.856 röntgenden oluşan açık veri seti kullanılmış, doğrulama seti hasta numarasına göre ayrılmıştır. Sıfırdan eğitilen bir evrişimli sinir ağı ile ImageNet üzerinde ön-eğitilmiş ResNet50, DenseNet121 ve EfficientNet-B0 karşılaştırılmıştır. Doğrulama setinde en iyi sonucu veren ResNet50 (F1 0,991) final model olarak seçilmiş ve test setinde 0,935 F1 (%95 GA 0,913-0,953) ve 0,982 ROC-AUC elde etmiştir. Model 390 zatürre görüntüsünün 388'ini yakalamış, ancak 234 normal görüntünün 52'sinde yanlış alarm vermiştir. Yanlış alarmlar hem doğrulama hem test setinde veri setindeki NORMAL2 önekli normal görüntülerde yoğunlaşmıştır. Sistem, tahmini ve ısı haritasını gösteren bir web arayüzüyle birlikte sunulmuştur. Sonuçlar, transfer öğrenmenin bu görevde etkili olduğunu, buna karşılık doğrulamadaki yüksek başarının ayrı bir test setine tam olarak taşınmadığını göstermektedir.

## 1. Giriş

Zatürre, akciğer dokusunun iltihaplanmasıyla ortaya çıkan ve özellikle küçük çocuklarda ağır seyredebilen bir hastalıktır. Tanıda göğüs röntgeni yaygın olarak kullanılır, ancak röntgenin yorumlanması uzmanlık gerektirir. Görüntüleri otomatik olarak değerlendiren sistemler, uzmanın yerini almak için değil, ön değerlendirmeyi ve önceliklendirmeyi desteklemek için kullanılabilir.

Derin öğrenme yöntemleri bu alanda yüksek başarılar bildirmektedir (Bölüm 2). Bununla birlikte yüksek bir başarı değeri tek başına yeterli değildir. Aynı hastanın görüntülerinin hem eğitimde hem değerlendirmede bulunması sonuçları olduğundan iyi gösterebilir. Model, hastalık bulguları yerine görüntünün kaynağına özgü ipuçlarını öğrenmiş olabilir. Kararın neye dayandığı bilinmediğinde bu tür sorunları fark etmek de zorlaşır.

Bu projenin amacı, göğüs röntgenlerini normal ve zatürre olarak sınıflandıran, kararını görsel olarak açıklayan ve bir web arayüzü üzerinden kullanılabilen bir sistem geliştirmektir. Zatürre sınıfı için en az 0,90 F1 değeri hedeflenmiştir. Çalışmada şu sorulara yanıt aranmıştır:

1. Transfer öğrenme, sıfırdan eğitilen basit bir modele göre ne kadar katkı sağlar?
2. Öğrenme oranı, sınıf ağırlığı ve veri çoğaltma sonucu nasıl etkiler?
3. Model hangi görüntülerde hata yapar ve kararını verirken röntgenin neresine bakar?
4. Doğrulama setindeki başarı, ayrı bir test setinde korunur mu?

Çalışmada bölünme hasta bazlı yapılmış, model ve karar eşikleri yalnızca doğrulama setiyle seçilmiş, test seti bu seçimler dondurulduktan sonra bir kez değerlendirilmiştir. Rapor şu şekilde düzenlenmiştir: Bölüm 2 ilgili çalışmaları, Bölüm 3 veri setini, Bölüm 4 yöntemi, Bölüm 5 sonuçları sunar. Bölüm 6 sonuçları tartışır, Bölüm 7 sınırlılıkları, Bölüm 8 ise genel sonucu verir.

---

## 8. Sonuç

Bu çalışmada dört model aynı veri bölünmesi ve aynı eğitim koduyla karşılaştırılmış, final model olarak seçilen ResNet50 test setinde 0,935 F1 ile hedeflenen 0,90 değerini aşmıştır. Başta sorulan sorulara verilen yanıtlar şöyledir:

1. **Transfer öğrenme belirgin katkı sağlamıştır.** ResNet50, baseline modele göre hata sayısını doğrulama setinde 38'den 11'e, test setinde 83'ten 54'e indirmiştir.
2. **Ablasyonda en büyük etki öğrenme oranında görülmüştür.** Varsayılan değerden (1e-4) iki yönde sapmak da F1'i düşürmüştür. Sınıf ağırlığının kaldırılması yanlış alarmları artırmış, veri çoğaltmanın doğrulama setinde belirgin bir faydası görülmemiştir. Tüm farklar küçüktür ve tek seed ile ölçülmüştür; tekrarlı deneylerle doğrulanmalıdır.
3. **Hatalar rastgele dağılmamaktadır.** Yanlış alarmlar hem doğrulama hem test setinde NORMAL2 grubunda daha sıktır. İncelenen örneklerde ResNet50'nin ısı haritaları akciğer alanlarında yoğunlaşmış, hiçbir modelde "R" işaretine odaklanma görülmemiştir. EfficientNet-B0 ise benzer F1'e rağmen dikkatini sık sık akciğer dışına yöneltmiştir.
4. **Doğrulama başarısı test setinde tam olarak korunmamıştır.** Zatürreyi yakalama oranı yüksek kalmış (0,995), ancak normal görüntülerdeki yanlış alarm oranı %2,5'ten %22,2'ye çıkmıştır.

Sistem, röntgen yükleyip tahmini ve ısı haritasını gösteren bir web arayüzüyle (PnömoNet) birlikte sunulmuştur.

Test setindeki düşüş, tek bir veri setinde elde edilen yüksek doğrulama değerlerinin gerçek kullanım başarısı olarak yorumlanmaması gerektiğini göstermektedir. Sistem bu hâliyle klinik kullanıma uygun değildir; eğitim amaçlı bir prototiptir.

**Gelecek çalışmalar.** Öncelikli adımlar şunlardır:

- Görüntüleri en-boy oranını koruyarak boyutlandırmak ve olası geometrik kestirmeyi sınamak
- Modeli başka hastanelerin ve yetişkin hastaların görüntüleriyle değerlendirmek
- Karar eşiğini, kullanılacağı kurumun verisiyle yeniden ayarlamak ve olasılıkları kalibre etmek
- Deneyleri birden fazla seed ile tekrarlamak
- Isı haritalarını uzman işaretlemeleriyle nicel olarak doğrulamak
