# Sebze Görüntü Sınıflandırma — Proje Raporu

**Ders:** YZO 201 – Yapay Sinir Ağları ve Derin Öğrenme
**Problem:** 15 sınıflı görüntü sınıflandırma (image classification)
**Yöntem:** (1) Kendi tasarladığım CNN (**SebzeCNN**, VGG tarzı), **sıfırdan** eğitildi — hazır ağırlık kullanılmadı (Bölüm 4–9). (2) Gerçek dünyaya genelleme için ImageNet'te eğitilmiş **ResNet18** ile transfer learning; hiç bakılmamış bir dış veri setinde ölçüldü (Bölüm 10). (3) Geliştirme turu: ResNet50, gövde tamamen donuk; 15 sınıfın hepsini içeren ikinci bir final testte ölçüldü (Bölüm 11). (4) Üçüncü tur: slayttaki diğer seçenekler (daha derin ResNet'ler, VGG16, internet ölçekli ön-eğitim, topluluk, çok ölçekli TTA) denendi; iki yeni final testte ölçüldü (Bölüm 12)
**Donanım:** NVIDIA RTX 4060 Laptop GPU (8 GB) · PyTorch 2.6 (CUDA)
**Kod:** Tek dosya — `sebze_projesi.py` (kontroller + LR araması + tanı koşusu + ana model + 13 deney + dış testler + genelleme + final dış test + geliştirme turu + final test 2 + geliştirme turu 3 + final test 3). Tüm sayısal sonuçlar `sonuclar.json` dosyasındadır.

---

## 1. Problem Tanımı
Bir sebze fotoğrafının 15 sebze türünden hangisine ait olduğunu otomatik olarak tahmin eden bir derin öğrenme modeli geliştirmek. Bu, çok sınıflı bir **görüntü sınıflandırma** problemidir (CS231n Ders 5).

**Amaç:** Hazır bir modelin bilgisini ödünç almadan, modele "görmeyi" **sıfırdan** öğretmek ve sonucu en dürüst biçimde ölçmek. Bu nedenle ana model rastgele ağırlıklarla başlatılan, kendi tasarladığım bir evrişimli sinir ağıdır. Hazır model (transfer learning) önce yalnızca bir **karşılaştırma deneyiydi** (D13). Dış testler sıfırdan eğitilen modelin farklı koşullarda çöktüğünü gösterince (Bölüm 9), gerçek dünya başarısını artırmak için transfer learning önceden yazılmış bir seçim kuralıyla yeniden değerlendirildi ve hiç bakılmamış bir dış veri setinde ölçüldü (Bölüm 10). Ardından model, ikinci bir hiç bakılmamış test seti ayrılarak geliştirildi (Bölüm 11). Son turda slayttaki diğer seçenekler denendi ve sonuç iki yeni test setinde ölçüldü (Bölüm 12).

## 2. Veri Seti
- **Ad / kaynak:** Vegetable Image Dataset (Kaggle)
- **İçerik:** 15 sebze türüne ait fotoğraflar; tümü 224×224 piksel, RGB, `.jpg`.
- **Bölünme (veri setiyle hazır gelir):**

| Bölüm | Görüntü | Sınıf başına | Görevi |
|---|---|---|---|
| train | 15.000 | 1.000 | Modeli eğitmek |
| validation | 3.000 | 200 | Tüm kararlar: LR, epoch sayısı, seçilen epoch, deney karşılaştırmaları |
| test | 3.000 | 200 | Final ölçüm — yalnızca ana model eğitimi bittikten sonra |

- **Sınıflar (15):** Bean, Bitter_Gourd, Bottle_Gourd, Brinjal, Broccoli, Cabbage, Capsicum, Carrot, Cauliflower, Cucumber, Papaya, Potato, Pumpkin, Radish, Tomato.
- Sınıflar tam **dengeli** olduğu için doğruluk (accuracy) yanıltıcı olmayan bir ölçüdür.

## 3. Önişleme ve Veri Çoğaltma

### 3.1 Önişleme
- **Boyut 128×128:** Görüntüler 224×224'ten 128×128'e küçültüldü. Sıfırdan eğitimde hesap maliyetini yaklaşık 3 kat azaltır. Çözünürlüğün etkisi D12 deneyinde (64×64) ölçüldü.
- **Normalizasyon (Ders 6, s.68):** Her renk kanalından o kanalın ortalaması çıkarılıp standart sapmasına bölündü. Değerler ImageNet'ten değil, **kendi eğitim setimden** hesaplandı (sadece train; val/test'e aynı değerler uygulandı):
  - Ortalama (R, G, B) = (0,469; 0,464; 0,343) · Standart sapma = (0,230; 0,224; 0,239)
- **Bellekte tutma:** Görüntüler bir kez okunup ekran kartının belleğinde saklandı. Bu yalnızca hız içindir; her epoch'ta 15.000 JPEG'in diskten yeniden açılmasını önler, sonuçları etkilemez.

### 3.2 Data augmentation (Ders 6, s.72–76) — yalnızca eğitimde
- **Yatay çevirme:** Her görüntü %50 olasılıkla aynalanır (s.73).
- **Rastgele kırpma:** Görüntünün kenarlarına 8 piksel eklenir (ayna yansıması ile), ardından rastgele bir 128×128 parça kesilir. Sebze görüntüde birkaç piksel kaymış olur (s.74).
- Validation ve test görüntülerine augmentation **uygulanmaz**; ölçüm görüntünün kendisi üzerinde yapılır.

## 4. Model: SebzeCNN (kendi tasarımım)

### 4.1 Mimari
VGG'nin fikri izlendi (Ders 6, s.36): küçük **3×3 evrişimlerin** üst üste konması ve her blokta **2×2 max pooling** ile boyutun yarıya indirilmesi. Boyut küçülürken kanal (özellik) sayısı artırıldı.

Her blok: `[3×3 Conv → BatchNorm → ReLU] × 2 → 2×2 MaxPool`

| Katman | Çıkış boyutu (kanal × yükseklik × genişlik) | Parametre |
|---|---|---|
| Giriş | 3 × 128 × 128 | — |
| Blok 1 (32 kanal) | 32 × 64 × 64 | 10.272 |
| Blok 2 (64 kanal) | 64 × 32 × 32 | 55.680 |
| Blok 3 (128 kanal) | 128 × 16 × 16 | 221.952 |
| Blok 4 (256 kanal) | 256 × 8 × 8 | 886.272 |
| Blok 5 (256 kanal) | 256 × 4 × 4 | 1.181.184 |
| Düzleştirme (flatten) | 4.096 | — |
| Dropout (p = 0,5) | 4.096 | — |
| Tam bağlı katman | 15 | 61.455 |
| **Toplam** | | **2.416.815** |

Tüm parametreler eğitilir; başlangıçta hiçbiri hazır değildir.

### 4.2 Bileşenlerin gerekçesi
- **3×3 evrişim (Ders 5; Ders 6, s.37–44):** İki 3×3 evrişim üst üste, tek bir 5×5 evrişimle aynı alanı görür ama daha az parametre kullanır (C kanal için 18·C² yerine 25·C²) ve araya bir ReLU daha girer. Slayttaki "Neden küçük filtreler?" sorusunun cevabı budur.
- **ReLU (Ders 5, s.64–69):** Doğrusal olmayanlık sağlar; sigmoid gibi gradyanı küçültmez.
- **Max pooling (Ders 5, s.98–106):** Boyutu yarıya indirir, hesabı azaltır, küçük kaymalara karşı dayanıklılık kazandırır.
- **BatchNorm (Ders 6, s.9–13; Ders 3, s.21):** Her evrişimin çıktısını batch istatistikleriyle normalize eder. Eğitimi kararlı ve hızlı yapar. Etkisi D5 deneyinde ölçüldü.
- **Dropout p = 0,5 (Ders 6, s.16–20):** Eğitimde sınıflandırıcı girişinin yarısı rastgele sıfırlanır; ağ tek bir özelliğe bağımlı kalmaz. Slaytta 0,5 "yaygın değer" olarak geçer. Etkisi D4 deneyinde ölçüldü.
- **Kaiming başlatma (Ders 6, s.60–66):** Evrişim ağırlıkları std = √(2 / giriş sayısı) ile başlatıldı. Böylece sinyal katmanlar boyunca ne sönüyor ne de patlıyor.
- **Son katmanın küçük başlatılması:** Bölüm 5.1'deki başlangıç kaybı kontrolüne göre ayarlandı.

### 4.3 Eğitim ayarları
| Ayar | Değer | Gerekçe |
|---|---|---|
| Kayıp fonksiyonu | Cross-entropy (softmax dahil) | Çok sınıflı sınıflandırmanın standart kaybı (Ders 2, s.67–78) |
| Optimizer | Adam | Parametre başına uyarlanan adım büyüklüğü (Ders 3, s.69–76) |
| Learning rate | 1e-4 | İki aşamalı LR aramasıyla seçildi (Bölüm 5.2) |
| Batch size | 64 | 8 GB belleğe rahatça sığar; BatchNorm istatistikleri için yeterince büyük |
| Epoch | 30 | 40 epoch'luk tanı koşusuyla seçildi (Bölüm 5.3) |
| Seçilen ağırlıklar | Validation doğruluğu en yüksek epoch | Hiperparametre validation ile seçilir (Ders 2, s.40) |
| Weight decay (L2) | Yok | D9 deneyinde ölçüldü |

## 5. Hiperparametrelerin Seçimi (Ders 6, s.89–95'teki adımlar)
Hiperparametreler tahminle değil, slayttaki adımlar sırayla izlenerek ve **yalnızca validation** sonuçlarına bakılarak seçildi.

### 5.1 Adım 1–2: Kontroller
**Adım 1 — Başlangıç kaybı.** Henüz hiçbir şey öğrenmemiş bir model 15 sınıfın her birine yaklaşık 1/15 olasılık vermelidir. Bu durumda beklenen kayıp −ln(1/15) = ln(15) = **2,708** olur.

| Deneme | Başlangıç kaybı | Yorum |
|---|---|---|
| Son katman Kaiming ile | 4,61 | Çok yüksek: model daha hiçbir şey öğrenmeden bazı sınıflara aşırı emin |
| Son katman std = 0,01 | 3,11 | Hâlâ yüksek |
| Son katman std = 0,001 | **2,713** | Beklenen değer ✓ |

Bu kontrol gerçek bir başlatma sorununu yakaladı. Son katman küçük değerlerle başlatılarak düzeltildi.

**Adım 2 — Küçük bir örneği ezberletme.** Model 100 eğitim görüntüsü üzerinde (dropout kapalı) eğitildi. 50 adımda eğitim doğruluğu **%100**'e, kayıp ~0'a indi. Bu, modelin ve eğitim kodunun doğru çalıştığını gösterir; model öğrenebiliyor.

### 5.2 Adım 3–5: Learning rate araması
**Kaba arama (3 epoch).** Slaytta önerilen değerler denendi:

| Learning rate | 3. epoch val doğruluğu | Yorum |
|---|---|---|
| 1e-1 | %6,7 | Iraksadı; rastgele tahmin seviyesi (1/15) |
| 1e-2 | %67,5 | Öğreniyor ama çok yavaş ve dalgalı |
| 1e-3 | %91,0 | İyi |
| 1e-4 | **%96,8** | En iyi |

**İnce arama (8 epoch).** Kısa ufuk yavaş bir LR'yi kayırabileceği için en iyi bölge daha uzun eğitildi:

| Learning rate | En iyi val (8 epoch) | Son üç epoch'un val değerleri | Davranış |
|---|---|---|---|
| 1e-3 | %97,6 | 93,3 → 96,8 → 97,6 | Dalgalı (bir epoch'ta %95,5'ten %88,4'e düştü) |
| 3e-4 | %98,7 | 96,0 → 98,7 → 97,3 | Biraz dalgalı |
| **1e-4** | **%98,9** | 95,5 → 98,6 → 98,9 | En yüksek ve en kararlı |

**Seçim: LR = 1e-4.**

### 5.3 Adım 5–6: Tanı koşusu ve epoch sayısı
Seçilen ayarlarla 40 epoch'luk bir tanı koşusu yapıldı ve eğrilere bakıldı (Ders 6, s.91–94).

![Tanı koşusu: 40 epoch boyunca kayıp ve doğruluk eğrileri](tani_kosusu.png)

- Val doğruluğu **~15. epoch'ta %99,5'e** ulaşıp platoya giriyor.
- Sonraki 25 epoch'taki toplam kazanç en fazla +0,2 puan (en iyi: %99,7, epoch 39).
- **Ezberleme yok:** Train doğruluğu %100'e ulaşsa da val kaybı yükselmiyor (en düşük değer 0,009). Slayttaki "train ile val arasında büyük açık" belirtisi görülmüyor.
- Val eğrisinde geçici düşüşler var (örneğin 18. epoch'ta %97,2). Yeni bir en iyi değere ulaşmadan geçen süre bazen 12 epoch'a kadar uzuyor.

**Seçim: 30 epoch** (platonun başladığı noktanın iki katı; 30'dan sonra anlamlı bir kazanç yok).

### 5.4 Hangi epoch'un ağırlıkları kullanılıyor?
30 epoch'un tamamı koşar. **Validation doğruluğu en yüksek olan epoch'un** ağırlıkları saklanır ve sonuçta o kullanılır. Epoch seçimi de bir hiperparametre seçimidir ve validation ile yapılır (Ders 2, s.40).

> **Dürüst not — ilk deneme:** Ana model ilk olarak *early stopping* ile eğitildi (val doğruluğu 6 epoch boyunca artmazsa durdur). Seed 0, 10. epoch'taki geçici bir düşüşten sonra 14. epoch'ta, plato bölgesine girmeden durduruldu (en iyi val %99,13, epoch 8). Validation eğrilerinde bekleme süresinin 12 epoch'a kadar çıkabildiği görüldüğü için early stopping kaldırıldı ve yerine yukarıdaki yöntem kullanıldı. Bu karar yalnızca validation eğrilerine dayanır. (Early stopping slaytlarda adıyla geçmez; en yakın karşılığı Ders 6, s.91–94'teki "eğrilere bak" adımıdır.)

## 6. Ana Model Sonuçları

### 6.1 Üç bağımsız eğitim (seed 0, 1, 2)
Ekran kartındaki hesaplar her çalıştırmada bit düzeyinde birebir aynı olmadığından, tek bir koşu şansa bağlı küçük bir oynama içerir. Bu yüzden ana model 3 farklı seed ile eğitildi ve sonuç ortalama ± standart sapma olarak verildi (Ders 2, s.44). Test setine her model için **eğitim bittikten sonra bir kez** bakıldı.

| Seed | En iyi epoch | Train doğruluğu | Val doğruluğu | **Test doğruluğu** |
|---|---|---|---|---|
| 0 | 21 | %99,93 | %99,73 | **%99,57** (13 hata) |
| 1 | 18 | %99,97 | %99,67 | **%99,53** (14 hata) |
| 2 | 27 | %100,0 | %99,73 | **%99,47** (16 hata) |
| **Ortalama ± std** | | | %99,71 ± 0,03 | **%99,52 ± 0,04** |

**Sonuç: Hiçbir hazır ağırlık kullanmadan, sıfırdan eğitilen CNN test setinde %99,52 ± 0,04 doğruluğa ulaştı.** Üç eğitim arasındaki fark yaklaşık 1–3 görüntüdür; sonuç tutarlıdır.

Test doğruluğunun val doğruluğundan sürekli ~0,2 puan düşük olması beklenen bir durumdur: Epoch, val doğruluğuna bakılarak seçildiği için val sonucu hafifçe iyimserdir. Test setinin ayrı tutulmasının nedeni de budur.

### 6.2 Eğitim süreci (seed 0)
![Ana modelin eğitim eğrileri (seed 0)](egitim_grafigi.png)

Kayıp hızla düşüyor; train ve val eğrileri 30 epoch boyunca birbirine çok yakın seyrediyor. En iyi val doğruluğu 21. epoch'ta.

### 6.3 Sınıf bazında doğruluk (seed 0, test)
| Sınıf | Doğruluk | Sınıf | Doğruluk |
|---|---|---|---|
| Bean | %99,0 | Cucumber | %100 |
| Bitter_Gourd | %99,0 | Papaya | %100 |
| Bottle_Gourd | %100 | Potato | %100 |
| Brinjal | %99,0 | Pumpkin | %100 |
| Broccoli | %99,5 | Radish | %100 |
| Cabbage | %99,5 | Tomato | %99,0 |
| Capsicum | %98,5 | Carrot | %100 |
| Cauliflower | %100 | | |

15 sınıfın 8'i %100. En düşük sınıf Capsicum (%98,5).

### 6.4 Confusion matrix ve hata analizi
![Confusion matrix (test, seed 0)](confusion_matrix.png)

Toplam 13 hata (3.000 görüntü). En çok karışan çift (gerçek → tahmin):

| Gerçek → Tahmin | Hata |
|---|---|
| Capsicum → Tomato | 2 |
| Diğer 11 çift (her biri) | 1 |

**Yorum:** En sık hata, ikisi de kırmızı, parlak ve yuvarlak olabilen **dolmalık biber ve domates** arasında. Kalan 11 hata farklı sınıflara dağılmış tekil hatalar; sistematik bir karışma deseni yok.

## 7. Deneyler (13 kontrollü deney)
Her deneyde ana modelin ayarlarından **yalnızca bir şey** değiştirildi. Hepsi seed 0 ile, aynı 30 epoch ve aynı epoch seçim kuralıyla eğitildi. **Karşılaştırmalar yalnızca validation ile yapıldı; test setine dokunulmadı.**

**Farkı yorumlama kuralı:** Aynı ayarla yapılan iki eğitim bile farklı sonuç verebilir. D1 ile ana modelin seed 0 eğitimi birebir aynı ayarlara sahip, ama val sonuçları %99,67 ve %99,73 çıktı. Ana modelin üç seed'i arasındaki standart sapma da 0,03 puan. Bu nedenle **0,1 puandan (3 görüntüden) küçük farklar anlamlı sayılmadı.**

| Deney | Değişen ayar | Eğitilen parametre | Train | **Val** | Fark | Süre |
|---|---|---|---|---|---|---|
| D1 | Baseline (ana modelin ayarları) | 2,42 M | %99,90 | **%99,67** | — | 13 dk |
| D2 | MLP: evrişim yok (Ders 4) | 25,17 M | %90,33 | **%86,90** | −12,77 | 1,5 dk |
| D3 | Augmentation yok | 2,42 M | %100 | %99,70 | +0,03 | 13 dk |
| D4 | Dropout yok | 2,42 M | %99,90 | %99,60 | −0,07 | 13 dk |
| D5 | BatchNorm yok | 2,41 M | %99,97 | **%99,07** | −0,60 | 11 dk |
| D6 | Sığ ağ (3 blok) | 0,78 M | %100 | **%98,97** | −0,70 | 11 dk |
| D7 | Dar ağ (yarı kanal) | 0,62 M | %99,93 | %99,23 | −0,44 | 6 dk |
| D8 | SGD + momentum (lr = 1e-2) | 2,42 M | %100 | %99,63 | −0,04 | 13 dk |
| D9 | L2 / weight decay (1e-4) | 2,42 M | %100 | %99,57 | −0,10 | 13 dk |
| D10 | Eğitim verisinin %25'i (3.750) | 2,42 M | %100 | **%98,50** | −1,17 | 4 dk |
| D11 | Eğitim verisinin %50'si (7.500) | 2,42 M | %100 | %99,23 | −0,44 | 7 dk |
| D12 | Giriş 64×64 | 2,37 M | %99,90 | %99,50 | −0,17 | 3 dk |
| D13 | Transfer learning referansı (ResNet18, ImageNet, donmuş) | 7.695 | %99,67 | %99,50 | −0,17 | 2,5 dk |

![Deney karşılaştırması (validation)](deney_karsilastirma.png)

### 7.1 Bulgular
**1. Evrişim şart (D2).** Evrişimsiz düz sinir ağı, CNN'den 10 kat fazla parametreye (25,2 M) sahip olmasına rağmen %86,9'da kaldı; CNN'in 12,8 puan gerisinde. MLP görüntüyü düz bir sayı listesine çevirir ve hangi pikselin hangisinin yanında olduğu bilgisini kaybeder. CNN ise komşu piksellerdeki kenar, doku ve şekil desenlerini yakalar (Ders 5).

**2. BatchNorm belirgin fayda sağlıyor (D5).** BatchNorm kaldırılınca val doğruluğu 0,6 puan düştü ve öğrenme yavaşladı: 3. epoch'ta val %91,0 iken baseline'da %96,6.

**3. Model kapasitesi önemli (D6, D7).** Model küçültüldüğünde doğruluk düştü. Derinliği azaltmak (D6, −0,70) genişliği azaltmaktan (D7, −0,44) daha zararlı oldu. Sığ ağda görüntü yalnızca 3 kez küçüldüğü için son katmanlar sebzenin bütününü kapsayan büyük şekilleri göremiyor.

**4. Daha fazla veri = daha iyi sonuç ve daha az ezberleme (D10, D11).** Veri azaldıkça hem val doğruluğu düştü hem de train–val açığı büyüdü:

| Eğitim görüntüsü | Val doğruluğu | Train − val açığı |
|---|---|---|
| 15.000 (D1) | %99,67 | 0,23 puan |
| 7.500 (D11) | %99,23 | 0,77 puan |
| 3.750 (D10) | %98,50 | 1,50 puan |

Bu, slayttaki "büyük train/val açığı → daha fazla veri bul" önerisinin (Ders 6, s.93) somut bir örneğidir. Yalnızca 3.750 görüntüyle bile %98,5'e ulaşılması, veri setinin temiz ve görece kolay olduğunu gösterir.

**5. Ezberlemeye karşı ek önlemlerin bu veri setinde ölçülebilir etkisi yok (D3, D4, D9).** Augmentation, dropout ve L2 kapatıldığında ya da eklendiğinde farklar 0,1 puanın altında, yani gürültü seviyesinde kaldı. Bunun nedeni, modelin tam veriyle zaten ezberlememesi (train–val açığı yalnızca 0,23 puan). Engellenecek bir ezberleme olmadığı için bu önlemlerin gösterebileceği bir fayda da kalmıyor. Augmentation ve dropout ana modelde bırakıldı, çünkü ana modelin ayarları deneylerden **önce** belirlenmişti. Deney sonucuna göre ayar değiştirmek, validation setine aşırı uyum riski taşırdı; üstelik bu önlemler sonuca zarar vermiyor.

**6. Adam ve SGD + momentum aynı sonuca ulaşıyor (D8).** Fark gürültü seviyesinde (−0,04). Ancak SGD başlangıçta daha yavaş: 5. epoch'ta val %90,0, Adam'da %96,9. Adam'ın seçilme nedeni daha az ayar gerektirmesi ve hızlı yakınsamasıdır (Ders 3, s.69–76).

**7. Çözünürlük (D12).** 64×64 giriş %99,50 verdi ve eğitimi yaklaşık 4 kat hızlandırdı. 128×128'in kazancı küçük (+0,17 puan, yaklaşık 5 görüntü) ama sebzelerin ince doku farklarını korumak için 128 tercih edildi. Tek seed ile ölçüldüğü için bu fark kesin değildir.

**8. Transfer learning ile karşılaştırma (D13).** ImageNet'te eğitilmiş ResNet18 (gövde donmuş, sadece son katman eğitildi) aynı 128×128 girişle %99,50'ye ulaştı ve çok daha hızlıydı (7.695 parametre, 2,5 dakika). **Sıfırdan eğitilen kendi CNN'im (%99,67) hazır modelle aynı seviyeye, hatta biraz üzerine çıktı**, ama bunun için 13 dakika eğitim ve 2,4 milyon parametre gerekti. Yani bu veri setinde hazır modelin avantajı doğrulukta değil, **hız ve maliyette**. Bu sonuç, slaytın "1 milyondan az görüntü varsa transfer learning kullan" önerisiyle (Ders 6, s.87) uyumludur. Slayt, veri çok olduğunda sıfırdan eğitimi de bir seçenek olarak gösterir (s.86); bu projede bu seçenek bilerek, modelin kendi başına öğrenip öğrenemediğini ölçmek için tercih edildi. (ResNet18 224×224 girişle eğitilmiştir; 128×128 onun için ideal boyut değildir.)

## 8. Metodoloji: Veri Sızıntısı ve Ezberleme Kontrolü
- **Test seti hiçbir kararda kullanılmadı.** LR, epoch sayısı, seçilen epoch, mimari ve 13 deneyin karşılaştırması yalnızca validation ile yapıldı. Test setine yalnızca kodun 4. bölümünde (ana model), her seed'in eğitimi bittikten sonra bir kez ve ağırlık güncellemesi olmadan (`torch.no_grad()`) bakıldı.
- **Normalizasyon değerleri yalnızca train setinden** hesaplandı; val/test istatistikleri hiçbir yerde kullanılmadı.
- **Ezberleme yok:** Train %99,9–100, val %99,7, test %99,5. Train ile test arasındaki fark yaklaşık 0,4 puan (12 görüntü). Slayttaki ölçüte göre (Ders 6, s.93) "büyük açık" yok.
- **Kopya görüntü kontrolü:** Test setinde eğitim görüntüsünün neredeyse aynısı olan 68 görüntü bulundu (bkz. 9.1). Bunlar çıkarıldığında test doğruluğu değişmiyor (%99,57 → %99,56). Yüksek doğruluk kopyalardan kaynaklanmıyor.
- **Dış testlerde (Bölüm 9) model değiştirilmedi.** Kayıtlı seed 0 modeli olduğu gibi kullanıldı; sonuçlara göre hiçbir ayar değiştirilmedi ve model yeniden eğitilmedi.
- **Bölüm 10'da Fruits-360 bilerek model seçimi için kullanıldı.** Bu yüzden onun sonucu artık iyimserdir. Başarı iddiası, hiç bakılmamış ikinci bir dış veri setine (Kaggle) dayanır. Seçim kuralı, eşleme kuralı ve ek ölçümler sonuçtan önce yazıldı. Final dış test görüntüleri tüm eğitimler bittikten sonra bir kez, yalnızca tahmin için okundu; sonucuna göre hiçbir şey değiştirilmedi.

## 9. Dış Testler ve Dayanıklılık
Test seti, eğitim setiyle **aynı kaynaktan** geliyor: aynı veri setinin, benzer koşullarda çekilmiş fotoğrafları. %99,5 bu yüzden modelin "bu veri setinde" ne kadar iyi olduğunu gösterir; farklı koşullarda ne yapacağını göstermez. Bunu ölçmek için üç ek test yapıldı (kodun 6. bölümü). Bu bölümdeki yöntemler ders slaytlarında yoktur; amaçları yalnızca ölçümdür.

### 9.1 Kopya görüntü kontrolü
Her test görüntüsü için eğitim setindeki en benzer görüntü iki yöntemle arandı:
- **dHash:** Görüntü gri tona çevrilip 9×8'e küçültülür ve yan yana pikseller karşılaştırılarak 64 bitlik bir özet çıkarılır. 932 test görüntüsü, eğitimdeki bir görüntüden en fazla 5 bit farklı çıktı. Ancak dHash kaba bir özettir: aynı arka plan ve kompozisyon da yakın sonuç verir (bu çiftlerde ortalama piksel farkı 0–255 ölçeğinde 7–16).
- **Piksel farkı:** Görüntüler 32×32'ye küçültülüp piksel piksel karşılaştırıldı (RMS fark, 0–255). Neredeyse aynı (RMS ≤ 5) olan test görüntüsü yalnızca **68** (%2,3). Bunlar aynı çekim serisinden kareler: aynı el, aynı sebze, aynı arka plan (`kopya_kontrolu.png`). Medyan fark 26,5.

| Test seti (seed 0 modeli) | Görüntü | Doğruluk |
|---|---|---|
| Tamamı | 3.000 | %99,57 |
| Neredeyse aynı 68 görüntü çıkarılınca | 2.932 | %99,56 |
| dHash ile benzeyen 932 görüntünün hepsi çıkarılınca | 2.068 | %99,37 |

**Sonuç:** Kopyalar çıkarılınca doğruluk değişmiyor. Yüksek doğruluk ezberlenmiş kopyalardan değil, modelin bu veri setini gerçekten öğrenmesinden geliyor.

### 9.2 Bozulma testi
Test görüntülerine yapay bozulmalar uygulanıp aynı model tekrar ölçüldü:

Bozulmasız doğruluk: **%99,6**.

| Bozulma | Hafif | Orta | Güçlü |
|---|---|---|---|
| Bulanıklık (σ = 1 / 2 / 3 piksel) | %64,2 | %45,4 | %41,7 |
| Gürültü (std = 0,05 / 0,1 / 0,2) | %34,2 | %15,1 | %8,1 |
| Karartma (parlaklık ×0,7 / ×0,5) | %70,2 | %28,6 | – |
| Aydınlatma (parlaklık ×1,3 / ×1,6) | %82,2 | %48,3 | – |
| JPEG sıkıştırma (kalite 30 / 10) | %97,4 | %89,4 | – |
| Döndürme (15° / 30°) | %98,5 | %94,5 | – |
| Gri ton (renk yok) | %40,1 | – | – |

![Bozulma testi](bozulma_testi.png)

**Bulgular:**
- JPEG sıkıştırması ve küçük döndürmeler modeli pek etkilemiyor (%89–98).
- **Bulanıklık, gürültü, parlaklık değişimi ve renk kaybı doğruluğu çok düşürüyor.** Hafif bir gürültü (piksel başına ±13 civarı) bile doğruluğu %34'e indiriyor. Renk kaldırılınca %40'a düşüyor; yani model büyük ölçüde renge dayanıyor.
- Nedeni: Eğitimde yalnızca yatay çevirme ve kırpma kullanıldı. Model bulanık, gürültülü ya da farklı ışıkta bir görüntü hiç görmedi. Ayrıca D3 deneyinde augmentation'ın etkisi yok çıkmıştı; bu bulgu yalnızca **aynı kaynaktan gelen** validation seti için geçerli. Validation seti dayanıklılığı ölçmüyor.

### 9.3 Dış veri seti: Fruits-360
**Veri:** Fruits-360'ın Test bölümü (github.com/fruits-360/fruits-360-100x100, lisans CC BY-SA 4.0). Sebzeler bir motorla döndürülüp webcam ile filme alınmış, arka planı beyaza boyanmış, görüntüler 100×100 piksel. Bizim veri setiyle **ortak 10 sınıf** var (Bean, Brinjal, Cabbage, Capsicum, Carrot, Cauliflower, Cucumber, Papaya, Potato, Tomato). Toplam 54 klasör, **9.332 görüntü**.

**Kurallar** (model çalıştırılmadan önce yazıldı; `data/fruits360_esleme.json`):
- Fruits-360'ın etiket adı bizim sınıf adımızla ya da bilinen eş anlamlısıyla aynıysa eşlendi (Eggplant → Brinjal, Pepper → Capsicum, Bean pod → Bean). Tatlı patates farklı bir bitki olduğu için çıkarıldı. Veri setinin etiketleri değiştirilmedi.
- Model yeniden eğitilmedi; önişleme aynı (128×128, eğitim setinin ortalama/std'si).
- Model yine 15 sınıf arasından seçiyor. Fruits-360'ta olmayan 5 sınıftan birini seçerse bu hata sayılıyor.
- Sınıflar çok dengesiz (Carrot 50, Tomato 3.413 görüntü). Bu yüzden genel doğruluğun yanında **sınıf-dengeli doğruluk** (10 sınıfın doğruluklarının ortalaması) da verildi.

| Ölçü | Doğruluk |
|---|---|
| Kendi test setimiz (aynı kaynak) | %99,57 |
| **Fruits-360, genel** | **%29,9** |
| **Fruits-360, sınıf-dengeli** | **%29,8** |
| Fruits-360, yalnızca ortak 10 sınıf arasından seçim | %30,0 |

| Sınıf | Görüntü | Doğruluk | En sık tahmin |
|---|---|---|---|
| Cauliflower | 234 | %100 | Cauliflower |
| Potato | 451 | %100 | Potato |
| Capsicum | 2.074 | %90,7 | Capsicum |
| Tomato | 3.413 | %6,6 | Capsicum |
| Cabbage | 96 | %1,0 | Potato |
| Bean, Brinjal, Carrot, Cucumber, Papaya | 77–2.297 | %0 | Capsicum / Potato |

![Fruits-360 karışıklık matrisi](fruits360_karisiklik.png)

![Fruits-360 örnekleri](fruits360_ornekler.png)

**Model dış veride çöküyor.** 9.332 tahminin %87'si yalnızca iki sınıf: Capsicum (5.591) ve Potato (2.493). Doğru bilinen sınıflar da tam olarak bu ikisi ve Cauliflower.

**Olası neden: arka plan.** Fruits-360'taki görüntülerin tamamının arka planı beyaz. Bizim eğitim setimizde köşeleri beyaz olan görüntü yalnızca 337 tane (%2,2). Bunların çoğu tam da bu üç sınıfta: **Potato 129, Capsicum 103, Cauliflower 52**. Bu, modelin sebzenin kendisinden çok arka plana ve çekim koşullarına dayandığını gösteren güçlü bir işaret. Model "beyaz arka plan → Potato / Capsicum / Cauliflower" kısayolunu öğrenmiş olabilir. Bu bir ilişkidir, kesin kanıt değildir; kanıtlamak için arka planı değiştirilmiş görüntülerle ayrı bir deney gerekir.

**Notlar:**
- Fruits-360'taki bir sınıfın görüntüleri aynı sebzenin dönen videosundan alınmış karelerdir; birbirine çok benzerler. Bu yüzden 9.332 görüntü, 9.332 bağımsız örnek değeri taşımaz. Klasör bazında bakıldığında da tablo değişmiyor (`sonuclar.json`, `klasor_acc`).
- Bazı Fruits-360 sınıfları görünüş olarak bizimkinden farklı (kırmızı lahana, sarı/olgun salatalık, kuru fasulye kabuğu). Bu farklar sonucu tek başına açıklamıyor: bizim sette de bulunan kırmızı domateslerde bile klasörlerin çoğunda doğruluk %0–9 (yalnızca bir kiraz domates klasöründe %96). Kırmızı dolmalık biber klasörlerinde ise %84–100.
- Bulgular tek model (seed 0) ile ölçüldü. Aynı görüntüleri ikinci kez çalıştırmak GPU'nun belirlenimci olmaması nedeniyle 1 görüntü fark verdi.

**Sonuç:** %99,5'lik test doğruluğu, modelin "sebzeyi tanıdığını" değil, **bu veri setinin koşullarında** sebzeyi tanıdığını gösteriyor. Farklı kamera, ışık ve arka planda model büyük ölçüde başarısız. Bu sonuç modelde hiçbir değişiklik yapmadan, olduğu gibi raporlandı. Bu sorunu çözmek için yapılanlar Bölüm 10'dadır.

## 10. Gerçek Dünyaya Genelleme: Transfer Learning ve Final Dış Test
Bölüm 9, sıfırdan eğitilen modelin farklı koşullarda çöktüğünü gösterdi. Bu bölümün amacı, **eğitim verisine ve sınıflara dokunmadan**, yalnızca ödev rehberinde ve ders slaytlarında bulunan yöntemlerle gerçek dünyadaki başarıyı artırmak ve bunu hiç bakılmamış bir veri setinde dürüstçe ölçmektir (kodun 7. ve 8. bölümleri).

### 10.1 Dürüstlük protokolü
Fruits-360 artık model seçmek için kullanıldığından, onun sonucu bir **doğrulama** sonucudur ve iyimserdir. Başarı iddiası için hiç bakılmamış, ikinci bir dış veri seti ayrıldı. Kurallar sonuçlar görülmeden yazıldı (`sonuclar.json` → `genelleme.protokol`, `data/final_dis_test_esleme.json`).

| Veri | Rolü | Hangi kararda kullanıldı? |
|---|---|---|
| Eğitim seti (15.000) | Ağırlıkların öğrenilmesi | Eğitim |
| Validation (3.000) | En iyi epoch, LR araması, ön eleme (val ≥ %99,0) | Epoch ve LR seçimi |
| Fruits-360 (9.332) | Dış doğrulama | Model seçimi: sınıf-dengeli doğruluğu en yüksek aday |
| Test seti (3.000) | Yalnızca ölçüm | Hiçbiri |
| Kaggle final dış test (1.057) | Yalnızca ölçüm, **bir kez** | Hiçbiri |

- **Seçim kuralı:** validation doğruluğu %99,0 ve üzeri olan adaylar arasından Fruits-360 sınıf-dengeli doğruluğu en yüksek olan seçilir. Test-zamanı augmentation (TTA) da aynı kuralla kabul ya da reddedilir.
- **Final dış testte** yalnızca iki model ölçüldü: eski SebzeCNN ve kuralla seçilen model. Diğer adaylar final teste sokulmadı. Final sonucundan sonra hiçbir model veya ayar değiştirilmedi.
- Final dış test görüntüleri kodda yalnızca 8. bölümde, tüm eğitimler bittikten sonra okunur ve yalnızca tahmin için kullanılır (`torch.no_grad()`, `model.eval()`).
- **Şeffaflık notu:** 8. bölüm birkaç kez çalıştırıldı: ilk kez otomatik olarak, sonra önceden kaydedilen ek ölçümler, kopyasız sınıf bazında doğruluk ve şekil düzeni eklendiği için. Ölçülen modeller ve sayılar her çalıştırmada aynıydı. Kopyasız sayıyı asıl sonuç yapma kararı, 44 kopya görüldükten sonra verildi; bu karar daha düşük sayıyı seçtiği için sonucu iyimser yapmaz.

### 10.2 Adaylar ve slayt dayanağı
| Yöntem | Slayt |
|---|---|
| Transfer learning: ImageNet'te eğitilmiş model + son katmanı 15 sınıfa değiştirme | Ders 6, s.84–87 |
| Tüm katmanları ince ayar ("Finetune all model layers") | Ders 6, s.86 |
| Gövdeyi dondurup yalnızca son katmanı eğitme ("Use Linear Classifier on final layer") | Ders 6, s.85 |
| ResNet18 ve ResNet50 mimarisi | Ders 6, s.46–58 |
| Güçlü augmentation: yatay çevirme, rastgele kırpma ve ölçek, parlaklık-kontrast (color jitter), Cutout | Ders 6, s.73–76 |
| Test-zamanı augmentation: sabit kırpımların ortalaması (4 köşe + merkez, her biri aynalı = 10 görüntü) | Ders 6, s.74 |
| AdamW, cosine LR azaltma | Ders 3, s.74–78 ve s.83–86 |
| İnce ayar için LR araması (2 epoch, 4 değer, en düşük val kaybı) | Ders 6, s.89–90 |

Transfer learning modelleri 224×224 giriş ve ImageNet normalizasyonu kullanır (ödev rehberindeki ilk plan). İnce ayar LR araması: 1e-3 (val kaybı 0,208), 3e-4 (0,026), **1e-4 (0,019)**, 3e-5 (0,028) → 1e-4.

| Aday | Açıklama | Eğitilen parametre | Validation | Fruits-360 genel | Fruits-360 sınıf-dengeli |
|---|---|---|---|---|---|
| A | Mevcut SebzeCNN (sıfırdan, temel augmentation) | 2.416.815 | %99,73 | %29,3 | %29,5 |
| B | SebzeCNN + güçlü augmentation | 2.416.815 | %99,30 | %22,0 | %26,5 |
| C | ResNet18, tüm katmanlar ince ayar, temel augmentation | 11.184.207 | %99,97 | %44,4 | %54,1 |
| D | ResNet18, tüm katmanlar ince ayar, güçlü augmentation | 11.184.207 | %99,97 | %40,3 | %50,2 |
| **E** | **ResNet18, gövde donuk, yalnızca son katman, temel augmentation** | **7.695** | **%99,70** | **%35,9** | **%54,2** |
| F | ResNet50, tüm katmanlar ince ayar, temel augmentation | 23.538.767 | %99,97 | %32,4 | %48,1 |

**Notlar:**
- A–D birinci turda eğitildi. E ve F, birinci turun sonucu görüldükten sonra (final dış testten önce) ikinci tur olarak eklendi; aynı kurala tabidir.
- A'nın değerleri Bölüm 9'dakinden biraz farklıdır, çünkü burada görüntüler 224×224 önbellekten küçültülür.
- E'de gövdenin ağırlıkları değişmez. Ancak BatchNorm katmanlarının ortalama/varyans istatistikleri (öğrenilen parametre değil) eğitim sırasında bizim veriye göre güncellenir (PyTorch'un eğitim modunun varsayılanı; D13 deneyinde de böyleydi).
- **Kural E'yi seçti.** E ile C arasındaki fark tek seed'de yalnızca 0,1 puandır. Ancak 3 seed'in ortalamasında da E öndedir: %55,0 ± 0,6'ya karşı %50,8 ± 2,5 (C'nin 3 seed'i birinci turda eğitilmişti).
- **Güçlü augmentation iki modelde de Fruits-360 sonucunu düşürdü** (B ve D). Bu yüzden seçilmedi.
- **TTA reddedildi:** E'de validation'ı %99,70'ten %99,77'ye çıkardı, ama Fruits-360'ı %54,2'den %51,4'e düşürdü.

### 10.3 Seçilen model (E): kendi test setimiz ve bozulma testi
| | SebzeCNN (Bölüm 6) | Seçilen model E |
|---|---|---|
| Test doğruluğu (3 seed) | %99,52 ± 0,04 | %99,60 ± 0,07 |
| Validation (3 seed) | %99,7 | %99,70 |
| Fruits-360 sınıf-dengeli (E için seçimde kullanıldı, iyimser) | %29,8 | %55,0 ± 0,6 |
| Eğitim süresi (1 seed) | ~13 dk | ~2,3 dk |

Bozulma testi (test seti, seed 0). Bozulma 224×224 görüntüye uygulanıp sonra modelin giriş boyutuna küçültüldüğü için eski modelin sayıları 9.2'dekinden farklıdır:

| Bozulma | Hafif | Orta | Güçlü |
|---|---|---|---|
| Bulanıklık (σ 1 / 2 / 3) | %92,3 → **%99,2** | %57,6 → **%90,9** | %47,1 → **%71,2** |
| Gürültü (std 0,05 / 0,1 / 0,2) | **%96,1** → %92,3 | %55,8 → **%60,9** | **%21,7** → %13,8 |
| Parlaklık (×0,7 / ×0,5) | %69,1 → **%99,5** | %28,0 → **%98,3** | – |
| Parlaklık (×1,3 / ×1,6) | %84,6 → **%98,9** | %51,2 → **%94,8** | – |
| JPEG (kalite 30 / 10) | **%99,6** → %96,8 | **%98,7** → %75,3 | – |
| Döndürme (15° / 30°) | **%99,3** → %87,5 | **%98,5** → %89,8 | – |
| Gri ton | %40,0 → **%91,8** | – | – |
| **Ortalama** | **%69,3 → %84,1** | | |

Yeni model ışık, renk ve bulanıklığa çok daha dayanıklı. Buna karşılık döndürme, güçlü JPEG sıkıştırması ve güçlü gürültüde eski modelden **daha kötü**.

### 10.4 Final dış test (Kaggle, hiç bakılmamış veri)
**Veri:** Kaggle "Fruits and Vegetables Image Recognition" (kritikseth). İnternet aramasıyla (Bing) toplanmış fotoğraflar, lisans CC0, 36 sınıf. Kaggle üzerinden indirildi.

**Eşleme kuralı (model çalıştırılmadan önce yazıldı):** Yalnızca sınıf adı bizimkiyle aynı ya da doğrudan eş anlamlısı olan 9 sınıf alındı:
- cabbage, capsicum, carrot, cauliflower, cucumber, potato, tomato
- bell pepper → Capsicum
- eggplant → Brinjal
- raddish → Radish

Veri seti chilli pepper, jalepeno, paprika, sweetpotato ve soy beans'i ayrı sınıf olarak verdiği için bunlar alınmadı. Diğer 27 sınıf (elma, muz vb.) bizim 15 sınıfımızda olmadığı için hiç kullanılmadı. Kaggle'ın train/validation/test bölümlerinin hepsi alındı (biz bu veriyle eğitim yapmıyoruz): 1.057 görüntü. Etiketler değiştirilmedi; çizim, yemek fotoğrafı gibi görüntüler de çıkarılmadı.

**Önceden kaydedilen ek ölçümler** (sonuçtan önce, saatiyle): kopya kontrolü, patlıcan görüntülerinin renk kuralıyla "mor" ve "diğer" diye ayrılması, patlıcan hariç sınıf-dengeli doğruluk.

**Kopya kontrolü — beklenmeyen bulgu:** 44 Kaggle görüntüsü, bizim **eğitim setimizdeki bir görüntünün aynısı** çıktı (32×32 piksel RMS ≤ 5; çiftler gözle de kontrol edildi). Bunlar 30 lahana, 8 biber ve 6 karnabahar. İki veri seti de internetten toplandığı için çakışıyor. Önceden yazılan kurala göre (RMS ≤ 5 veya dHash ≤ 5) 51 görüntü çıkarıldı; 7'si gözle bakıldığında farklı fotoğraftır. **Asıl sonuç olarak, model ile eğitim verisi arasında çakışma olmayan bu daha düşük sayıyı veriyorum.**

| Model | Tüm görüntüler (1.057) genel | Tüm görüntüler sınıf-dengeli | **Kopyasız (1.006) genel** | **Kopyasız sınıf-dengeli** |
|---|---|---|---|---|
| Eski SebzeCNN (seed 0) | %43,7 | %41,2 | %41,7 | %39,4 |
| **Seçilen model E (3 seed)** | %69,1 ± 0,9 | %67,1 ± 1,1 | **%67,8 ± 1,0** | **%66,6 ± 1,1** |

Sınıf bazında (kopyasız; E için 3 seed ortalaması):

| Sınıf | n (kopya) | Eski SebzeCNN | Seçilen model E |
|---|---|---|---|
| Brinjal | 104 (0) | %17,3 | %12,8 |
| Cabbage | 112 (31) | %35,8 | %90,1 |
| Capsicum | 218 (9) | %64,1 | %83,9 |
| Carrot | 101 (1) | %11,0 | %62,3 |
| Cauliflower | 99 (6) | %74,2 | %90,3 |
| Cucumber | 114 (2) | %6,2 | %61,0 |
| Potato | 97 (0) | %50,5 | %78,0 |
| Radish | 100 (1) | %25,3 | %41,8 |
| Tomato | 112 (1) | %70,3 | %79,6 |

![Eğitim seti ve final dış test görüntüleri: aynı sınıf adı, farklı görünüm](kapsam_karsilastirma.png)

![Final dış test karışıklık matrisleri](final_karisiklik.png)

![Seçilen modelin yanlış bildiği rastgele örnekler](final_hatalar.png)

**Hatalar nereden geliyor?**
- **Eğitim setinde olmayan çeşitler.** Bizim eğitim setimizdeki patlıcanlar yeşil/alacalı yuvarlak Hint patlıcanı; 1.000 görüntünün hiçbirinde mor piksel oranı %10'u geçmiyor. Kaggle'da ise çoğu mor ya da siyah, uzun patlıcan. Seed 0'da model patlıcanların çoğunu Bean (28) ve Bottle_Gourd (19) sanıyor. Turpta da benzer bir durum var: eğitimdeki turplar beyaz ve uzun; Kaggle'daki kırmızı yuvarlak turpların 31'i domates sanılıyor (seed 0).
- **Önceden kaydedilen mor/diğer ayrımı bu açıklamayı doğrulamadı.** Model iki grupta da başarısız: mor %12,6, diğer %12,9 (n = 37 / 67). Renk kuralı koyu mor ve siyah patlıcanları "diğer" grubuna attığı için bu ayrım zayıf bir testtir. Sonuç olarak patlıcan hatasının nedeni yalnızca renk değil, şekil ve çeşit farkının tamamıdır.
- **Patlıcan hariç** 8 sınıfta sınıf-dengeli doğruluk: eski model %44,2, seçilen model %73,9 ± 1,3.
- **Kaggle verisinin kendi gürültüsü.** "Potato" klasöründe tatlı patates, karikatür ve kızartma; "Cauliflower" klasöründe yemek fotoğrafları var. Kaggle'ın kendi içinde de tekrar eden görüntüler bulunuyor. Bunlar çıkarılmadı (elle seçim öznel olurdu).
- **Modelin gerçek hataları (seed 0).** Net kırmızı domatesler biber (24), havuçlar turp (15) veya brokoli (4), salatalıklar su kabağı (18) sanılıyor. Örneklerde yanlış bilinen havuçların çoğu yapraklı.

### 10.5 Bu bölümün sonucu
- **Transfer learning gerçek dünya başarısını belirgin şekilde artırdı.** Hiç bakılmamış dış veride (kopyasız) doğruluk %41,7'den %67,8'e, sınıf-dengeli doğruluk %39,4'ten %66,6'ya çıktı. Kendi test setimizde de doğruluk düşmedi (%99,60).
- **Fark, sıfırdan eğitimin sınırını gösteriyor.** Görmeyi 15.000 görüntüden öğrenen model, bu veri setinin çekim koşullarını da öğrenmişti. ImageNet'teki milyonlarca görüntüden gelen genel özellikler farklı koşullara çok daha iyi taşınıyor. Bu, slayttaki önerinin (Ders 6, s.87: 1 milyondan az görüntü varsa transfer learning) dış veride ölçülmüş karşılığıdır.
- **Model hâlâ mükemmel değil.** Kendi test setimizdeki %99,6 ile dış verideki %67,8 arasındaki fark büyük. Hataların önemli bir kısmı, eğitim setinin hiç göstermediği çeşitlerden (mor patlıcan, kırmızı turp) geliyor. Eğitim verisi ve sınıflar değiştirilmeden bu fark kapatılamaz.
- Bu ölçümden sonra modeli geliştirmek için ikinci, hiç bakılmamış bir test seti ayrıldı (Bölüm 11).


## 11. Geliştirme Turu ve İkinci Final Test (Bangladeş pazar fotoğrafları)
Kaggle sonucu ölçüldükten sonra modelde değişiklik yapmak, Kaggle'ı da bir doğrulama setine çevirir. Bu yüzden modeli geliştirmeden önce **yeni, hiç bakılmamış ve 15 sınıfımızın hepsini içeren** bir test seti ayrıldı. Eğitim verisi ve sınıflar yine değiştirilmedi (kodun 9. ve 10. bölümleri).

### 11.1 Protokol
Kurallar, adaylar ve ölçülecek modeller **veri indirilmeden önce** saatiyle `data/final_test_2_esleme.json` dosyasına yazıldı. Geliştirme sonucu ve seçim kararı da final testten önce aynı dosyaya eklendi.

| Veri | Rolü |
|---|---|
| Eğitim (15.000), validation (3.000), test (3.000) | Değişmedi |
| Fruits-360 (9.332) ve Kaggle (kopyasız 1.006) | **Geliştirme seti:** model seçimi bunlarla yapıldı, sonuçları iyimser |
| **Final test 2 (866)** | Yalnızca ölçüm, **bir kez**, yalnızca 3 model: eski SebzeCNN, E ve kuralla seçilen yeni model |

- **Geliştirme puanı** = (Fruits-360 sınıf-dengeli + Kaggle kopyasız sınıf-dengeli) / 2. Validation ≥ %99,0 şartı korundu.
- **Seçim kuralı:** En iyi aday seed 0'da E'yi geçerse 3 seed ile eğitilir. 3 seed ortalaması da E'nin 3 seed ortalamasını geçerse yeni model olur; geçemezse E kalır.
- Adayların ayarları E ile aynıdır (224×224, temel augmentation, AdamW lr 1e-3, cosine, 10 epoch). Learning rate ve epoch geliştirme setlerine bakılarak ayarlanmadı.

### 11.2 Adaylar: BatchNorm istatistikleri de donmalı mı?
E'de gövdenin ağırlıkları donuktu, ama BatchNorm'un ortalama/varyans istatistikleri eğitim sırasında bizim veriye göre güncelleniyordu (10.2). Slayt "Freeze these from pretrained model" diyor (Ders 6, s.83); gövdeyi **tamamen** dondurmak bu istatistikleri de sabit tutmak demektir. Slayt ayrıca küçük veride "Try another pretrained model" öneriyor (Ders 6, s.86). Bu iki fikir, E ile birlikte 2×2 bir düzen oluşturur:

| Aday | Model | BatchNorm istatistikleri | Validation | Fruits-360 sınıf-dengeli | Kaggle kopyasız sınıf-dengeli | **Puan** |
|---|---|---|---|---|---|---|
| E | ResNet18 | Güncellenir | %99,70 | %54,2 | %66,2 | 60,2 |
| G | ResNet18 | **Donuk** | %99,77 | %59,9 | %69,7 | 64,8 |
| **H** | **ResNet50** | **Donuk** | **%99,73** | **%58,0** | **%75,1** | **66,6** |
| I | ResNet50 | Güncellenir | %99,73 | %40,9 | %66,3 | 53,6 |

(Seed 0. Son katmanda eğitilen parametre: ResNet18'de 7.695, ResNet50'de 30.735.)

- **BatchNorm istatistiklerini dondurmak iki mimaride de puanı artırdı:** ResNet18'de 60,2 → 64,8, ResNet50'de 53,6 → 66,6. Muhtemel açıklama: istatistikler bizim eğitim setimize uyarlandığında, özellikler bu veri setinin çekim koşullarına da uyuyor; ImageNet istatistikleri daha genel kalıyor.
- **H, kurala göre seçildi.** 3 seed puanları: 66,58 / 66,65 / 67,93, ortalama **67,05**. E'nin 3 seed ortalaması 60,81.
- **H'nin kendi test setimizdeki doğruluğu:** 3 seed'in üçünde de **%99,80** (E: %99,60 ± 0,07).
- Geliştirme setlerinde H (3 seed): Fruits-360 sınıf-dengeli %59,0 ± 1,2, Kaggle kopyasız genel %76,4 ± 0,1 ve sınıf-dengeli %75,1 ± 0,1. Bu sayılar seçimde kullanıldığı için iyimserdir; Kaggle'daki %67,8 ile karşılaştırılmamalıdır.

### 11.3 Final test 2: veri
**Kaynak:** Mendeley Data, "A Comprehensive Image Dataset of Vegetables Grown in Bangladesh" (sürüm 2, 2025, DOI 10.17632/rtx9ngb68j.2, lisans CC BY 4.0). Dakka'daki pazar tezgâhlarında telefonla (Poco F3) çekilmiş fotoğraflar. Yalnızca yazarların "ham, işlenmemiş" klasörü kullanıldı; 866 dosya Mendeley'in verdiği sha256 değerleriyle doğrulandı.

**Eşleme (indirmeden önce yazıldı):** Sınıf adı aynı ya da doğrudan eş anlamlısı olan klasörler alındı. Bitter Melon → Bitter_Gourd, Eggplant → Brinjal, Carrots → Carrot, Green Papaya → Papaya. Bizim "Bean" sınıfımız genel "fasulye" olduğu için Flat Bean (160) ve Yardlong bean (15) ikisi de Bean'e eşlendi. Diğer 26 sınıf (yalnızca yaprak olan "Radish Leaves" dahil) alınmadı.

**Sınıf başına görüntü (toplam 866):** Bean 175, Bitter_Gourd 49, Bottle_Gourd 40, Brinjal 94, Broccoli 5, Cabbage 47, Capsicum 7, Carrot 26, Cauliflower 95, Cucumber 28, Papaya 25, Potato 77, Pumpkin 34, Radish 88, Tomato 76.

**Ön kontrol (hiçbir model çalıştırılmadan):**
- **EXIF yönü:** 866 görüntünün hepsinde yön etiketi normal; hiçbir görüntü döndürülmedi.
- **Kopya:** Eğitim setiyle hiç kopya yok (RMS ≤ 5: 0, dHash ≤ 5: 0; en küçük RMS 30,9). Bu yüzden tüm sonuç kopyasız sonuçtur.
- **Sınırlılık:** Brokoli (5) ve biber (7) çok az; bu iki sınıfın tek başına doğruluğu anlamsızdır. Aynı sebze birkaç açıdan çekildiği için görüntüler birbirinden bağımsız değildir.

### 11.4 Final test 2: sonuçlar (bir kez)
| Model | Genel doğruluk | Sınıf-dengeli (15 sınıf) | Sınıf-dengeli (n < 10 sınıflar hariç) |
|---|---|---|---|
| Eski SebzeCNN (seed 0) | %46,1 | %51,5 | %55,3 |
| E (3 seed) | %79,3 ± 0,6 | %85,1 ± 0,2 | %82,8 ± 0,3 |
| **H (3 seed)** | **%80,6 ± 0,2** | **%85,6 ± 0,2** | **%83,4 ± 0,2** |

Sınıf bazında (E ve H için 3 seed ortalaması):

| Sınıf | n | Eski SebzeCNN | E | H |
|---|---|---|---|---|
| Bean | 175 | %9,1 | %81,3 | %90,5 |
| Bitter_Gourd | 49 | %63,3 | %80,3 | %88,4 |
| Bottle_Gourd | 40 | %32,5 | %97,5 | %97,5 |
| Brinjal | 94 | %12,8 | %34,4 | %26,2 |
| Broccoli | 5 | %40,0 | %100 | %100 |
| Cabbage | 47 | %72,3 | %93,6 | %97,9 |
| Capsicum | 7 | %14,3 | %100 | %100 |
| Carrot | 26 | %96,2 | %100 | %96,2 |
| Cauliflower | 95 | %100 | %98,9 | %98,9 |
| Cucumber | 28 | %42,9 | %86,9 | %78,6 |
| Papaya | 25 | %60,0 | %89,3 | %96,0 |
| Potato | 77 | %14,3 | %100 | %100 |
| Pumpkin | 34 | %97,1 | %97,1 | %97,1 |
| Radish | 88 | %76,1 | %96,2 | %84,8 |
| Tomato | 76 | %42,1 | %21,1 | %32,5 |

![Final test 2 karışıklık matrisleri](final2_karisiklik.png)

**Önemli okuma notları:**
- **Transfer learning'in katkısı burada da büyük:** eski model %46,1, transfer learning modelleri %79–81.
- **H'nin E'ye üstünlüğü küçük:** genel doğrulukta +1,3, sınıf-dengelide +0,5 puan. Seed farkının (0,2–0,6) üstünde, ama geliştirme setlerindeki +6,2 puanlık farkın çok altında. Yani geliştirme setlerindeki kazancın çoğu yeni veriye taşınmadı; bu, geliştirme setine bakarak seçim yapmanın iyimserliğinin ölçülmüş bir örneğidir. Ayrıca H her sınıfta daha iyi değil: örneğin fasulye, kavun acısı, papaya ve domateste daha iyi; patlıcan, salatalık ve turpta daha kötü.
- **Bu sonuç Kaggle'daki %67,8 ile doğrudan karşılaştırılmamalı.** Bu set de Güney Asya pazar fotoğrafları; eğitim setimizdeki çeşitlere (yeşil patlıcan, beyaz turp) daha yakın. Kaggle "internetten herhangi bir fotoğraf" testiydi, bu set "başka telefon, başka pazar" testidir.

### 11.5 Hatalar nereden geliyor?
![Eğitim setindeki papaya, domates ve patlıcanlar ile final test 2'de papaya sanılan domates ve patlıcanlar](final2_domates_patlican.png)

- **Domates (%33) ve patlıcan (%26) papaya sanılıyor** (H, seed 0: 45 domates ve 31 patlıcan → Papaya). Bu setteki domateslerin çoğu **yeşil (ham)** ve pazarda yığın hâlinde. Eğitim setimizde ise yeşil, oval ve pazarda yığın hâlinde duran sınıf papaya.
- **Sonradan yapılan renk kontrolü** (ölçümden sonra, yalnızca açıklama için, önceden kaydedilmedi): kırmızı piksel oranı %10'u geçen domates eğitim setinde %48, Kaggle'da %87, bu sette yalnızca %16 (12/76). H bu 12 kırmızı domatesin %67'sini, diğerlerinin %26'sını doğru biliyor.
- **Patlıcan:** Bu setteki patlıcanlar yeşil-beyaz ve mor-beyaz, iri ve oval. Eğitim setimizdekiler ise küçük, yeşil-alacalı ve yuvarlak. Önceden kaydedilen mor/diğer ayrımı (n = 34 / 60): H'de mor %29,4, diğer %24,4; E'de mor %16,6, diğer %44,4. Renk ayrımı yine tek başına açıklama sağlamıyor; asıl fark çeşit ve şekil.
- **Fasulye** (önceden kaydedilen ayrım): H, yassı fasulyede %92,7, uzun fasulyede %66,7 (n = 160 / 15).

### 11.6 Bu bölümün sonucu
- Gerçek kullanım için önerilen model artık **H**'dir: ResNet50, gövde BatchNorm istatistikleri dahil tamamen donuk, yalnızca son katman eğitildi (`sebze_model_final2.pth`). Seçim final testten önce, önceden yazılan kuralla yapıldı.
- Hiç bakılmamış 15 sınıflı pazar fotoğraflarında: **eski model %46,1 → H %80,6 ± 0,2** (sınıf-dengeli %51,5 → %85,6 ± 0,2). Kendi test setimizde %99,80.
- H ile E arasındaki fark yeni veride küçüktür (+1,3 puan). Asıl büyük adım sıfırdan eğitimden transfer learning'e geçişti.
- Kalan hatalar yine eğitim setinin göstermediği çeşitlerden geliyor: yeşil (ham) domates ve iri, açık renkli patlıcan. Eğitim verisi değiştirilmeden bu fark kapatılamaz.
- Bu ölçümden sonra slayttaki diğer seçenekleri denemek için iki yeni, hiç bakılmamış test seti ayrıldı (Bölüm 12).


## 12. Geliştirme Turu 3 ve Üçüncü Final Test (İsveç marketi + Bangladeş)
Final test 2 ölçüldükten sonra modelde yapılacak her değişiklik yeni bir test seti gerektirir. Bu turda, eğitim verisi ve sınıflar yine **değiştirilmeden**, slaytlarda olup henüz denenmemiş seçenekler denendi ve sonuç iki yeni, hiç bakılmamış veri setinde ölçüldü (kodun 11. ve 12. bölümleri).

### 12.1 Protokol
Test setleri, eşleme, adaylar, seçim kuralı ve ölçümler **görüntüler indirilmeden ve adaylar eğitilmeden önce** saatiyle `data/final_test_3_esleme.json` dosyasına yazıldı. İndirme doğrulaması, ön kontrol ve geliştirme kararı da final testten önce aynı dosyaya eklendi.

| Veri | Rolü |
|---|---|
| Eğitim, validation, kendi test setimiz | Değişmedi |
| Fruits-360, Kaggle (kopyasız) ve **final test 2 (Bangladeş, 866)** | **Geliştirme seti:** seçim bunlarla yapıldı, sonuçları iyimser |
| **Final test 3a: Grocery Store (849)** ve **3b: BanglaVeg (2.479)** | Yalnızca ölçüm, **bir kez**: eski SebzeCNN, E, H ve kuralların seçtiği son hal |

- **Geliştirme puanı** = (Fruits-360 + Kaggle kopyasız + final test 2) sınıf-dengeli doğruluklarının ortalaması. Validation ≥ %99,0 şartı korundu.
- **Seçim kuralı** Bölüm 11 ile aynı, taban H: en iyi aday seed 0'da H'yi geçerse 3 seed ile eğitilir; 3 seed ortalaması H'yi geçerse yeni model olur.
- **Değerlendirme seçenekleri** (seçilen modelde, sırayla; geliştirme puanını artırırsa kullanılır): 3 seed'in topluluğu, sonra çok ölçekli TTA.
- Adayların ayarları H ile aynı (224×224, temel augmentation, AdamW lr 1e-3, cosine, 10 epoch); geliştirme setlerine bakılarak ayar yapılmadı.

### 12.2 Adaylar ve slayt dayanağı
Bütün adaylar H gibi **tamamen donuk** (BatchNorm istatistikleri dahil); yalnızca son katman yeniden başlatılıp eğitildi (Ders 6, s.83).

| Aday | Model | Slayt | Validation | Fruits-360 | Kaggle | Final test 2 | **Puan** |
|---|---|---|---|---|---|---|---|
| **H (taban)** | ResNet50, ImageNet | s.86 | %99,73 | %58,0 | %75,1 | %85,8 | **72,98** |
| J | ResNet101, ImageNet | s.46–58, s.86 | %99,90 | %54,3 | %72,1 | %83,0 | 69,82 |
| K | ResNet152, ImageNet | s.58 ("152-layer model"), s.86 | %99,70 | %56,6 | %71,2 | %83,9 | 70,57 |
| L | ResNet50, 940 milyon internet görüntüsüyle ön-eğitim | s.81 ("or internet scale data"), s.87 | %99,97 | %58,0 | %74,3 | **%88,9** | **73,76** |
| M | VGG16 (iki FC-4096 de donuk) | s.81–83'teki şemanın kendisi | %99,87 | %49,2 | %70,6 | %82,5 | 67,43 |

(Seed 0; Fruits-360, Kaggle ve final test 2 sütunları sınıf-dengeli doğruluktur. L'nin ağırlıkları Facebook'un "semi-weakly supervised" ResNet-50'si, lisans CC BY-NC 4.0; mimarisi H ile birebir aynı.)

- **Daha derin ağ daha iyi genellemedi.** ResNet101 ve ResNet152 kendi validation setimizde H kadar iyi, ama üç geliştirme setinde de geride. VGG16 en zayıfı.
- **L seed 0'da H'yi geçti**, bu yüzden 3 seed ile eğitildi: 73,76 / 73,04 / 72,59, ortalama **73,13**. H'nin 3 seed ortalaması **73,25** (72,98 / 72,91 / 73,86). **Kurala göre model H olarak kaldı.** L, Bangladeş setinde (final test 2) H'den belirgin iyiydi, Fruits-360'ta geride kaldı.
- **Topluluk (3 seed'in olasılık ortalaması, Ders 7 s.3'te adı geçiyor):** puan 73,25 → 73,28. Kural gereği kullanıldı, ama kazanç gürültü düzeyinde.
- **Çok ölçekli TTA (Ders 6 s.74'teki ResNet tarifi: 5 ölçek × 4 köşe + merkez × ayna = 50 görünüm):** puan 73,28 → 72,17, **kullanılmadı.** Fotoğraf setlerinde artırdı (Kaggle %75,0 → %77,7, final test 2 %85,6 → %86,9), ama küçük ve beyaz arka planlı Fruits-360'ta düşürdü (%59,3 → %51,9). Görüntülerimiz 224×224 tutulduğu için büyük ölçekler yukarı örneklemeyle elde edildi; tarifin orijinal çözünürlüklü hâli denenmedi.
- **Son hal:** H, 3 seed'in topluluğu, TTA yok. Kendi test setimizde **%99,80** (üç seed'in her biri de %99,80).
- **H için bozulma testi** (seed 0, kendi test setimiz; 10.3 ile aynı 15 bozulma): ortalama **%94,4**. Parlaklık ×0,5–×1,6 hepsinde %99,8; JPEG kalite 10'da %95,2 (E %75,3); 15° döndürmede %90,5; renksiz (gri ton) %94,6; en zayıf güçlü gürültü (%72,5) ve güçlü bulanıklık (σ = 3, %81,0).
- H'nin 3 seed ortalaması ilk koşuda 73,26, kesintiden sonraki ikinci koşuda 73,25 çıktı. Bu 0,01'lik fark, ekran kartındaki hesapların birebir tekrarlanmamasından kaynaklanıyor; hiçbir kararı değiştirmedi.

### 12.3 Final test 3: veri
- **3a — Grocery Store** (Klasson ve ark., WACV 2019; github.com/marcusklasson/GroceryStoreDataset; lisans MIT). Marketlerde akıllı telefonla çekilmiş doğal görüntüler; ürün markaları İsveç'e işaret ediyor. Eşleme: Aubergine → Brinjal, Carrots → Carrot, dört renk dolmalık biber → Capsicum, Floury + Solid Potato → Potato, üç domates çeşidi → Tomato, Cabbage, Cucumber ve Papaya aynı adla. Tatlı patates farklı bir bitki olduğu için alınmadı. Papayalar meyve reyonundan; bir kısmı sarı (olgun), bir kısmı yeşil. Bizim eğitimdeki papaya yeşil. Aynı tür olduğu için eşlendi ve papayasız sonuç da verildi. **8 sınıf, 849 görüntü** (Brinjal 48, Cabbage 43, Capsicum 237, Carrot 90, Cucumber 60, Papaya 42, Potato 94, Tomato 235).
- **3b — BanglaVeg** (Mendeley Data, "Vegetable Image Dataset for Classification Models: A Bangladeshi Perspective", sürüm 4, 2025, DOI 10.17632/b9rvg4f2st.4, lisans CC BY 4.0). Cep telefonuyla çekilmiş, değiştirilmemiş fotoğraflar. Baktığım örneklerde sebzeler tek tek ya da ikişer, düz ve açık renkli bir zemin üzerinde; eğitim setimizdeki pazar yığınlarından çok farklı bir çekim düzeni. Zip dosyası Mendeley'in sha256 değeriyle doğrulandı. Eşleme: Bitter melon → Bitter_Gourd; Bean, Brinjal, Cucumber, Potato, Radish ve Tomato aynı adla. Sarımsak, yeşil biber, bamya, soğan ve sivri kabak alınmadı. **7 sınıf, 2.479 görüntü** (Bean 454, Bitter_Gourd 306, Brinjal 373, Cucumber 342, Potato 365, Radish 310, Tomato 329).

**Ön kontrol (hiçbir model çalıştırılmadan):**
- **EXIF yönü:** 3.328 görüntünün hepsinde normal.
- **Kopya kontrolü** bu kez eğitim setine, üç geliştirme setine ve iki test setinin birbirine karşı yapıldı (aynı kural: RMS ≤ 5 veya dHash ≤ 5). Grocery Store'da kopya yok.
- **BanglaVeg'de 99 görüntü (%4) kurala takıldı** (çoğu patates 45 ve domates 32). Hepsi yalnızca dHash ölçütüyle takıldı; piksel farkında eğitim setine en yakın görüntü bile RMS 17,0 uzaklıkta, eşik 5. 47'si Fruits-360 ile eşleşti; 2024'te Bangladeş'te çekilmiş bir fotoğrafın Fruits-360'tan kopya olması mümkün değil. Bunlar büyük ihtimalle düz, beyaz arka planın yol açtığı yanlış alarmlar. **Kural önceden yazıldığı için yine de uygulandı:** asıl sonuç bu 99 görüntü çıkarılarak verildi. Tüm görüntülerle sonuç neredeyse aynıdır (H sınıf-dengeli %72,6, kopyasız %72,5).

### 12.4 Final test 3: sonuçlar (bir kez)
Asıl ölçüt, her set için kendi sınıfları üzerinden sınıf-dengeli doğruluktur (kopyasız); özet, iki setin ortalamasıdır. Model her zaman 15 sınıf arasından seçer.

| Model | 3a Grocery Store (8 sınıf) | 3b BanglaVeg (7 sınıf) | **Özet** |
|---|---|---|---|
| Eski SebzeCNN (seed 0) | %24,8 | %21,0 | %22,9 |
| E (3 seed) | %61,6 ± 1,2 | **%76,8 ± 0,4** | %69,2 ± 0,4 |
| H (3 seed) | **%72,8 ± 0,3** | %72,5 ± 0,6 | **%72,7 ± 0,5** |
| **Son hal: H, 3 seed topluluğu** | **%72,8** | **%72,5** | **%72,7** |

Genel doğruluk (kopyasız): Grocery Store'da eski model %33,3, E %67,0 ± 1,6, H %85,0 ± 0,1; BanglaVeg'de eski model %22,4, E %76,2 ± 0,4, H %72,6 ± 0,6. Grocery Store papayasız: E %63,5, H %72,1.

Sınıf bazında (kopyasız; E ve H için 3 seed ortalaması):

| Set | Sınıf | n | Eski SebzeCNN | E | H |
|---|---|---|---|---|---|
| Grocery | Brinjal | 48 | %0,0 | %25,0 | %6,2 |
| Grocery | Cabbage | 43 | %37,2 | %68,2 | %81,4 |
| Grocery | Capsicum | 237 | %27,8 | %43,6 | %93,8 |
| Grocery | Carrot | 90 | %6,7 | %89,6 | %96,7 |
| Grocery | Cucumber | 60 | %0,0 | %43,3 | %29,4 |
| Grocery | Papaya | 42 | %33,3 | %47,6 | %77,8 |
| Grocery | Potato | 94 | %26,6 | %80,9 | %98,9 |
| Grocery | Tomato | 235 | %66,4 | %94,2 | %98,2 |
| BanglaVeg | Bean | 445 | %47,9 | %99,7 | %98,1 |
| BanglaVeg | Bitter_Gourd | 300 | %0,0 | %88,6 | %96,1 |
| BanglaVeg | Brinjal | 367 | %6,0 | %8,6 | %25,0 |
| BanglaVeg | Cucumber | 342 | %13,2 | %57,0 | %56,0 |
| BanglaVeg | Potato | 320 | %58,1 | %100 | %100 |
| BanglaVeg | Radish | 309 | %21,7 | %92,0 | %55,2 |
| BanglaVeg | Tomato | 297 | %0,3 | %91,8 | %77,3 |

(BanglaVeg'de n, kopya kuralına takılanlar çıkarıldıktan sonraki sayıdır.)

**Çeşitlere göre (önceden kaydedilen, son hal):** dolmalık biber yeşil %96,1, turuncu %93,0, kırmızı %88,9, sarı %98,2 (E seed 0: %47,1 / %70,2 / %45,8 / %47,4). Domates: Beef %97,9, Regular %97,9, Vine %100. Patates: Floury %100, Solid %98,2.

![Final test 3 karışıklık matrisleri (son hal, tüm görüntüler)](final3_karisiklik.png)

**Okuma notları:**
- **Transfer learning'in katkısı üçüncü kez doğrulandı:** eski model %22,9, son hal %72,7. Üç ayrı final testte de (Kaggle, Bangladeş, İsveç + Bangladeş) sonuç aynı yönde.
- **H, E'den toplamda iyi (+3,5 puan), ama her sette değil.** Grocery Store'da H 11,2 puan önde; farkın büyük kısmı dört renkteki dolmalık biberden (%43,6 → %93,8). BanglaVeg'de ise E 4,3 puan önde; fark turp (%92,0 → %55,2) ve domatesten (%91,8 → %77,3) geliyor. Yani geliştirme setlerine göre seçilen modelin üstünlüğü her yeni veriye taşınmıyor; bu, Bölüm 11'deki bulgunun ikinci bir örneğidir.
- **Bu turun adayları modeli değiştirmedi.** Kural H'yi tuttu, topluluk tek modele hiçbir şey eklemedi (%72,7 = %72,7), TTA geliştirme puanını düşürdüğü için kullanılmadı. L (internet ölçekli ön-eğitim) önceden yazılan protokol gereği final test 3'te ölçülmedi; burada daha iyi olup olmayacağı bilinmiyor.
- **Bu sonuç önceki final testlerle doğrudan karşılaştırılamaz:** setler, sınıf sayıları ve çekim koşulları farklı.

### 12.5 Hatalar nereden geliyor?
![Eğitim setindeki patlıcan, salatalık ve turplar ile final test 3'te karıştırılanlar](final3_hatalar.png)

(Görsel, ölçümden sonra açıklama için hazırlandı; her satırda rastgele 6 görüntü, son hal tahminleri.)

- **Patlıcan üç final testin hepsinde en zayıf sınıf** (Kaggle %13, final test 2 %26, final test 3'te %6 ve %25). Eğitim setimizdeki patlıcanların hepsi yuvarlak, yeşil-alacalı bir çeşit. İsveç marketindeki koyu mor, parlak patlıcanlar çoğunlukla domates (14) ve biber (12) sanılıyor. BanglaVeg'deki uzun yeşil ve uzun mor patlıcanlar su kabağı (161) ve fasulye (101) sanılıyor.
- **Salatalık:** Grocery Store'daki uzun, plastiğe sarılı salatalıkların 40/60'ı su kabağı sanılıyor. Eğitimdeki salatalıklar kısa, açık yeşil ve pazar yığınında. BanglaVeg'de salatalıkların 122/342'si patates sanılıyor.
- **Turp:** Eğitimdeki turplar uzun, beyaz ve demet hâlinde; BanglaVeg'dekiler kısa, tek tek ve beyaz zemin üzerinde. H 140/310'unu patates sanıyor, E ise %92'sini doğru biliyor.
- Bu hatalar, eğitim setinin her sınıf için tek bir çeşit ve tek bir çekim düzeni göstermesinden geliyor. Eğitim verisi değiştirilmeden kapatılamaz.

### 12.6 Bu bölümün sonucu
- Slayttaki diğer seçenekler (daha derin ResNet'ler, VGG16, internet ölçekli ön-eğitim, topluluk, çok ölçekli TTA) önceden yazılan kurallarla denendi; **hiçbiri H'yi anlamlı biçimde geçemedi.** Önerilen model değişmedi: **H** (`sebze_model_final2.pth`). Kuralın seçtiği son hal (3 seed topluluğu) tek modelle aynı sonucu verdi.
- Hiç bakılmamış iki yeni sette: **eski model %22,9 → H %72,7** (sınıf-dengeli, özet). İsveç marketinde H'nin genel doğruluğu %85,0, sınıf-dengeli %72,8; Bangladeş fotoğraflarında %72,6 ve %72,5. Kendi test setimizde %99,80; bozulmalarda ortalama %94,4.
- Final test 3 de artık kullanılmış sayılır. Modelde bundan sonra yapılacak her değişiklik yeni, hiç bakılmamış bir test seti gerektirir.


## 13. Sınırlılıklar
- **Deneyler tek seed ile yapıldı.** Ana model için ölçülen gürültü seviyesi (yaklaşık 0,1 puan) dikkate alınarak yorumlandı, ama 0,1–0,2 puanlık farklar kesin değildir.
- **Sıfırdan eğitilen model farklı koşullara genelleşmiyor** (Bölüm 9: Fruits-360'ta %30, bozulmalarda %8–82). Transfer learning bunu kısmen çözdü (Bölüm 10–12), ancak hiç bakılmamış dış veride doğruluk Kaggle'da %67,8, Bangladeş pazar fotoğraflarında %80,6, final test 3'te %72,7 (sınıf-dengeli, özet) kaldı. Patlıcan (Kaggle %13, final test 2 %26, final test 3 %6 ve %25), yeşil domates (%33), plastiğe sarılı uzun salatalık ve kısa turp başarısız; bu sınıflarda eğitim setinin hiç göstermediği çeşitler var. Eğitim verisi ve sınıflar bilerek değiştirilmedi.
- **Güçlü augmentation (slayttaki renk, ölçek ve Cutout) işe yaramadı.** Fruits-360 sonucunu iki modelde de düşürdü (Bölüm 10.2). Bulanıklık ve gürültü eklemek slaytlarda olmadığı için denenmedi.
- **Dış veri setlerinin kendi sorunları var.** Fruits-360 model seçiminde kullanıldığı için sonucu iyimserdir. Kaggle setinde gürültülü etiketler (tatlı patates, yemek fotoğrafları) ve kendi içinde tekrar eden görüntüler var; 44 görüntüsü bizim eğitim setimizle aynı (çıkarılmış sonuç da verildi). Final test 2'de brokoli (5) ve biber (7) çok az, görüntüler birbirinden bağımsız değil ve veri eğitim setimizle aynı bölgeden; Kaggle sonucuyla doğrudan karşılaştırılamaz. Final test 3 yalnızca 8 ve 7 sınıfı kapsıyor; Grocery Store'daki papayaların bir kısmı olgun (sarı), aynı ürün birçok kez çekilmiş. Kopya kuralının dHash ölçütü BanglaVeg'de büyük ihtimalle yanlış alarm veren 99 görüntüyü çıkardı (sonuç neredeyse aynı). Her final test tek ölçümdür.
- **Seçimdeki farklar küçük.** E ile C arasındaki fark tek seed'de 0,1 puandı (3 seed ortalamasında 4,2 puan). İkinci tur adaylar (E, F) birinci turun sonucu görüldükten sonra, final testten önce eklendi. E'nin learning rate'i (1e-3) D13 deneyinden alındı, ayrıca aranmadı.
- **Seçilen model bazı bozulmalara daha hassas:** E döndürmede %87,5–89,8, güçlü JPEG sıkıştırmasında %75,3 (eski model %98–99). H çok daha dayanıklı (ortalama %94,4, JPEG kalite 10'da %95,2), ama 15° döndürmede %90,5 ve güçlü gürültüde %72,5.
- **Geliştirme setlerindeki kazanç yeni veriye az taşındı:** H, geliştirme puanında E'yi 6,2 puan geçti; final test 2'de fark 1,3 puan (genel) ve 0,5 puan (sınıf-dengeli). Geliştirme turu adayları (G, H, I) Kaggle sonucu görüldükten sonra belirlendi; bu yüzden asıl iddia yalnızca final test 2'ye dayanır. Final test 3'te de H'nin E'ye üstünlüğü sete göre değişti (İsveç'te +11,2, Bangladeş'te −4,3 puan).
- **Üçüncü turun bazı sonuçları ölçülemedi:** L (internet ölçekli ön-eğitim) final test 3'te ölçülmedi, çünkü protokol yalnızca kuralla seçilen modelin ölçülmesine izin veriyordu. Çok ölçekli TTA yukarı örneklenmiş 224×224 görüntülerle yapıldı; orijinal çözünürlüklü hâli denenmedi.
- **SebzeCNN'de giriş 128×128.** 224×224 yalnızca transfer learning modellerinde kullanıldı.
- **Learning rate araması sınırlı:** 4 kaba ve 3 ince değer.

## 14. Sonuç
Hazır bir modelin bilgisini kullanmadan, VGG tarzında kendi tasarladığım 2,4 milyon parametreli bir CNN sıfırdan eğitildi ve 15 sınıflı sebze sınıflandırmada **test doğruluğu %99,52 ± 0,04** (3 seed) elde edildi. Hiperparametreler ders slaytlarındaki adımlar izlenerek (başlangıç kaybı kontrolü, küçük örneği ezberletme, kaba ve ince LR araması, tanı koşusu) ve yalnızca validation ile seçildi; test seti yalnızca en sonda kullanıldı. 13 kontrollü deney; evrişimin (+12,8 puan), BatchNorm'un, model kapasitesinin ve veri miktarının sonuca katkısını ölçtü. Augmentation, dropout ve L2'nin ise bu veri setinde ölçülebilir bir etkisi olmadığını gösterdi. Hazır model (transfer learning) aynı doğruluğa çok daha ucuza ulaşıyor; ancak bu projede amaç, modelin görmeyi kendi başına öğrenebildiğini göstermekti. **Dış testler bu başarının sınırını da gösterdi:** kopyalar çıkarıldığında doğruluk değişmiyor, yani model bu veri setini gerçekten öğrenmiş; ancak farklı bir kaynaktan gelen Fruits-360 görüntülerinde doğruluk %30'a, bulanıklık ve gürültüde %8–64'e düşüyor. Model sebzeyi, bu veri setinin çekim koşullarıyla birlikte öğrenmiş.

**Gerçek dünya için** ödev rehberindeki ilk plana ve slayttaki öneriye (Ders 6, s.87) dönüldü: ImageNet'te eğitilmiş ResNet18 ile transfer learning. Altı aday, önceden yazılmış bir kuralla seçildi ve seçilen model (gövde donuk, yalnızca son katman eğitildi) hiç bakılmamış bir dış veri setinde **bir kez** ölçüldü. Eğitim setiyle çakışan görüntüler çıkarıldığında dış veride doğruluk **%41,7'den %67,8 ± 1,0'a**, sınıf-dengeli doğruluk %39,4'ten %66,6 ± 1,1'e çıktı. Kendi test setimizdeki doğruluk da korunarak %99,60 ± 0,07 oldu. Kalan hataların önemli bir kısmı, eğitim setinin hiç göstermediği çeşitlerden (mor patlıcan, kırmızı turp) geliyor.

**Geliştirme turunda** Kaggle ve Fruits-360 geliştirme setine çevrildi ve 15 sınıfın hepsini içeren, hiç bakılmamış ikinci bir final test (Bangladeş pazar fotoğrafları, 866 görüntü) ayrıldı. Slayttaki "Freeze these" talimatını tam uygulamak (BatchNorm istatistikleri dahil) ve ResNet50 denemek geliştirme puanını 60,8'den 67,1'e çıkardı. Kuralla seçilen model H, final test 2'de bir kez ölçüldü: **eski model %46,1 → H %80,6 ± 0,2**, sınıf-dengeli %51,5 → %85,6 ± 0,2; kendi test setimizde %99,80. H'nin E'ye üstünlüğü yeni veride küçüktür (+1,3 puan); asıl büyük adım transfer learning'e geçişti. Gerçek kullanım için önerilen model `sebze_model_final2.pth`'dir (H).

**Üçüncü turda** final test 2 de geliştirme setine çevrildi ve iki yeni, hiç bakılmamış test seti ayrıldı: İsveç marketinden Grocery Store (8 sınıf, 849) ve Bangladeş'ten BanglaVeg (7 sınıf, 2.479). Slaytta olup denenmemiş seçenekler (ResNet101, ResNet152, VGG16, internet ölçekli veriyle ön-eğitilmiş ResNet50, seed topluluğu, çok ölçekli TTA) önceden yazılan kurallarla denendi; **hiçbiri H'yi anlamlı biçimde geçemedi** ve model değişmedi. Final test 3'te sınıf-dengeli doğruluk **eski modelde %22,9, H'de %72,7** (İsveç %72,8, genel doğruluk %85,0; Bangladeş %72,5). H, E'den toplamda iyi, ama Bangladeş setinde E daha iyi. Üç final testte de en zayıf sınıf patlıcan; hataların çoğu eğitim setinin hiç göstermediği çeşitlerden geliyor ve eğitim verisi değiştirilmeden kapatılamaz.

---
**Üretilen dosyalar:** `sebze_projesi.py` (tek dosya kod), `sonuclar.json` (tüm sayısal sonuçlar), `tani_kosusu.png`, `egitim_grafigi.png`, `confusion_matrix.png`, `deney_karsilastirma.png`, `kopya_kontrolu.png`, `bozulma_testi.png`, `fruits360_karisiklik.png`, `fruits360_ornekler.png`, `sebze_model.pth` (seed 0 modeli), `data/fruits360_esleme.json` (dış test eşleme kuralı), `kapsam_karsilastirma.png`, `final_karisiklik.png`, `final_hatalar.png`, `sebze_model_final.pth` (seçilen model E, seed 0), `data/final_dis_test_esleme.json` (final dış test eşleme kuralı ve sonuçtan önce yazılan notlar), `final2_karisiklik.png`, `final2_domates_patlican.png`, `sebze_model_final2.pth` (önerilen model H, seed 0), `data/final_test_2_esleme.json` (final test 2'nin kaynağı, eşlemesi, geliştirme kuralı ve kararları; her biri saatiyle, sonuçtan önce), `final3_karisiklik.png`, `final3_hatalar.png`, `data/final_test_3_esleme.json` (final test 3'ün kaynakları, eşlemesi, adaylar, kurallar, indirme doğrulaması, ön kontrol ve geliştirme kararı; her biri saatiyle, sonuçtan önce). Kodun tamamı RTX 4060'ta yaklaşık 4,5 saatte çalışır (dış testler 1–2 dakika, genelleme bölümü yaklaşık 1 saat, final dış test birkaç dakika, geliştirme turu yaklaşık 30 dakika, final test 2 birkaç dakika, geliştirme turu 3 yaklaşık 2,5 saat — bunun 1,5 saati çok ölçekli TTA —, final test 3 birkaç dakika); `CALISTIR` ayarıyla bölümler ayrı ayrı çalıştırılabilir. İlk çalıştırmada görüntüler okunup `data/onbellek_128.pt` (~1 GB) ve `data/onbellek_224.pt` (~3 GB) dosyalarına kaydedilir. Hazır ağırlıklar (ResNet18, ResNet50, ResNet101, ResNet152, VGG16) torchvision tarafından, internet ölçekli ResNet50 ağırlıkları Facebook'un sunucusundan ilk kullanımda indirilir. Final test 2 görüntüleri (3,3 GB) Mendeley Data'dan indirilir ve `data/final_test_2/` altına konur. Final test 3 görüntüleri GitHub'dan (Grocery Store, 124 MB) ve Mendeley Data'dan (BanglaVeg, 2,1 GB) indirilir ve `data/final_test_3/` altına konur.
