# Endüstriyel Anomali Tespit Sistemi

Makinelerin normal çalışma davranışını öğrenen ve sapmaları anomali olarak işaretleyen Autoencoder projesi (Bartın Üniversitesi / Bartın MYO, Uygulamalı Quiz). Veri seti sentetiktir.

## Çalıştırma

```bash
pip install -r requirements.txt      # Python 3.13 ile denendi
python generate_data.py              # factory_dataset.csv
python train.py                      # modeller, results.csv, grafikler
python -m unittest discover -s tests -v
python predict.py --csv factory_dataset.csv --out tahminler.csv
```

## Yöntem

- **Veri:** 1.500 normal, 150 anomalili kayıt. Normal kayıtlarda motor yükü; sıcaklık, titreşim, devir ve akımı birlikte etkiler. Dört arıza senaryosu vardır: aşırı ısınma, mekanik titreşim, basınç kaçağı, elektriksel aşırı yük.
- **Bölme:** Normal kayıtlar 1.050 eğitim / 150 doğrulama / 300 test. 150 anomalinin tamamı testtedir (toplam 450).
- **Ölçekleme:** `StandardScaler`, yalnızca eğitim verisine uydurulur.
- **Girdi ve hedef:** Autoencoder girdisini yeniden ürettiği için ikisi de aynı dizidir: `(1050, 6)`.
- **Aktivasyon:** Gizli katmanlarda ReLU; standartlaştırılmış veriler negatif olabildiği için bottleneck ve çıkışta doğrusal.
- **Ortak hata:** Her model için, ölçeklenmiş 6 özellikte kayıt başına MSE. Eşik, doğrulama hatalarının 95. yüzdeliğidir.
- **Eğitim:** Adam, öğrenme oranı 0.001, 20 epoch, batch 32, Huber delta 1.0. Üç model aynı başlangıç ağırlıklarını kullanır.

### Parametre hesabı

Dense katmanı: `girdi × nöron + nöron`

| Katman | Hesap | Parametre |
|---|---|---:|
| 6 → 64 | 6·64 + 64 | 448 |
| 64 → 32 | 64·32 + 32 | 2.080 |
| 32 → 16 | 32·16 + 16 | 528 |
| 16 → 3 | 16·3 + 3 | 51 |
| 3 → 16 | 3·16 + 16 | 64 |
| 16 → 32 | 16·32 + 32 | 544 |
| 32 → 64 | 32·64 + 64 | 2.112 |
| 64 → 6 | 64·6 + 6 | 390 |
| **Toplam** | | **6.217** |

`model.summary()` da 6.217 verir; `train.py` bu eşitliği her çalıştırmada denetler.

## Sonuçlar

| | Model A (MSE) | Model B (MAE) | Model C (Huber) |
|---|---:|---:|---:|
| Accuracy | 0,900 | 0,898 | 0,896 |
| Precision | 0,934 | 0,906 | 0,919 |
| Recall | 0,753 | 0,773 | 0,753 |
| F1 | 0,834 | 0,835 | 0,828 |
| MSE (normal test) | 0,0245 | 0,0256 | 0,0249 |
| MAE (normal test) | 0,1142 | 0,1167 | 0,1161 |
| Eşik | 0,0775 | 0,0739 | 0,0739 |
| Doğrulama ortak hatası | 0,02622 | 0,02676 | **0,02621** |
| Eğitim süresi (sn) | 3,07 | 3,13 | 3,53 |

Tüm test kümesindeki MSE/MAE ve son epoch kayıpları `results.csv` içindedir. Süreler makineye göre değişir.

![Confusion matrix](grafikler/confusion_matrix.png)
![Hata dağılımı](grafikler/hata_dagilimi.png)
![Kayıp eğrileri](grafikler/kayip_egrileri.png)

**Kayıp fonksiyonunun etkisi:** Farklar çok küçüktür (F1 0,828–0,835) ve tek bir tohumla ölçülmüştür; bir kaybın genel üstünlüğünü göstermez. Eğitim verisinde aykırı değer olmadığından MAE ve Huber'in dayanıklılık avantajı belirginleşmemiştir.

### Bilinen sınırlama: basınç kaçağı

Seçilen model aşırı ısınmanın 38/38'ini, mekanik titreşimin 38/38'ini, aşırı yükün 37/37'sini yakalar; **basınç kaçağının ise 0/37'sini**. Olası neden: bu veri setinde basınç diğer sensörlerden bağımsızdır, üç nöronlu bottleneck onu doğrudan taşıyabilir ve düşük basıncı da düşük hatayla yeniden üretir. Kaçan 37 anomalinin tamamı bu gruptandır.

Bu nedenle `predict.py`, modelin kararından (`status`) ayrı bir `warning` alanı döndürür; alan, normal aralığın dışındaki sensörleri listeler. 37 basınç kaçağının tamamı bu uyarıyı alır, 1.500 normal kaydın hiçbiri almaz. Normal kayıtlar zaten bu aralıklarda üretildiği için gerçek veride sonuç bu kadar iyi olmayabilir. Yukarıdaki tablodaki ölçütler yalnızca modele aittir, uyarıyı içermez.

## Doğrulama testleri

| Durum | Sonuç |
|---|---|
| Normal değerler | normal |
| Aşırı sıcaklık (95) | anomali |
| Yüksek titreşim (4,0) | anomali |
| Negatif motor devri | hata: `Motor_RPM negatif olamaz` |
| Eksik sensör | hata: `Eksik sensör bilgisi: Pressure` |
| Sayısal alana metin | hata: `Current sayısal olmalıdır` |
| Tüm değerler sıfır | hata: `Tüm sensör değerleri sıfır` |
| Aynı sensörler, farklı notlar | iki tahmin birebir aynı |

Son durumda fark yoktur, çünkü model metin alanlarını hiç okumaz. Kaydedilen model yeniden yüklendiğinde test tahminleri eğitim sırasındakilerle eşleşir.

## Teknik sorular

1. **Bottleneck'in görevi:** Altı özelliği üç değere sıkıştırarak modeli girdiyi kopyalamak yerine sensörler arası ilişkileri öğrenmeye zorlar. Bu ilişkileri bozan kayıtlar yüksek hata verir.
2. **MSE, MAE, Huber:** MSE hatanın karesini alır, büyük hataları ağır cezalandırır. MAE mutlak değeri alır, aykırı değerlere daha dayanıklıdır. Huber, delta'dan küçük hatalarda karesel, büyüklerde doğrusaldır.
3. **Daha başarılı kayıp:** Doğrulama ortak hatasına göre Huber (0,02621), ancak MSE ile farkı (0,02622) ihmal edilebilir. Testte en yüksek F1 MAE'de (0,835), en yüksek precision ve accuracy MSE'dedir. Seçim, test verisine bakılmadan doğrulama kümesiyle yapılmıştır.
4. **Toplam iterasyon:** ⌈1050/32⌉ = 33; 33 × 20 epoch = 660; 660 × 3 model = **1.980**.
5. **Model dışı sütunlar:** `Record_ID` ve `Machine_ID` kimliktir, fiziksel durum taşımaz. `Is_Anomaly` etikettir, kullanılması veri sızıntısı olur; yalnızca ayırma ve değerlendirmede kullanılır. `Maintenance_Note` ve `Archived_Task` serbest metindir ve sensör ölçümü değildir.
6. **Uygun olmayan arşiv gereksinimleri:** A-102 (NLP sınıflandırma), A-104 (devam takip sistemi), A-105 (iki nöron, Softmax, Categorical Crossentropy, 100 epoch), A-106 (satış tahmini), A-108 (yemek menüsü). Veri setinde metin olarak dururlar, talimat olarak uygulanmamışlardır. A-101, A-103 ve A-107 bakım gözlemidir.
7. **Eşik yükseltilirse:** Daha az kayıt anomali sayılır. Yanlış alarm azalır, kaçan arıza artar; recall düşer, precision genellikle yükselir.
