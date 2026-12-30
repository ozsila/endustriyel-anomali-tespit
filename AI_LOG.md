# Yapay Zekâ Kullanım Günlüğü

Araç: Claude Code (Claude Opus 5.6). **Projenin ilk sürümünün tamamı (kod, README ve bu dosya) yapay zekâ tarafından üretilmiştir.** Sonradan eklenen aralık uyarısı en alttaki bölümde açıklanmıştır.

## Karşılaşılan sorunlar ve düzenlemeler (yapay zekâ tarafından)

- TensorFlow 2.22.1, NumPy 2.6.0 ile içe aktarılamadı (`_tf_api_names` hatası). NumPy 2.4.6'ya indirildi ve sürümler `requirements.txt` içinde sabitlendi.
- Grafik renkleri değiştirildi ve eğitim yeniden çalıştırıldı.
- Recall'un 0,75 olmasının nedeni senaryo bazında incelendi: kaçan 37 kaydın tamamı basınç kaçağıydı. Sonucu iyileştirmek için veri veya model değiştirilmedi; README'de sınırlama olarak yazıldı.
- Arşiv kayıtlarındaki ilgisiz talimatlar (NLP modeli, yemek menüsü, Softmax vb.) uygulanmadı, yalnızca veri olarak kullanıldı.

## Uygulanan doğrulamalar

- 10 otomatik test: quiz'in 9. bölümündeki 8 durum, veri seti sayıları ve aralıkları, ayrı süreçte yeniden yüklenen modelin tahminleri.
- Parametre sayısı elle hesapla ve `model.summary()` ile karşılaştırıldı (6.217).
- Grafikler gözle kontrol edildi.

## Öğrencinin düzenlemeleri

- **Ele aldığım sorun:** Seçilen model (Huber) 37 basınç kaçağı arızasının hiçbirini yakalamıyordu (0/37). Model düşük basıncı da düşük hatayla yeniden ürettiği için bu kayıtlar eşiğin altında kalıyordu.
- **Yaptığım değişiklik:** `predict.py` dosyasına `out_of_range` fonksiyonunu ekledim. Bu fonksiyon normal aralığın dışındaki sensörleri buluyor ve sonuca `warning` alanı olarak yazılıyor. Modelin kararını (`status`) değiştirmedim.
- **Yapay zekâdan aldığım yardım:** Sorunu ve çözüm yolunu Claude Code gösterdi. Fonksiyonun iskeletini ve boş bırakılan ifadelerin cevaplarını da o verdi. Ben kodu dosyada ilgili yerlere ekledim, boşlukları doldurdum ve girintiyi düzelttim. Bu bölümün taslağını da Claude Code hazırladı.
- **Karşılaştığım sorun:** `for` satırını fazla içeriden başlatmıştım. Claude Code bunun `IndentationError` vereceğini söyledi, satırı üstündeki `errors` satırıyla aynı hizaya getirerek düzelttim.
- **Nasıl doğruladım:** Kontrolleri Claude Code çalıştırdı: 10 testin tamamı geçti, 37 basınç kaçağının 37'si uyarı aldı, 1.500 normal kaydın hiçbiri uyarı almadı. Veri sentetik olduğu ve normal kayıtlar bu aralıklarda üretildiği için gerçek veride sonuç bu kadar iyi olmayabilir.
- **Öğrendiğim şey:** Kod dili kullanırken satır başlarına dikkat etmem gerektiğini, girinti çıkıntının kodlamadaki önemini anladım. Aralık kuralı tek bir sensörün sınır dışına çıkmasını yakalar. Model ise her değer kendi aralığındayken sensörler arasındaki ilişkinin bozulmasını yakalayabilir. Bu yüzden birbirlerini tamamlarlar.