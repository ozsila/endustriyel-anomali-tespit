# Yapay Zekâ Kullanım Günlüğü

Araç: Claude Code (Claude Opus 5.6). **Koddaki, README'deki ve bu dosyadaki metnin tamamı yapay zekâ tarafından üretilmiştir.**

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

_Henüz yok. Öğrenci kendi yaptığı değişiklikleri, karşılaştığı sorunları ve kontrollerini buraya yazmalıdır._
