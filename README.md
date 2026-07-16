# OpenCV Öğrenme Projesi

OpenCV ile görüntü işleme konularını adım adım öğrenirken yazdığım denemeler.
Her konu `src/` altında kendi klasöründe; kullanılan görseller `assets/`,
üretilen sonuçlar `results/` altında aynı konu adlarıyla duruyor.

## Dosya Yapısı

```
├── main.py            → demo menüsü (hangi scripti çalıştıracağını seçersin)
├── src/               → kaynak kodlar (konu bazlı)
│   ├── 01_temel_islemler/      blur, keskinleştirme, kendi kernel'ını yazma
│   ├── 02_thresholding/        Otsu ve adaptif eşikleme
│   ├── 03_morfoloji/           opening / closing
│   ├── 04_kenar_algilama/      Canny
│   ├── 05_ozellik_tespiti/     SIFT, ORB, eşleştirme, homografi ile nesne bulma
│   ├── 06_nesne_tespiti_yolo/  YOLOv1 (cv2.dnn) ve YOLOv3 (ultralytics)
│   └── utils/                  yan yana karşılaştırma görseli üreten yardımcı
├── assets/            → girdi görselleri (konu bazlı)
├── results/           → scriptlerin ürettiği sonuç görselleri
├── example.env        → .env şablonu (kopyala → .env yap → doldur)
└── requirements.txt   → gerekli Python paketleri
```

## Kurulum

```bash
# 1. Sanal ortam oluştur ve aktif et
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# 2. Paketleri kur
pip install -r requirements.txt

# 3. Ayar dosyasını hazırla
cp example.env .env              # sonra .env içindeki xxx değerlerini doldur
```

## Çalıştırma

Proje kökünden:

```bash
python main.py
```

açılan menüden istediğin demoyu seçersin. Scriptleri tek tek de çalıştırabilirsin:

```bash
python src/04_kenar_algilama/canny.py
```

> **Not:** Scriptlerdeki görsel yolları henüz `assets/` düzenine uyarlanmadı;
> şimdilik her script görseli eski konumunda arıyor. Yol güncellemesi yapılacaklar
> listesinde.

## Konular ve Öğrendiklerim

1. **Temel işlemler** — Gaussian blur, unsharp mask ile keskinleştirme, kendi
   Gaussian kernel'ını yazıp OpenCV'ninkiyle hız/kalite karşılaştırması
2. **Thresholding** — Otsu'nun otomatik eşiği, aydınlatması dengesiz görüntülerde
   adaptif eşikleme
3. **Morfoloji** — opening/closing ile maske temizleme
4. **Kenar algılama** — Canny, medyandan otomatik eşik türetme
5. **Özellik tespiti** — SIFT ve ORB keypoint'leri, descriptor mantığı, BFMatcher
   ile eşleştirme (Lowe oran testi, crossCheck), RANSAC homografisi ile şablonu
   sahnede bulma
6. **Nesne tespiti** — YOLOv1'i cv2.dnn ile elle kurma (blob, NMS), YOLOv3'ü
   ultralytics ile çalıştırma

## Notlar

- `yolov3u.pt` (207 MB) GitHub'ın 100 MB dosya limitini aştığı için repoda yok
  (`.gitignore` ile hariç tutuldu). Ultralytics ilk çalıştırmada otomatik indirir.
- `.env` dosyası makineye özel ayarları tutar ve push edilmez; şablonu
  `example.env` içindedir.
