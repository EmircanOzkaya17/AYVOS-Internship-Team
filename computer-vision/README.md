# Ayvos Computer Vision Internship

Bu proje, staj sürecinde hazırlanan bilgisayarlı görü uygulamalarını masaüstü Python ortamında çalıştırmak için düzenlenmiştir.

## Klasör yapısı

```text
ayvos_computer_vision_internship/
├── assets/
│   ├── images/
│   └── videos/
├── results/
├── src/
│   └── sift_orb.py
├── requirements.txt
└── README.md
```

## Kurulum

Proje kök klasöründe terminal açın:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Paketleri yükleyin:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## SIFT ve ORB uygulamasını çalıştırma

Varsayılan örnek görüntüyle:

```bash
python src/sift_orb.py
```

Kendi görüntünüzle:

```bash
python src/sift_orb.py --image assets/images/kendi_gorselim.jpg
```

Sonuçları ekranda da göstermek için:

```bash
python src/sift_orb.py --show
```

Çıktılar `results/sift_orb/` klasörüne kaydedilir.

## Üretilen çıktılar

- Perspektifi değiştirilmiş görüntü
- SIFT keypoint görselleri
- SIFT eşleşmeleri ve RANSAC inlier eşleşmeleri
- ORB keypoint görselleri
- ORB eşleşmeleri
- Homography sonucu
- Sayısal çalışma özeti (`summary.txt`)
