import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from pytesseract import Output

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
# Görsel argümanla verilebilir: python psm.py assets/09_OCR/receipt2.jpg
RESIM_YOLU = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    BASE_DIR, "..", "..", "assets", "09_OCR", "source-8.jpg")
RESIM_ADI = Path(RESIM_YOLU).stem
CIKTI_DIZINI = os.path.join(BASE_DIR, "..", "..", "results", "09_OCR")
os.makedirs(CIKTI_DIZINI, exist_ok=True)

DIL = "eng"
# Karşılaştırılacak modlar: 3 = tam otomatik düzen analizi (sütunları ayırır),
# 4 = tek sütun varsayımı, 6 = tek düz blok varsayımı, 11 = seyrek metin.
# İki sayfalı (çift sütunlu) kitap fotoğrafında fark net görülür:
# psm 6 sol ve sağ sayfanın satırlarını yan yana birleştirir, psm 3 ayırır.
PSM_LISTESI = [3, 4, 6, 11]
MIN_GUVEN = 35
OLCEK = 2.0


def kirp(img, pay=10):
    gri = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 9), 0)
    _, maske = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    maske = cv2.morphologyEx(maske, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))

    konturlar, _ = cv2.findContours(maske, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not konturlar:
        return img

    x, y, w, h = cv2.boundingRect(max(konturlar, key=cv2.contourArea))
    if w * h < 0.15 * img.shape[0] * img.shape[1]:
        return img

    return img[max(0, y - pay):y + h + pay, max(0, x - pay):x + w + pay]


def hazirla(img):
    gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    arka = cv2.GaussianBlur(gri, (0, 0), 25)
    norm = cv2.divide(gri, arka, scale=255)
    _, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    # Zaten büyük görseli (örn. 4K fiş fotoğrafı) bir daha büyütme
    olcek = OLCEK if bw.shape[0] < 1500 else 1.0
    return cv2.resize(bw, None, fx=olcek, fy=olcek, interpolation=cv2.INTER_CUBIC)


bw = hazirla(kirp(cv2.imread(RESIM_YOLU)))

# Blok renkleri: psm'in sayfayı kaç ayrı bloğa böldüğü renkten anlaşılır
RENKLER = [(0, 0, 255), (0, 160, 0), (255, 0, 0), (0, 140, 255),
           (180, 0, 180), (160, 160, 0), (0, 80, 160), (120, 60, 0)]

for psm in PSM_LISTESI:
    veri = pytesseract.image_to_data(bw, lang=DIL, config=f"--psm {psm}", output_type=Output.DICT)

    cizim = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)
    satirlar = {}   # anahtar -> kelime listesi (metin çıktısı için)
    kutular = {}    # anahtar -> satırın tüm kelimelerini kapsayan kutu

    for i, kelime in enumerate(veri["text"]):
        kelime = kelime.strip()
        if not kelime or int(veri["conf"][i]) < MIN_GUVEN:
            continue

        x, y, w, h = (veri["left"][i], veri["top"][i], veri["width"][i], veri["height"][i])
        # par_num şart: yoksa her paragrafın aynı numaralı satırları birbirine karışır
        anahtar = (veri["block_num"][i], veri["par_num"][i], veri["line_num"][i])
        satirlar.setdefault(anahtar, []).append((x, kelime))
        if anahtar in kutular:
            k = kutular[anahtar]
            kutular[anahtar] = [min(k[0], x), min(k[1], y), max(k[2], x + w), max(k[3], y + h)]
        else:
            kutular[anahtar] = [x, y, x + w, y + h]

    # SATIR kutusu çiz (kelime değil): psm'in neyi "aynı satır" saydığı görülür.
    # psm 6'da kutular iki sayfayı birden kapsar, psm 3'te sayfa içinde kalır.
    # Renk = blok numarası, kutu başındaki sayı = okuma sırası.
    print(f"\n================ PSM {psm} ================")
    for sira, anahtar in enumerate(sorted(satirlar), 1):
        print(" ".join(k for _, k in sorted(satirlar[anahtar])))
        x1, y1, x2, y2 = kutular[anahtar]
        renk = RENKLER[anahtar[0] % len(RENKLER)]
        cv2.rectangle(cizim, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), renk, 3)
        cv2.putText(cizim, str(sira), (x1 - 60, y1 + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, renk, 3)

    cv2.imwrite(os.path.join(CIKTI_DIZINI, f"26_psm{psm}_{RESIM_ADI}.png"), cizim)
    cv2.imshow(f"psm {psm}", cv2.resize(cizim, None, fx=0.15, fy=0.15))

cv2.waitKey(0)
cv2.destroyAllWindows()