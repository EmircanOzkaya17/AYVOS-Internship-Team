import os
import cv2
import pytesseract
from pytesseract import Output

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESIM_YOLU = os.path.join(BASE_DIR, "..", "..", "assets", "09_OCR", "receipt2.jpg")
CIKTI_DIZINI = os.path.join(BASE_DIR, "..", "..", "results", "09_OCR")
os.makedirs(CIKTI_DIZINI, exist_ok=True)
DIL = "eng"
# 1 yapınca sızıntı çöpleri satırlara karışıyor, 60 yapınca fiyatlar eleniyor;
# 35 bu fişte en dengeli nokta (deneyerek bulundu)
MIN_GUVEN = 15

img = cv2.imread(RESIM_YOLU)
gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
arka = cv2.GaussianBlur(gri, (0, 0), 25)
norm = cv2.divide(gri, arka, scale=255)
_, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

# psm 3 (varsayılan): fişte psm 6'dan daha isabetli okuyor (özellikle fiyatlar)
veri = pytesseract.image_to_data(bw, lang=DIL, output_type=Output.DICT)

satirlar = {}
kutular = {}
for i, kelime in enumerate(veri["text"]):
    if not kelime.strip() or int(veri["conf"][i]) < MIN_GUVEN:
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

# Kelime değil SATIR kutusu çiz: kutu, satıra dizilen kelimelerin tamamını
# kapsar (ürün adı + fiyat aynı kutuda) — soldaki numara okuma sırası.
for sira, anahtar in enumerate(sorted(satirlar), 1):
    kelimeler = sorted(satirlar[anahtar])
    print(" ".join(k for _, k in kelimeler))
    x1, y1, x2, y2 = kutular[anahtar]
    cv2.rectangle(img, (x1 - 4, y1 - 4), (x2 + 4, y2 + 4), (0, 0, 255), 3)
    cv2.putText(img, str(sira), (max(0, x1 - 70), y1 + 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 0, 0), 3)

cv2.imwrite(os.path.join(CIKTI_DIZINI, "26_kutular.png"), img)
cv2.imshow("kutular", cv2.resize(img, None, fx=0.25, fy=0.25))
cv2.waitKey(0)
cv2.destroyAllWindows()