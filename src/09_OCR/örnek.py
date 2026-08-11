import os
import cv2
import pytesseract
from pytesseract import Output

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESIM_YOLU = os.path.join(BASE_DIR, "..", "..", "assets", "09_OCR", "source-5.jpg")
CIKTI_DIZINI = os.path.join(BASE_DIR, "..", "..", "results", "09_OCR")
os.makedirs(CIKTI_DIZINI, exist_ok=True)

DIL = "eng"
PSM = 3
MIN_GUVEN = 60

gri = cv2.imread(RESIM_YOLU, cv2.IMREAD_GRAYSCALE)
_, bw = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

veri = pytesseract.image_to_data(bw, lang=DIL, config=f"--psm {PSM}", output_type=Output.DICT)
cizim = cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)

for i, kelime in enumerate(veri["text"]):
    kelime = kelime.strip()
    if not kelime:
        continue

    guven = int(veri["conf"][i])
    x, y, w, h = (veri["left"][i], veri["top"][i], veri["width"][i], veri["height"][i])

    if guven < MIN_GUVEN:
        renk = (0, 0, 255)      # kırmızı: elenen
    elif guven < 85:
        renk = (0, 165, 255)    # turuncu: kararsız
    else:
        renk = (0, 160, 0)      # yeşil: emin

    cv2.rectangle(cizim, (x, y), (x + w, y + h), renk, 2)

cv2.imwrite(os.path.join(CIKTI_DIZINI, "27_kutular.png"), cizim)
cv2.imshow("kutular", cv2.resize(cizim, None, fx=0.5, fy=0.5))
cv2.waitKey(0)
cv2.destroyAllWindows()