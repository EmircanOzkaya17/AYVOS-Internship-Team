import os
import cv2
import pytesseract

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESIM_YOLU = os.path.join(BASE_DIR, "..", "..", "assets", "09_OCR", "receipt2.jpg")
CIKTI_DIZINI = os.path.join(BASE_DIR, "..", "..", "results", "09_OCR")
os.makedirs(CIKTI_DIZINI, exist_ok=True)
DIL = "eng"

img = cv2.imread(RESIM_YOLU)
gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

# Gölgeleri ve arkadan sızan yazıları nötrle:
# resmi kendi bulanık haliyle bölünce zemin her yerde eşit beyaz olur
arka = cv2.GaussianBlur(gri, (0, 0), 25)
norm = cv2.divide(gri, arka, scale=255)

_, bw = cv2.threshold(norm, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

for isim, resim in [("1_gri", gri), ("2_norm", norm), ("3_esik", bw)]:
    cv2.imwrite(os.path.join(CIKTI_DIZINI, f"{isim}.png"), resim)
    # 4080 piksellik resim ekrana sığmaz, gösterim için küçült
    kucuk = cv2.resize(resim, None, fx=0.25, fy=0.25)
    cv2.imshow(isim, kucuk)

cv2.waitKey(0)
cv2.destroyAllWindows()

print(pytesseract.image_to_string(bw, lang=DIL))
