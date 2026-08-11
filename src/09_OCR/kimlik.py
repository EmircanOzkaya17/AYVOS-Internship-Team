import os
import cv2
import pytesseract
from pytesseract import Output

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESIM_YOLU = os.path.join(BASE_DIR, "..", "..", "assets", "09_OCR", "source-7.jpg")
CIKTI_DIZINI = os.path.join(BASE_DIR, "..", "..", "results", "09_OCR")
os.makedirs(CIKTI_DIZINI, exist_ok=True)

PSM = 11
MIN_GUVEN = 60
OLCEK = 2.0

img = cv2.imread(RESIM_YOLU)
gri = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
_, bw = cv2.threshold(gri, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

bw = cv2.resize(bw, None, fx=OLCEK, fy=OLCEK, interpolation=cv2.INTER_CUBIC)
renkli = cv2.resize(img, None, fx=OLCEK, fy=OLCEK, interpolation=cv2.INTER_CUBIC)

# Ara adımları da kaydet: OCR'ın gerçekte "gördüğü" görüntüler
cv2.imwrite(os.path.join(CIKTI_DIZINI, "28_0_gri.png"), gri)
cv2.imwrite(os.path.join(CIKTI_DIZINI, "28_0_esik.png"), bw)

print("Kurulu diller:", pytesseract.get_languages())

for dil in ["tur", "eng"]:
    veri = pytesseract.image_to_data(bw, lang=dil, config=f"--psm {PSM}",
                                     output_type=Output.DICT)
    cizim = renkli.copy()
    satirlar = {}
    guvenler = []

    for i, kelime in enumerate(veri["text"]):
        kelime = kelime.strip()
        if not kelime or int(veri["conf"][i]) < MIN_GUVEN:
            continue

        guven = int(veri["conf"][i])
        x, y, w, h = (veri["left"][i], veri["top"][i], veri["width"][i], veri["height"][i])
        cv2.rectangle(cizim, (x, y), (x + w, y + h), (0, 0, 255), 2)
        # Kutunun üstüne kelime bazında güven yüzdesini yaz
        cv2.putText(cizim, f"%{guven}", (x, max(15, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 160, 0), 2)

        satirlar.setdefault((veri["block_num"][i], veri["line_num"][i]), []).append((x, kelime))
        guvenler.append(guven)

    ort = sum(guvenler) / len(guvenler) if guvenler else 0
    print(f"\n=== lang={dil} | {len(guvenler)} kelime | güven {ort:.1f} ===")
    for anahtar in sorted(satirlar):
        print(" ".join(k for _, k in sorted(satirlar[anahtar])))

    cv2.imwrite(os.path.join(CIKTI_DIZINI, f"28_{dil}.png"), cizim)
    cv2.imshow(f"lang={dil}", cv2.resize(cizim, None, fx=0.35, fy=0.35))

cv2.waitKey(0)
cv2.destroyAllWindows()