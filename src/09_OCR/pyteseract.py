import os
import pytesseract
from PIL import Image

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESIM_YOLU = os.path.join(BASE_DIR, "..", "..", "assets", "09_OCR", "ocr_picture.png")

veri = pytesseract.image_to_data(Image.open(RESIM_YOLU), lang="tur",
                                 output_type=pytesseract.Output.DICT)
for kelime, guven in zip(veri["text"], veri["conf"]):
    if kelime.strip():
        print(f"%{guven}  {kelime}")
