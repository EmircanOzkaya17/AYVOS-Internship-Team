from pathlib import Path

import pytesseract
from PIL import Image, ImageOps


TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    PROJECT_ROOT
    / "assets"
    / "images"
    / "no_drone_text_only.jpg"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "tesseract_uav_ocr"
OUTPUT_PATH = RESULTS_DIR / "no_drone_sign_text.txt"
PROCESSED_IMAGE_PATH = RESULTS_DIR / "processed_text_region.jpg"


def main():
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Görsel bulunamadı: {IMAGE_PATH}\n"
            "Görselin adını ve klasörünü kontrol edin."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    with Image.open(IMAGE_PATH) as image:
        image = image.convert("RGB")

        # Metnin çevresine beyaz boşluk ekler
        image = ImageOps.expand(
            image,
            border=30,
            fill="white"
        )

        # Görüntüyü üç kat büyütür
        image = image.resize(
            (image.width * 3, image.height * 3),
            Image.Resampling.LANCZOS
        )

        # İşlenen görüntüyü karşılaştırma amacıyla kaydeder
        image.save(PROCESSED_IMAGE_PATH)

        raw_text = pytesseract.image_to_string(
            image,
            lang="eng",
            config="--oem 3 --psm 8"
        ).strip()

        extracted_text = raw_text.strip().lstrip("-—_ ").strip()

    print("\n--- OCR SONUCU ---")

    if extracted_text:
        print(extracted_text)
    else:
        print("Görüntüde herhangi bir metin algılanamadı.")

    OUTPUT_PATH.write_text(
        extracted_text,
        encoding="utf-8"
    )

    print(f"\nSonuç dosyası kaydedildi: {OUTPUT_PATH}")
    print(f"İşlenen görüntü kaydedildi: {PROCESSED_IMAGE_PATH}")


if __name__ == "__main__":
    main()