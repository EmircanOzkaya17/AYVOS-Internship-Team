# -*- coding: utf-8 -*-
"""
Görev 27 - OCR + Bounding Box Görselleştirme

Tesseract tarafından algılanan kelimelerin metin, güven skoru ve
konum bilgilerini pytesseract.image_to_data ile alır. Güven eşiğini
geçen kelimeleri kutularla işaretleyerek sonuç görseline kaydeder.
"""

from pathlib import Path
import csv

import cv2
import pytesseract
from pytesseract import Output


# Windows'taki Tesseract kurulum yolu
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# Proje ayarları
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT / "assets" / "images" / "receipt_save_mart.jpg"
OUTPUT_DIR = PROJECT_ROOT / "results" / "ocr_bounding_boxes"

SCALE_FACTOR = 2
MIN_CONFIDENCE = 40.0
TESSERACT_CONFIG = "--oem 3 --psm 6"


def confidence_color(confidence):
    """
    Güven skoruna göre BGR renk döndürür.

    80-100: Yeşil
    60-79 : Turuncu
    40-59 : Kırmızı
    """
    if confidence >= 80:
        return (0, 180, 0)
    if confidence >= 60:
        return (0, 165, 255)
    return (0, 0, 255)


def draw_text_label(image, text, confidence, x, y, color):
    """Kutunun üzerine OCR metnini ve güven skorunu yazar."""
    label = f"{text} ({confidence:.0f})"
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.45
    thickness = 1

    (label_width, label_height), baseline = cv2.getTextSize(
        label,
        font,
        font_scale,
        thickness,
    )

    label_y = max(y - 6, label_height + baseline + 4)

    cv2.rectangle(
        image,
        (x, label_y - label_height - baseline - 4),
        (x + label_width + 6, label_y + baseline),
        color,
        -1,
    )

    cv2.putText(
        image,
        label,
        (x + 3, label_y - 3),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA,
    )


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    original = cv2.imread(str(IMAGE_PATH))
    if original is None:
        raise FileNotFoundError(
            f"Görsel bulunamadı: {IMAGE_PATH}\n"
            "Dosya adının receipt_save_mart.jpg olduğundan emin ol."
        )

    # Küçük fiş yazılarının daha rahat algılanması için görüntüyü büyüt.
    resized = cv2.resize(
        original,
        None,
        fx=SCALE_FACTOR,
        fy=SCALE_FACTOR,
        interpolation=cv2.INTER_CUBIC,
    )

    # Önceki görevlerde iyi sonuç verdiği için OCR girişini gri tonlamaya çevir.
    grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)

    # image_to_data; metne ek olarak kutu koordinatları ve güven skoru verir.
    ocr_data = pytesseract.image_to_data(
        grayscale,
        lang="eng",
        config=TESSERACT_CONFIG,
        output_type=Output.DICT,
    )

    annotated = resized.copy()
    detected_words = []
    csv_rows = []

    total_results = len(ocr_data["text"])

    for index in range(total_results):
        text = ocr_data["text"][index].strip()

        try:
            confidence = float(ocr_data["conf"][index])
        except (TypeError, ValueError):
            confidence = -1.0

        # Boş sonuçları, kelime seviyesinde olmayan satırları ve
        # düşük güvenli tahminleri çizme.
        level = int(ocr_data["level"][index])
        if not text or level != 5 or confidence < MIN_CONFIDENCE:
            continue

        x = int(ocr_data["left"][index])
        y = int(ocr_data["top"][index])
        width = int(ocr_data["width"][index])
        height = int(ocr_data["height"][index])

        color = confidence_color(confidence)

        cv2.rectangle(
            annotated,
            (x, y),
            (x + width, y + height),
            color,
            2,
        )

        draw_text_label(
            annotated,
            text,
            confidence,
            x,
            y,
            color,
        )

        detected_words.append(text)

        csv_rows.append(
            {
                "text": text,
                "confidence": round(confidence, 2),
                "left": x,
                "top": y,
                "width": width,
                "height": height,
                "right": x + width,
                "bottom": y + height,
                "block_num": ocr_data["block_num"][index],
                "paragraph_num": ocr_data["par_num"][index],
                "line_num": ocr_data["line_num"][index],
                "word_num": ocr_data["word_num"][index],
            }
        )

        print(
            f"{text:<18} | Güven: {confidence:6.2f} | "
            f"Kutu: ({x}, {y}, {width}, {height})"
        )

    annotated_path = OUTPUT_DIR / "receipt_bounding_boxes.jpg"
    text_path = OUTPUT_DIR / "detected_words.txt"
    csv_path = OUTPUT_DIR / "ocr_word_data.csv"

    cv2.imwrite(str(annotated_path), annotated)

    text_path.write_text(
        " ".join(detected_words),
        encoding="utf-8",
    )

    fieldnames = [
        "text",
        "confidence",
        "left",
        "top",
        "width",
        "height",
        "right",
        "bottom",
        "block_num",
        "paragraph_num",
        "line_num",
        "word_num",
    ]

    with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(csv_rows)

    if csv_rows:
        average_confidence = sum(
            row["confidence"] for row in csv_rows
        ) / len(csv_rows)
    else:
        average_confidence = 0.0

    print("\nİşlem tamamlandı.")
    print(f"Güven eşiği: {MIN_CONFIDENCE}")
    print(f"İşaretlenen kelime sayısı: {len(csv_rows)}")
    print(f"Ortalama güven skoru: {average_confidence:.2f}")
    print(f"Bounding box görseli: {annotated_path}")
    print(f"Algılanan kelimeler: {text_path}")
    print(f"Kelime ve koordinat verileri: {csv_path}")


if __name__ == "__main__":
    main()