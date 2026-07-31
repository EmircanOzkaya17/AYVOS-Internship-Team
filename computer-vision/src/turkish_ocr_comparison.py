# -*- coding: utf-8 -*-
"""
Görev 28 - OCR ile Türkçe Metin Tanıma

Aynı Türkçe görseli önce İngilizce (eng), sonra Türkçe (tur) Tesseract
dil modeliyle okur. İki ayrı işaretlenmiş sonuç görseli ve yan yana
karşılaştırma görseli oluşturur.
"""

from pathlib import Path

import cv2
import pytesseract
from PIL import Image, ImageDraw, ImageFont
from pytesseract import Output



pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)



PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT / "assets" / "images" / "turkish_uav_warning.png"
OUTPUT_DIR = PROJECT_ROOT / "results" / "turkish_ocr_comparison"

TESSERACT_CONFIG = "--oem 3 --psm 6"
MIN_CONFIDENCE = 0.0


def load_font(size, bold=False):
    """Türkçe karakterleri destekleyen bir Windows yazı tipi yükler."""
    candidates = [
        Path(r"C:\Windows\Fonts\arialbd.ttf" if bold else r"C:\Windows\Fonts\arial.ttf"),
        Path(r"C:\Windows\Fonts\seguisb.ttf" if bold else r"C:\Windows\Fonts\segoeui.ttf"),
    ]

    for font_path in candidates:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size)

    return ImageFont.load_default()


def run_ocr(grayscale, language):
    """Metni ve kelime seviyesindeki ayrıntılı OCR verisini döndürür."""
    text = pytesseract.image_to_string(
        grayscale,
        lang=language,
        config=TESSERACT_CONFIG,
    ).strip()

    data = pytesseract.image_to_data(
        grayscale,
        lang=language,
        config=TESSERACT_CONFIG,
        output_type=Output.DICT,
    )

    return text, data


def annotate_words(source_image, ocr_data, color):
    """
    Kelime seviyesindeki OCR sonuçlarını kutularla işaretler.

    Çizim için Pillow kullanılır; çünkü cv2.putText Türkçe karakterleri
    güvenilir şekilde gösteremez.
    """
    annotated = source_image.copy()
    draw = ImageDraw.Draw(annotated)
    label_font = load_font(20, bold=True)

    accepted_words = []
    confidences = []

    for index, raw_text in enumerate(ocr_data["text"]):
        text = raw_text.strip()

        try:
            confidence = float(ocr_data["conf"][index])
        except (TypeError, ValueError):
            confidence = -1.0

        level = int(ocr_data["level"][index])

        if not text or level != 5 or confidence < MIN_CONFIDENCE:
            continue

        x = int(ocr_data["left"][index])
        y = int(ocr_data["top"][index])
        width = int(ocr_data["width"][index])
        height = int(ocr_data["height"][index])

        draw.rectangle(
            (x, y, x + width, y + height),
            outline=color,
            width=3,
        )

        label = f"{text} ({confidence:.0f})"
        label_box = draw.textbbox((0, 0), label, font=label_font)
        label_width = label_box[2] - label_box[0]
        label_height = label_box[3] - label_box[1]

        label_x = min(x, annotated.width - label_width - 10)
        label_y = max(y - label_height - 10, 2)

        draw.rectangle(
            (
                label_x,
                label_y,
                label_x + label_width + 8,
                label_y + label_height + 6,
            ),
            fill=color,
        )
        draw.text(
            (label_x + 4, label_y + 1),
            label,
            font=label_font,
            fill="white",
        )

        accepted_words.append(text)
        confidences.append(confidence)

    return annotated, accepted_words, confidences


def create_comparison(english_image, turkish_image):
    """İngilizce ve Türkçe OCR sonuçlarını yan yana birleştirir."""
    header_height = 95
    gap = 20
    panel_width = english_image.width
    panel_height = english_image.height

    comparison = Image.new(
        "RGB",
        (
            panel_width * 2 + gap,
            panel_height + header_height,
        ),
        "white",
    )

    comparison.paste(english_image, (0, header_height))
    comparison.paste(turkish_image, (panel_width + gap, header_height))

    draw = ImageDraw.Draw(comparison)
    header_font = load_font(34, bold=True)

    left_title = "İNGİLİZCE MODEL — lang='eng'"
    right_title = "TÜRKÇE MODEL — lang='tur'"

    left_box = draw.textbbox((0, 0), left_title, font=header_font)
    right_box = draw.textbbox((0, 0), right_title, font=header_font)

    left_x = (panel_width - (left_box[2] - left_box[0])) // 2
    right_x = (
        panel_width
        + gap
        + (panel_width - (right_box[2] - right_box[0])) // 2
    )

    draw.text((left_x, 25), left_title, font=header_font, fill=(30, 90, 200))
    draw.text((right_x, 25), right_title, font=header_font, fill=(20, 150, 80))

    draw.rectangle(
        (panel_width, 0, panel_width + gap, comparison.height),
        fill=(225, 230, 235),
    )

    return comparison


def average(values):
    """Liste boş değilse ortalamayı, boşsa sıfırı döndürür."""
    return sum(values) / len(values) if values else 0.0


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Görsel bulunamadı: {IMAGE_PATH}\n"
            "turkish_uav_warning.png dosyasını assets/images klasörüne koy."
        )

    # OpenCV görüntüsü OCR için, Pillow görüntüsü Türkçe etiket çizimi için.
    cv_image = cv2.imread(str(IMAGE_PATH))
    if cv_image is None:
        raise ValueError(f"Görsel açılamadı: {IMAGE_PATH}")

    grayscale = cv2.cvtColor(cv_image, cv2.COLOR_BGR2GRAY)
    source_image = Image.open(IMAGE_PATH).convert("RGB")

    english_text, english_data = run_ocr(grayscale, "eng")
    turkish_text, turkish_data = run_ocr(grayscale, "tur")

    english_visual, english_words, english_confidences = annotate_words(
        source_image,
        english_data,
        color=(30, 90, 200),
    )
    turkish_visual, turkish_words, turkish_confidences = annotate_words(
        source_image,
        turkish_data,
        color=(20, 150, 80),
    )

    comparison = create_comparison(
        english_visual,
        turkish_visual,
    )

    english_visual_path = OUTPUT_DIR / "01_english_ocr_result.png"
    turkish_visual_path = OUTPUT_DIR / "02_turkish_ocr_result.png"
    comparison_path = OUTPUT_DIR / "03_language_comparison.png"
    english_text_path = OUTPUT_DIR / "english_ocr_text.txt"
    turkish_text_path = OUTPUT_DIR / "turkish_ocr_text.txt"

    english_visual.save(english_visual_path)
    turkish_visual.save(turkish_visual_path)
    comparison.save(comparison_path)

    english_text_path.write_text(english_text, encoding="utf-8")
    turkish_text_path.write_text(turkish_text, encoding="utf-8")

    print("\n--- İNGİLİZCE MODEL SONUCU: lang='eng' ---")
    print(english_text if english_text else "Metin algılanamadı.")

    print("\n--- TÜRKÇE MODEL SONUCU: lang='tur' ---")
    print(turkish_text if turkish_text else "Metin algılanamadı.")

    print("\n--- KARŞILAŞTIRMA ÖZETİ ---")
    print(
        f"İngilizce model: {len(english_words)} kelime | "
        f"Ortalama güven: {average(english_confidences):.2f}"
    )
    print(
        f"Türkçe model:   {len(turkish_words)} kelime | "
        f"Ortalama güven: {average(turkish_confidences):.2f}"
    )

    print("\nİşlem tamamlandı.")
    print(f"İngilizce OCR görseli: {english_visual_path}")
    print(f"Türkçe OCR görseli: {turkish_visual_path}")
    print(f"Yan yana karşılaştırma: {comparison_path}")
    print(f"İngilizce metin: {english_text_path}")
    print(f"Türkçe metin: {turkish_text_path}")


if __name__ == "__main__":
    main()