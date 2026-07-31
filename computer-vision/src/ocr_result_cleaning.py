# -*- coding: utf-8 -*-
"""
Görev 29 - OCR Sonuçlarını Temizleme

Türkçe OCR çıktısındaki istenmeyen karakterleri regex ve string
işlemleriyle temizler, boş/anlamsız satırları filtreler ve ham-temiz
metin karşılaştırmasını kaydeder.
"""

from pathlib import Path
import re

import cv2
import pytesseract
from PIL import Image, ImageDraw, ImageFont


# Windows'taki Tesseract yolu
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# Proje yolları ve OCR ayarları
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT / "assets" / "images" / "turkish_uav_warning.png"
OUTPUT_DIR = PROJECT_ROOT / "results" / "ocr_result_cleaning"

TESSERACT_CONFIG = "--oem 3 --psm 6"


# Türkçe/İngilizce harfler, rakamlar, boşluk ve seçilen noktalama
# işaretleri dışındaki karakterleri yakalar.
INVALID_CHARACTER_PATTERN = re.compile(
    r"[^A-Za-zÇĞİÖŞÜçğıöşü0-9\s.,:;!?%/()\-]"
)

# Birden fazla yatay boşluğu yakalar.
MULTIPLE_SPACES_PATTERN = re.compile(r"[ \t]+")

# Satırda en az bir harf veya rakam olup olmadığını kontrol eder.
ALPHANUMERIC_PATTERN = re.compile(
    r"[A-Za-zÇĞİÖŞÜçğıöşü0-9]"
)


def clean_ocr_line(line):
    """Tek bir OCR satırını regex ve string işlemleriyle temizler."""
    line = line.strip()

    # ©, », •, | gibi izin verilmeyen karakterleri kaldır.
    line = INVALID_CHARACTER_PATTERN.sub("", line)

    # Birden fazla boşluğu tek boşluğa indir.
    line = MULTIPLE_SPACES_PATTERN.sub(" ", line)

    # Noktalama işaretlerinden önce oluşan gereksiz boşlukları kaldır.
    line = re.sub(r"\s+([.,:;!?%/)])", r"\1", line)

    # Açılan parantezden sonraki gereksiz boşluğu kaldır.
    line = re.sub(r"([(])\s+", r"\1", line)

    # Satırın kenarında kalmış boşluk ve ayraçları temizle.
    return line.strip(" -_")


def clean_ocr_text(raw_text):
    """OCR metnini satır satır temizler ve anlamsız satırları filtreler."""
    # Farklı işletim sistemlerindeki satır sonlarını standartlaştır.
    normalized_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines = []

    for raw_line in normalized_text.splitlines():
        cleaned_line = clean_ocr_line(raw_line)

        # Boş veya yalnızca noktalama işaretinden oluşan satırları alma.
        if not cleaned_line:
            continue

        if not ALPHANUMERIC_PATTERN.search(cleaned_line):
            continue

        cleaned_lines.append(cleaned_line)

    return "\n".join(cleaned_lines)


def find_invalid_characters(raw_text):
    """Ham OCR çıktısındaki izin verilmeyen benzersiz karakterleri bulur."""
    return sorted(set(INVALID_CHARACTER_PATTERN.findall(raw_text)))


def load_font(size, bold=False):
    """Türkçe karakterleri destekleyen bir Windows yazı tipi yükler."""
    font_candidates = [
        Path(
            r"C:\Windows\Fonts\arialbd.ttf"
            if bold
            else r"C:\Windows\Fonts\arial.ttf"
        ),
        Path(
            r"C:\Windows\Fonts\seguisb.ttf"
            if bold
            else r"C:\Windows\Fonts\segoeui.ttf"
        ),
    ]

    for font_path in font_candidates:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size)

    return ImageFont.load_default()


def create_text_comparison(raw_text, cleaned_text):
    """Ham ve temizlenmiş OCR metnini yan yana gösteren görsel oluşturur."""
    canvas_width = 1800
    canvas_height = 900
    margin = 55
    gap = 40
    header_height = 100
    panel_width = (canvas_width - 2 * margin - gap) // 2

    comparison = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        (238, 242, 246),
    )
    draw = ImageDraw.Draw(comparison)

    title_font = load_font(38, bold=True)
    body_font = load_font(30)

    left_x = margin
    right_x = margin + panel_width + gap
    panel_top = header_height
    panel_bottom = canvas_height - margin

    draw.rounded_rectangle(
        (left_x, panel_top, left_x + panel_width, panel_bottom),
        radius=20,
        fill="white",
        outline=(30, 90, 200),
        width=4,
    )
    draw.rounded_rectangle(
        (right_x, panel_top, right_x + panel_width, panel_bottom),
        radius=20,
        fill="white",
        outline=(20, 150, 80),
        width=4,
    )

    draw.text(
        (left_x + 25, 28),
        "HAM OCR ÇIKTISI",
        font=title_font,
        fill=(30, 90, 200),
    )
    draw.text(
        (right_x + 25, 28),
        "TEMİZLENMİŞ OCR ÇIKTISI",
        font=title_font,
        fill=(20, 150, 80),
    )

    draw.multiline_text(
        (left_x + 30, panel_top + 35),
        raw_text,
        font=body_font,
        fill=(35, 45, 55),
        spacing=18,
    )
    draw.multiline_text(
        (right_x + 30, panel_top + 35),
        cleaned_text,
        font=body_font,
        fill=(35, 45, 55),
        spacing=18,
    )

    return comparison


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(
            f"Görsel bulunamadı: {IMAGE_PATH}\n"
            "turkish_uav_warning.png dosyasını assets/images klasörüne koy."
        )

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    raw_text = pytesseract.image_to_string(
        grayscale,
        lang="tur",
        config=TESSERACT_CONFIG,
    ).strip()

    cleaned_text = clean_ocr_text(raw_text)
    invalid_characters = find_invalid_characters(raw_text)

    raw_text_path = OUTPUT_DIR / "01_raw_ocr_text.txt"
    cleaned_text_path = OUTPUT_DIR / "02_cleaned_ocr_text.txt"
    comparison_path = OUTPUT_DIR / "03_cleaning_comparison.png"

    raw_text_path.write_text(raw_text, encoding="utf-8")
    cleaned_text_path.write_text(cleaned_text, encoding="utf-8")

    comparison = create_text_comparison(raw_text, cleaned_text)
    comparison.save(comparison_path)

    print("\n--- HAM OCR ÇIKTISI ---")
    print(raw_text if raw_text else "Metin algılanamadı.")

    print("\n--- TEMİZLENMİŞ OCR ÇIKTISI ---")
    print(cleaned_text if cleaned_text else "Temizlenmiş metin boş.")

    if invalid_characters:
        printable_characters = ", ".join(
            repr(character) for character in invalid_characters
        )
        print(f"\nKaldırılan benzersiz karakterler: {printable_characters}")
    else:
        print("\nKaldırılacak geçersiz karakter bulunamadı.")

    print("\nİşlem tamamlandı.")
    print(f"Ham OCR metni: {raw_text_path}")
    print(f"Temizlenmiş OCR metni: {cleaned_text_path}")
    print(f"Karşılaştırma görseli: {comparison_path}")


if __name__ == "__main__":
    main()