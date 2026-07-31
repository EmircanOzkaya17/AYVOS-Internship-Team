# -*- coding: utf-8 -*-
"""
Görev 31 - OCR ile Alan Bazlı Veri Çıkarımı

Sabit şablona sahip sentetik İHA personel kartındaki alanları oransal
ROI koordinatlarıyla kırpar, her alanı uygun Tesseract ayarlarıyla okur
ve sonuçları JSON/CSV olarak kaydeder.
"""

from pathlib import Path
import csv
import json
import re

import cv2
import pytesseract
from PIL import Image, ImageDraw, ImageFont


# Windows'taki Tesseract yolu
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# Proje yolları
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = (
    PROJECT_ROOT
    / "assets"
    / "images"
    / "uav_personnel_test_card.png"
)
OUTPUT_DIR = PROJECT_ROOT / "results" / "ocr_field_extraction"
REGIONS_DIR = OUTPUT_DIR / "regions"


# Kart şablonundaki değer bölgeleri.
# Koordinat biçimi: (sol, üst, sağ, alt)
# Değerler piksel değil, görüntü boyutuna göre 0-1 arasındaki oranlardır.
FIELD_TEMPLATES = {
    "ad_soyad": {
        "label": "Ad Soyad",
        "coords": (0.36, 0.29, 0.93, 0.37),
        "field_type": "text",
        "lang": "tur",
        "whitelist": None,
    },
    "tc_kimlik_no": {
        "label": "T.C. Kimlik No",
        "coords": (0.36, 0.445, 0.63, 0.525),
        "field_type": "tc",
        "lang": "eng",
        "whitelist": "0123456789",
    },
    "dogum_tarihi": {
        "label": "Doğum Tarihi",
        "coords": (0.65, 0.445, 0.93, 0.525),
        "field_type": "date",
        "lang": "eng",
        "whitelist": "0123456789.",
    },
    "gorev": {
        "label": "Görev",
        "coords": (0.36, 0.60, 0.63, 0.68),
        "field_type": "text",
        "lang": "tur",
        "whitelist": None,
    },
    "yetki_tarihi": {
        "label": "Yetki Tarihi",
        "coords": (0.65, 0.60, 0.93, 0.68),
        "field_type": "date",
        "lang": "eng",
        "whitelist": "0123456789.",
    },
    "kart_no": {
        "label": "Kart No",
        "coords": (0.36, 0.755, 0.63, 0.835),
        "field_type": "card",
        "lang": "eng",
        "whitelist": "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
    },
    "birim": {
        "label": "Birim",
        "coords": (0.65, 0.755, 0.95, 0.835),
        "field_type": "text",
        "lang": "tur",
        "whitelist": None,
    },
}


FIELD_COLORS = {
    "ad_soyad": (25, 110, 210),
    "tc_kimlik_no": (200, 70, 55),
    "dogum_tarihi": (30, 155, 80),
    "gorev": (140, 75, 190),
    "yetki_tarihi": (220, 135, 30),
    "kart_no": (20, 145, 170),
    "birim": (100, 110, 120),
}


def ratio_to_pixels(image, coords):
    """Oransal şablon koordinatlarını piksel koordinatlarına dönüştürür."""
    height, width = image.shape[:2]
    left, top, right, bottom = coords

    return (
        int(width * left),
        int(height * top),
        int(width * right),
        int(height * bottom),
    )


def crop_region(image, pixel_coords):
    """Piksel koordinatlarına göre görüntü bölgesini kırpar."""
    x1, y1, x2, y2 = pixel_coords
    return image[y1:y2, x1:x2]


def preprocess_region(region):
    """Küçük alan yazılarını büyütür ve Otsu eşikleme uygular."""
    resized = cv2.resize(
        region,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC,
    )

    _, thresholded = cv2.threshold(
        resized,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )

    return thresholded


def run_field_ocr(region, language, whitelist=None):
    """Tek satırlık bir alan üzerinde OCR çalıştırır."""
    config = "--oem 3 --psm 7"

    if whitelist:
        config += f" -c tessedit_char_whitelist={whitelist}"

    return pytesseract.image_to_string(
        region,
        lang=language,
        config=config,
    ).strip()


def clean_text_field(raw_text):
    """Ad, görev ve birim gibi metin alanlarını temizler."""
    cleaned = re.sub(
        r"[^A-Za-zÇĞİÖŞÜçğıöşü\s]",
        "",
        raw_text,
    )
    return re.sub(r"\s+", " ", cleaned).strip()


def extract_tc_number(raw_text):
    """OCR çıktısından 11 basamaklı test kimlik numarasını çıkarır."""
    digits = re.sub(r"\D", "", raw_text)
    match = re.search(r"\d{11}", digits)
    return match.group(0) if match else ""


def extract_date(raw_text):
    """OCR çıktısından GG.AA.YYYY biçimindeki tarihi çıkarır."""
    match = re.search(
        r"\b\d{2}[./-]\d{2}[./-]\d{4}\b",
        raw_text,
    )

    if not match:
        return ""

    return re.sub(r"[/-]", ".", match.group(0))


def extract_card_number(raw_text):
    """Kart numarasını büyük harf, rakam ve tire biçiminde temizler."""
    return re.sub(
        r"[^A-Z0-9-]",
        "",
        raw_text.upper(),
    )


def clean_field_value(raw_text, field_type):
    """Alan türüne uygun temizleme/çıkarım fonksiyonunu seçer."""
    if field_type == "tc":
        return extract_tc_number(raw_text)

    if field_type == "date":
        return extract_date(raw_text)

    if field_type == "card":
        return extract_card_number(raw_text)

    return clean_text_field(raw_text)


def load_font(size, bold=False):
    """Türkçe karakter destekli Windows fontu yükler."""
    candidates = [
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

    for font_path in candidates:
        if font_path.exists():
            return ImageFont.truetype(str(font_path), size)

    return ImageFont.load_default()


def draw_detected_field(
    draw,
    pixel_coords,
    label,
    value,
    color,
    font,
    canvas_width,
):
    """Tespit edilen alanı kart üzerinde kutu ve etiketle gösterir."""
    x1, y1, x2, y2 = pixel_coords

    draw.rectangle(
        (x1, y1, x2, y2),
        outline=color,
        width=4,
    )

    display_text = f"{label}: {value or 'OKUNAMADI'}"
    text_box = draw.textbbox((0, 0), display_text, font=font)
    text_width = text_box[2] - text_box[0]
    text_height = text_box[3] - text_box[1]

    label_x = min(x1, canvas_width - text_width - 12)
    label_y = max(y1 - text_height - 14, 4)

    draw.rectangle(
        (
            label_x,
            label_y,
            label_x + text_width + 10,
            label_y + text_height + 8,
        ),
        fill=color,
    )
    draw.text(
        (label_x + 5, label_y + 2),
        display_text,
        font=font,
        fill="white",
    )


def save_csv(results, csv_path):
    """Alan sonuçlarını tek satırlık CSV dosyasına kaydeder."""
    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=list(results.keys()),
        )
        writer.writeheader()
        writer.writerow(results)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    REGIONS_DIR.mkdir(parents=True, exist_ok=True)

    color_image = cv2.imread(str(IMAGE_PATH))
    if color_image is None:
        raise FileNotFoundError(
            f"Görsel bulunamadı: {IMAGE_PATH}\n"
            "uav_personnel_test_card.png dosyasını assets/images klasörüne koy."
        )

    grayscale = cv2.cvtColor(
        color_image,
        cv2.COLOR_BGR2GRAY,
    )

    annotated = Image.open(IMAGE_PATH).convert("RGB")
    draw = ImageDraw.Draw(annotated)
    label_font = load_font(20, bold=True)

    extracted_results = {}
    detailed_results = {}

    for field_name, field_info in FIELD_TEMPLATES.items():
        pixel_coords = ratio_to_pixels(
            grayscale,
            field_info["coords"],
        )

        region = crop_region(
            grayscale,
            pixel_coords,
        )
        processed_region = preprocess_region(region)

        raw_text = run_field_ocr(
            processed_region,
            language=field_info["lang"],
            whitelist=field_info["whitelist"],
        )

        extracted_value = clean_field_value(
            raw_text,
            field_info["field_type"],
        )

        extracted_results[field_name] = extracted_value
        detailed_results[field_name] = {
            "label": field_info["label"],
            "raw_ocr": raw_text,
            "extracted_value": extracted_value,
            "pixel_coords": list(pixel_coords),
        }

        region_path = REGIONS_DIR / f"{field_name}.png"
        cv2.imwrite(
            str(region_path),
            processed_region,
        )

        draw_detected_field(
            draw,
            pixel_coords,
            field_info["label"],
            extracted_value,
            FIELD_COLORS[field_name],
            label_font,
            annotated.width,
        )

        print(
            f"{field_info['label']:<18} | "
            f"Ham OCR: {raw_text:<20} | "
            f"Çıkarılan: {extracted_value or 'OKUNAMADI'}"
        )

    json_path = OUTPUT_DIR / "extracted_fields.json"
    csv_path = OUTPUT_DIR / "extracted_fields.csv"
    detailed_json_path = OUTPUT_DIR / "detailed_ocr_results.json"
    annotated_path = OUTPUT_DIR / "detected_field_regions.png"

    json_path.write_text(
        json.dumps(
            extracted_results,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    detailed_json_path.write_text(
        json.dumps(
            detailed_results,
            ensure_ascii=False,
            indent=4,
        ),
        encoding="utf-8",
    )

    save_csv(extracted_results, csv_path)
    annotated.save(annotated_path)

    print("\nİşlem tamamlandı.")
    print(f"Çıkarılan alanlar (JSON): {json_path}")
    print(f"Çıkarılan alanlar (CSV): {csv_path}")
    print(f"Ayrıntılı OCR sonuçları: {detailed_json_path}")
    print(f"İşaretlenmiş alanlar: {annotated_path}")
    print(f"Kırpılmış alan görselleri: {REGIONS_DIR}")


if __name__ == "__main__":
    main()