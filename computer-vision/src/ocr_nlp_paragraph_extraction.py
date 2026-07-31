from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import cv2
import pytesseract
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# 1. DOSYA YOLLARI VE OCR AYARLARI
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT / "assets" / "images" / "uav_nlp_paragraph.png"
RESULT_DIR = PROJECT_ROOT / "results" / "ocr_nlp_paragraph_extraction"

RAW_TEXT_PATH = RESULT_DIR / "01_raw_ocr_text.txt"
CLEAN_TEXT_PATH = RESULT_DIR / "02_cleaned_ocr_text.txt"
JSON_PATH = RESULT_DIR / "03_extracted_entities.json"
CSV_PATH = RESULT_DIR / "04_extracted_entities.csv"
SUMMARY_PATH = RESULT_DIR / "05_nlp_entity_comparison.png"

TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
OCR_CONFIG = "--oem 3 --psm 6"


# ---------------------------------------------------------------------------
# 2. TÜRKÇE TARİH VE CÜMLE YAPISI KURALLARI
# ---------------------------------------------------------------------------

MONTHS = (
    "Ocak|Şubat|Mart|Nisan|Mayıs|Haziran|Temmuz|"
    "Ağustos|Eylül|Ekim|Kasım|Aralık"
)

# Etiket aramıyoruz. Türkçe cümledeki dilsel ipuçlarını kullanıyoruz:
# "tarafından" -> öncesi kurum
# "tarihinde"  -> öncesi tarih
# "-nde/-nda"  -> öncesi konum
# "yapılacaktır" -> öncesi faaliyet
SENTENCE_PATTERN = re.compile(
    rf"(?P<kurum>AYVOS\s+.+?)\s+tarafından\s+"
    rf"(?P<tarih>\d{{1,2}}\s+(?:{MONTHS})\s+\d{{4}})\s+tarihinde\s+"
    rf"(?P<konum>.+?)(?:['’]?(?:nde|nda))\s+"
    rf"(?P<faaliyet>.+?)\s+yapılacaktır",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# 3. GÖRÜNTÜ ÖN İŞLEME VE OCR
# ---------------------------------------------------------------------------

def configure_tesseract() -> None:
    if TESSERACT_PATH.exists():
        pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)


def preprocess_image(image_path: Path):
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Görsel açılamadı: {image_path}")

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresholded = cv2.threshold(
        grayscale,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    return thresholded


def run_ocr(processed_image) -> str:
    return pytesseract.image_to_string(
        processed_image,
        lang="tur",
        config=OCR_CONFIG,
    )


# ---------------------------------------------------------------------------
# 4. OCR METNİNİ TEMİZLEME
# ---------------------------------------------------------------------------

def clean_ocr_text(raw_text: str) -> str:
    """Gereksiz karakterleri siler, satır aralarını tek boşluğa dönüştürür."""
    text = raw_text.replace("\r\n", "\n")
    text = re.sub(r"[^\wÇĞİÖŞÜçğıöşü.,'’:/()\-–—\s]", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ---------------------------------------------------------------------------
# 5. PARAGRAFTAN ANLAMLI VARLIKLARI ÇIKARMA
# ---------------------------------------------------------------------------

def extract_entities(cleaned_text: str) -> dict[str, str | None]:
    """
    Doğal cümleyi kurum, tarih, konum ve faaliyet alanlarına ayırır.

    Burada değerler bir etiketten okunmaz. Cümlenin dil yapısı yorumlanır.
    """
    match = SENTENCE_PATTERN.search(cleaned_text)

    if not match:
        return {
            "kurum": None,
            "tarih": None,
            "konum": None,
            "faaliyet": None,
        }

    return {
        key: re.sub(r"\s+", " ", value).strip(" .,")
        for key, value in match.groupdict().items()
    }


# ---------------------------------------------------------------------------
# 6. JSON VE CSV ÇIKTILARI
# ---------------------------------------------------------------------------

def save_results(raw_text: str, cleaned_text: str, entities: dict) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    RAW_TEXT_PATH.write_text(raw_text, encoding="utf-8")
    CLEAN_TEXT_PATH.write_text(cleaned_text, encoding="utf-8")
    JSON_PATH.write_text(
        json.dumps(entities, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["varlık_türü", "çıkarılan_değer"])
        for entity_name, value in entities.items():
            writer.writerow([entity_name, value or "BULUNAMADI"])


# ---------------------------------------------------------------------------
# 7. OCR METNİ VE NLP SONUCUNU GÖRSELLEŞTİRME
# ---------------------------------------------------------------------------

def load_font(size: int, bold: bool = False):
    windows_font = Path(
        rf"C:\Windows\Fonts\{'arialbd.ttf' if bold else 'arial.ttf'}"
    )
    if windows_font.exists():
        return ImageFont.truetype(str(windows_font), size)

    fallback = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    )
    return ImageFont.truetype(fallback, size)


def wrap_text(draw, text: str, font, max_width: int) -> list[str]:
    lines: list[str] = []
    current = ""

    for word in text.split():
        candidate = f"{current} {word}".strip()
        if draw.textbbox((0, 0), candidate, font=font)[2] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word

    if current:
        lines.append(current)

    return lines


def create_summary_image(cleaned_text: str, entities: dict) -> None:
    canvas = Image.new("RGB", (2100, 1000), "#edf2f7")
    draw = ImageDraw.Draw(canvas)

    title_font = load_font(38, bold=True)
    label_font = load_font(27, bold=True)
    body_font = load_font(27)

    draw.text((55, 35), "TEMİZLENMİŞ OCR METNİ", font=title_font, fill="#2165b5")
    draw.text((1100, 35), "NLP İLE ÇIKARILAN ANLAM", font=title_font, fill="#159455")

    draw.rounded_rectangle(
        (45, 105, 1025, 930),
        radius=22,
        fill="white",
        outline="#2165b5",
        width=4,
    )
    draw.rounded_rectangle(
        (1080, 105, 2055, 930),
        radius=22,
        fill="white",
        outline="#159455",
        width=4,
    )

    y = 155
    for line in wrap_text(draw, cleaned_text, body_font, 880):
        draw.text((90, y), line, font=body_font, fill="#1c2e41")
        y += 43

    labels = {
        "kurum": "KİM / KURUM?",
        "tarih": "NE ZAMAN?",
        "konum": "NEREDE?",
        "faaliyet": "NE YAPACAK?",
    }
    colors = {
        "kurum": "#2165b5",
        "tarih": "#d08111",
        "konum": "#8d4fc4",
        "faaliyet": "#159455",
    }

    y = 145
    for name, value in entities.items():
        color = colors[name]
        draw.text((1125, y), labels[name], font=label_font, fill=color)
        y += 42

        shown_value = value or "BULUNAMADI"
        for line in wrap_text(draw, shown_value, body_font, 830):
            draw.text((1125, y), line, font=body_font, fill="#1c2e41")
            y += 40

        draw.line((1125, y + 12, 1995, y + 12), fill="#d8e0e8", width=2)
        y += 55

    canvas.save(SUMMARY_PATH)


# ---------------------------------------------------------------------------
# 8. PROGRAM AKIŞI
# ---------------------------------------------------------------------------

def main() -> None:
    configure_tesseract()

    processed_image = preprocess_image(IMAGE_PATH)
    raw_text = run_ocr(processed_image)
    cleaned_text = clean_ocr_text(raw_text)
    entities = extract_entities(cleaned_text)

    save_results(raw_text, cleaned_text, entities)
    create_summary_image(cleaned_text, entities)

    print("\n--- HAM OCR ÇIKTISI ---")
    print(raw_text.strip())

    print("\n--- TEMİZLENMİŞ OCR METNİ ---")
    print(cleaned_text)

    print("\n--- NLP İLE ANLAM ÇIKARIMI ---")
    print(f"Kurum     : {entities['kurum'] or 'BULUNAMADI'}")
    print(f"Tarih     : {entities['tarih'] or 'BULUNAMADI'}")
    print(f"Konum     : {entities['konum'] or 'BULUNAMADI'}")
    print(f"Faaliyet  : {entities['faaliyet'] or 'BULUNAMADI'}")

    print("\nİşlem tamamlandı.")
    print(f"JSON sonucu:          {JSON_PATH}")
    print(f"CSV sonucu:           {CSV_PATH}")
    print(f"Karşılaştırma görseli:{SUMMARY_PATH}")


if __name__ == "__main__":
    main()