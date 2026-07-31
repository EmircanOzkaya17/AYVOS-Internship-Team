from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import cv2
import pytesseract
from PIL import Image, ImageDraw, ImageFont


# ---------------------------------------------------------------------------
# 1. DOSYA YOLLARI VE TESSERACT AYARLARI
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT / "assets" / "images" / "uav_flight_mission_notice.png"
RESULT_DIR = PROJECT_ROOT / "results" / "ocr_nlp_information_extraction"

RAW_TEXT_PATH = RESULT_DIR / "01_raw_ocr_text.txt"
CLEAN_TEXT_PATH = RESULT_DIR / "02_cleaned_ocr_text.txt"
JSON_PATH = RESULT_DIR / "03_extracted_information.json"
CSV_PATH = RESULT_DIR / "04_extracted_information.csv"
SUMMARY_IMAGE_PATH = RESULT_DIR / "05_nlp_extraction_summary.png"

TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
OCR_CONFIG = "--oem 3 --psm 6"


# ---------------------------------------------------------------------------
# 2. ANLAMLI ALANLARI TANIMLAYAN REGEX KURALLARI
# ---------------------------------------------------------------------------

# Her regex bir alan etiketini bulur ve ':' işaretinden sonraki değeri yakalar.
# [İI] gibi alternatifler, küçük OCR karakter hatalarına karşı tolerans sağlar.
FIELD_RULES = {
    "belge_no": re.compile(
        r"^BELGE\s+NO\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE
    ),
    "kurum": re.compile(
        r"^KURUM\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE
    ),
    "adres": re.compile(
        r"^ADRES\s*:\s*(.+)$", re.IGNORECASE | re.MULTILINE
    ),
    "operasyon_bolgesi": re.compile(
        r"^OPERASYON\s+B[ÖO]LGES[İI]\s*:\s*(.+)$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "ucus_tarihi": re.compile(
        r"^U[ÇC]U[ŞS]\s+TAR[İI]H[İI]\s*:\s*"
        r"(\d{2}[./-]\d{2}[./-]\d{4})$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "ucus_saati": re.compile(
        r"^U[ÇC]U[ŞS]\s+SAAT[İI]\s*:\s*"
        r"(\d{2}:\d{2}\s*[-–—]\s*\d{2}:\d{2})$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "gorev_amaci": re.compile(
        r"^G[ÖO]REV\s+AMACI\s*:\s*(.+)$",
        re.IGNORECASE | re.MULTILINE,
    ),
    "sorumlu_birim": re.compile(
        r"^SORUMLU\s+B[İI]R[İI]M\s*:\s*(.+)$",
        re.IGNORECASE | re.MULTILINE,
    ),
}

DATE_RULE = re.compile(r"\b\d{2}[./-]\d{2}[./-]\d{4}\b")
TIME_RULE = re.compile(r"\b\d{2}:\d{2}\b")

DISPLAY_NAMES = {
    "belge_no": "Belge No",
    "kurum": "Kurum",
    "adres": "Adres",
    "operasyon_bolgesi": "Operasyon Bölgesi",
    "ucus_tarihi": "Uçuş Tarihi",
    "ucus_saati": "Uçuş Saati",
    "gorev_amaci": "Görev Amacı",
    "sorumlu_birim": "Sorumlu Birim",
}


# ---------------------------------------------------------------------------
# 3. GÖRÜNTÜ ÖN İŞLEME VE OCR
# ---------------------------------------------------------------------------

def configure_tesseract() -> None:
    """Windows'taki Tesseract çalıştırılabilir dosyasını ayarlar."""
    if TESSERACT_PATH.exists():
        pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)


def preprocess_image(image_path: Path):
    """Görüntüyü gri tona ve Otsu eşiklemeli siyah-beyaz hâle getirir."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise FileNotFoundError(f"Görsel bulunamadı veya açılamadı: {image_path}")

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresholded = cv2.threshold(
        grayscale, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    return thresholded


def run_ocr(processed_image) -> str:
    """Ön işlenmiş belgenin tamamını Türkçe Tesseract modeliyle okur."""
    return pytesseract.image_to_string(
        processed_image,
        lang="tur",
        config=OCR_CONFIG,
    )


# ---------------------------------------------------------------------------
# 4. OCR METNİNİ TEMİZLEME
# ---------------------------------------------------------------------------

def clean_ocr_text(raw_text: str) -> str:
    """Satırları koruyup gereksiz boşluk ve kontrol karakterlerini temizler."""
    cleaned_lines = []

    for line in raw_text.replace("\r\n", "\n").split("\n"):
        line = re.sub(r"[^\wÇĞİÖŞÜçğıöşü.,:/()\-–—\s]", "", line)
        line = re.sub(r"[ \t]+", " ", line).strip()

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


# ---------------------------------------------------------------------------
# 5. REGEX TABANLI NLP / ANLAM ÇIKARIMI
# ---------------------------------------------------------------------------

def extract_meaningful_information(cleaned_text: str) -> dict:
    """
    Serbest OCR metnini anlamlı ve isimlendirilmiş alanlara dönüştürür.

    OCR yalnızca karakterleri okur. Bu fonksiyon ise hangi satırın kurum,
    adres, tarih veya görev amacı olduğunu belirleyerek metne anlam kazandırır.
    """
    fields = {}

    for field_name, rule in FIELD_RULES.items():
        match = rule.search(cleaned_text)
        fields[field_name] = match.group(1).strip() if match else None

    # Etiketlerden bağımsız genel tarih/saat varlıklarını da çıkarır.
    entities = {
        "dates": list(dict.fromkeys(DATE_RULE.findall(cleaned_text))),
        "times": list(dict.fromkeys(TIME_RULE.findall(cleaned_text))),
    }

    return {
        "fields": fields,
        "entities": entities,
    }


# ---------------------------------------------------------------------------
# 6. SONUÇLARI DOSYALARA KAYDETME
# ---------------------------------------------------------------------------

def save_results(raw_text: str, cleaned_text: str, result: dict) -> None:
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    RAW_TEXT_PATH.write_text(raw_text, encoding="utf-8")
    CLEAN_TEXT_PATH.write_text(cleaned_text, encoding="utf-8")
    JSON_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["alan", "değer"])
        for field_name, value in result["fields"].items():
            writer.writerow([DISPLAY_NAMES[field_name], value or "BULUNAMADI"])


# ---------------------------------------------------------------------------
# 7. KAYNAK BELGE + ÇIKARILAN BİLGİLER KARŞILAŞTIRMASI
# ---------------------------------------------------------------------------

def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
    font_name = "arialbd.ttf" if bold else "arial.ttf"
    font_path = Path(r"C:\Windows\Fonts") / font_name

    if font_path.exists():
        return ImageFont.truetype(str(font_path), size)

    fallback = (
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    )
    return ImageFont.truetype(fallback, size)


def wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont,
    max_width: int,
) -> list[str]:
    """Uzun değerleri özet görselinin genişliğine göre satırlara böler."""
    words = text.split()
    lines: list[str] = []
    current = ""

    for word in words:
        candidate = f"{current} {word}".strip()
        width = draw.textbbox((0, 0), candidate, font=font)[2]

        if width <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word

    if current:
        lines.append(current)

    return lines


def create_summary_image(source_path: Path, result: dict) -> None:
    """Kaynak belgeyi ve yapılandırılmış NLP sonucunu yan yana gösterir."""
    source = Image.open(source_path).convert("RGB")
    source.thumbnail((1050, 850))

    canvas = Image.new("RGB", (2200, 1050), "#edf2f7")
    draw = ImageDraw.Draw(canvas)

    title_font = load_font(38, bold=True)
    label_font = load_font(25, bold=True)
    value_font = load_font(25)

    draw.text((55, 35), "KAYNAK BELGE", font=title_font, fill="#1f5fae")
    draw.text(
        (1160, 35),
        "OCR + NLP ANLAM ÇIKARIMI",
        font=title_font,
        fill="#159455",
    )

    canvas.paste(source, (55, 115))
    draw.rounded_rectangle(
        (1135, 105, 2145, 995),
        radius=20,
        fill="white",
        outline="#159455",
        width=4,
    )

    y = 145
    for field_name, value in result["fields"].items():
        display_name = DISPLAY_NAMES[field_name]
        shown_value = value or "BULUNAMADI"

        draw.text((1175, y), f"{display_name}:", font=label_font, fill="#1f5fae")
        y += 35

        for line in wrap_text(draw, shown_value, value_font, 900):
            draw.text((1175, y), line, font=value_font, fill="#1d2f42")
            y += 33

        y += 19

    canvas.save(SUMMARY_IMAGE_PATH)


# ---------------------------------------------------------------------------
# 8. PROGRAM AKIŞI
# ---------------------------------------------------------------------------

def main() -> None:
    configure_tesseract()

    processed_image = preprocess_image(IMAGE_PATH)
    raw_text = run_ocr(processed_image)
    cleaned_text = clean_ocr_text(raw_text)
    result = extract_meaningful_information(cleaned_text)

    save_results(raw_text, cleaned_text, result)
    create_summary_image(IMAGE_PATH, result)

    print("\n--- HAM OCR ÇIKTISI ---")
    print(raw_text.strip())

    print("\n--- TEMİZLENMİŞ OCR METNİ ---")
    print(cleaned_text)

    print("\n--- OCR + NLP ANLAM ÇIKARIMI ---")
    for field_name, value in result["fields"].items():
        print(f"{DISPLAY_NAMES[field_name]:20} | {value or 'BULUNAMADI'}")

    print("\n--- GENEL VARLIKLAR ---")
    print("Tarihler:", ", ".join(result["entities"]["dates"]) or "BULUNAMADI")
    print("Saatler: ", ", ".join(result["entities"]["times"]) or "BULUNAMADI")

    print("\nİşlem tamamlandı.")
    print(f"Yapılandırılmış bilgiler (JSON): {JSON_PATH}")
    print(f"Yapılandırılmış bilgiler (CSV):  {CSV_PATH}")
    print(f"Karşılaştırma görseli:           {SUMMARY_IMAGE_PATH}")


if __name__ == "__main__":
    main()