# -*- coding: utf-8 -*-
"""
Görev 30 - OCR Post-Processing ve Düzeltme

Hatalı OCR metnini temel karakter temizliğinden geçirir, Türkçe alan
sözlüğündeki kelimelerle Levenshtein Distance kullanarak karşılaştırır,
en yakın doğru kelimeleri tahmin eder ve metni hizalar.
"""

from pathlib import Path
import csv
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
OUTPUT_DIR = PROJECT_ROOT / "results" / "ocr_postprocessing"

# İngilizce model bilinçli olarak kullanılıyor. Böylece Türkçe karakter
# hataları oluşuyor ve post-processing etkisi görülebiliyor.
OCR_LANGUAGE = "eng"
TESSERACT_CONFIG = "--oem 3 --psm 6"


# Görselde geçmesini beklediğimiz alan sözlüğü.
# Gerçek projelerde bu liste veritabanı, kurum sözlüğü veya dosyadan gelebilir.
DOMAIN_VOCABULARY = [
    "DİKKAT",
    "İHA",
    "UÇUŞ",
    "BÖLGESİ",
    "YETKİSİZ",
    "GİRİŞ",
    "YASAKTIR",
    "Bu",
    "bölgede",
    "görüntü",
    "işleme",
    "ve",
    "ölçüm",
    "çalışması",
    "yapılmaktadır",
    "Çalışanların",
    "güvenliği",
    "için",
    "bölgeye",
    "yaklaşmayınız",
    "İLETİŞİM",
    "Güvenlik",
    "Birimi",
]


# Kelime karşılaştırmasında Türkçe harfleri ortak Latin biçimine indirger.
# Örnek: "görüntü" ve "goruntu" aynı temel biçime dönüşür.
TURKISH_FOLD_MAP = str.maketrans(
    {
        "Ç": "c",
        "ç": "c",
        "Ğ": "g",
        "ğ": "g",
        "İ": "i",
        "I": "i",
        "ı": "i",
        "Ö": "o",
        "ö": "o",
        "Ş": "s",
        "ş": "s",
        "Ü": "u",
        "ü": "u",
    }
)

INVALID_CHARACTER_PATTERN = re.compile(
    r"[^A-Za-zÇĞİÖŞÜçğıöşü0-9\s.,:;!?%/()\-]"
)
WORD_PATTERN = re.compile(r"[A-Za-zÇĞİÖŞÜçğıöşü]+")
TOKEN_PATTERN = re.compile(
    r"[A-Za-zÇĞİÖŞÜçğıöşü]+|\d+(?:/\d+)?|[.,:;!?%/()\-]"
)


def normalize_for_comparison(word):
    """Türkçe karakterleri sadeleştirip küçük harfe dönüştürür."""
    return word.translate(TURKISH_FOLD_MAP).lower()


def levenshtein_distance(source, target):
    """
    İki metin arasındaki minimum ekleme, silme ve değiştirme
    işlem sayısını hesaplar.
    """
    if source == target:
        return 0

    if not source:
        return len(target)

    if not target:
        return len(source)

    previous_row = list(range(len(target) + 1))

    for source_index, source_character in enumerate(source, start=1):
        current_row = [source_index]

        for target_index, target_character in enumerate(target, start=1):
            insertion_cost = current_row[target_index - 1] + 1
            deletion_cost = previous_row[target_index] + 1

            replacement_cost = previous_row[target_index - 1]
            if source_character != target_character:
                replacement_cost += 1

            current_row.append(
                min(
                    insertion_cost,
                    deletion_cost,
                    replacement_cost,
                )
            )

        previous_row = current_row

    return previous_row[-1]


def maximum_allowed_distance(word):
    """Kelime uzunluğuna göre kabul edilecek en büyük mesafeyi belirler."""
    length = len(normalize_for_comparison(word))

    if length <= 4:
        return 1
    if length <= 8:
        return 2
    return 3


def find_closest_word(ocr_word):
    """OCR kelimesine sözlükteki en yakın kelimeyi bulur."""
    normalized_ocr_word = normalize_for_comparison(ocr_word)

    best_candidate = ocr_word
    best_distance = float("inf")

    for candidate in DOMAIN_VOCABULARY:
        normalized_candidate = normalize_for_comparison(candidate)
        distance = levenshtein_distance(
            normalized_ocr_word,
            normalized_candidate,
        )

        if distance < best_distance:
            best_candidate = candidate
            best_distance = distance

    allowed_distance = maximum_allowed_distance(ocr_word)

    if best_distance <= allowed_distance:
        return best_candidate, best_distance

    return ocr_word, best_distance


def basic_clean_text(raw_text):
    """Kelime tahmininden önce temel sembol ve boşluk temizliği yapar."""
    cleaned_lines = []

    for raw_line in raw_text.splitlines():
        line = raw_line.strip()

        # Kelime sonunda yanlışlıkla ünlem olarak okunan Türkçe "ı"
        # karakterini bağlama göre düzelt.
        # Örnek: "calismas! yapilmaktadir" -> "calisması yapilmaktadir"
        line = re.sub(
            r"(?<=[a-zçğıöşü])!(?=\s+[A-Za-zÇĞİÖŞÜçğıöşü])",
            "ı",
            line,
        )

        line = INVALID_CHARACTER_PATTERN.sub("", line)
        line = re.sub(r"[ \t]+", " ", line)
        line = re.sub(r"\s+([.,:;!?%/)])", r"\1", line)
        line = line.strip(" -_")

        if line:
            cleaned_lines.append(line)

    return "\n".join(cleaned_lines)


def correct_line(line, correction_records):
    """Bir satırdaki kelimeleri tahmin eder ve noktalama düzenini korur."""
    tokens = TOKEN_PATTERN.findall(line)
    corrected_tokens = []

    for token in tokens:
        if WORD_PATTERN.fullmatch(token):
            corrected_word, distance = find_closest_word(token)

            if corrected_word != token:
                normalized_length = max(
                    len(normalize_for_comparison(token)),
                    len(normalize_for_comparison(corrected_word)),
                    1,
                )
                similarity = 1 - (distance / normalized_length)

                correction_records.append(
                    {
                        "ocr_word": token,
                        "corrected_word": corrected_word,
                        "distance": distance,
                        "similarity": round(similarity, 3),
                    }
                )

            corrected_tokens.append(corrected_word)
        else:
            corrected_tokens.append(token)

    corrected_line = " ".join(corrected_tokens)

    # Noktalama işaretlerinden önceki gereksiz boşlukları kaldır.
    corrected_line = re.sub(
        r"\s+([.,:;!?%/)])",
        r"\1",
        corrected_line,
    )

    # Açılan parantezden sonraki gereksiz boşluğu kaldır.
    corrected_line = re.sub(r"([(])\s+", r"\1", corrected_line)

    # Eğik çizginin iki tarafındaki gereksiz boşlukları kaldır.
    corrected_line = re.sub(r"\s*/\s*", "/", corrected_line)

    return corrected_line


def correct_text(cleaned_text):
    """Temizlenmiş OCR metnindeki bütün satırları düzeltir."""
    correction_records = []
    corrected_lines = []

    for line in cleaned_text.splitlines():
        corrected_lines.append(
            correct_line(line, correction_records)
        )

    return "\n".join(corrected_lines), correction_records


def align_text(text):
    """Metindeki satırları en uzun satıra göre ortalar."""
    lines = text.splitlines()

    if not lines:
        return ""

    maximum_width = max(len(line) for line in lines)
    return "\n".join(line.center(maximum_width) for line in lines)


def load_font(size, bold=False):
    """Türkçe karakter destekli bir Windows yazı tipi yükler."""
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


def create_comparison_image(raw_text, cleaned_text, corrected_text):
    """Ham, temizlenmiş ve düzeltilmiş metni üç panelde gösterir."""
    canvas_width = 2700
    canvas_height = 950
    margin = 45
    gap = 30
    header_height = 105
    panel_width = (canvas_width - 2 * margin - 2 * gap) // 3

    image = Image.new(
        "RGB",
        (canvas_width, canvas_height),
        (238, 242, 246),
    )
    draw = ImageDraw.Draw(image)

    title_font = load_font(34, bold=True)
    body_font = load_font(25)

    panel_definitions = [
        ("HAM OCR", raw_text, (190, 55, 55)),
        ("REGEX TEMİZLİĞİ", cleaned_text, (30, 90, 200)),
        ("LEVENSHTEIN DÜZELTME", corrected_text, (20, 150, 80)),
    ]

    for index, (title, content, color) in enumerate(panel_definitions):
        x1 = margin + index * (panel_width + gap)
        x2 = x1 + panel_width
        panel_bottom = canvas_height - margin

        draw.text(
            (x1 + 20, 30),
            title,
            font=title_font,
            fill=color,
        )

        draw.rounded_rectangle(
            (x1, header_height, x2, panel_bottom),
            radius=20,
            fill="white",
            outline=color,
            width=4,
        )

        draw.multiline_text(
            (x1 + 25, header_height + 35),
            content,
            font=body_font,
            fill=(35, 45, 55),
            spacing=17,
        )

    return image


def save_correction_report(correction_records, report_path):
    """Yapılan kelime düzeltmelerini CSV dosyasına kaydeder."""
    fieldnames = [
        "ocr_word",
        "corrected_word",
        "distance",
        "similarity",
    ]

    with report_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()
        writer.writerows(correction_records)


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
        lang=OCR_LANGUAGE,
        config=TESSERACT_CONFIG,
    ).strip()

    cleaned_text = basic_clean_text(raw_text)
    corrected_text, correction_records = correct_text(cleaned_text)
    aligned_text = align_text(corrected_text)

    raw_path = OUTPUT_DIR / "01_raw_ocr_text.txt"
    cleaned_path = OUTPUT_DIR / "02_cleaned_text.txt"
    corrected_path = OUTPUT_DIR / "03_corrected_text.txt"
    aligned_path = OUTPUT_DIR / "04_aligned_text.txt"
    report_path = OUTPUT_DIR / "05_correction_report.csv"
    comparison_path = OUTPUT_DIR / "06_postprocessing_comparison.png"

    raw_path.write_text(raw_text, encoding="utf-8")
    cleaned_path.write_text(cleaned_text, encoding="utf-8")
    corrected_path.write_text(corrected_text, encoding="utf-8")
    aligned_path.write_text(aligned_text, encoding="utf-8")

    save_correction_report(correction_records, report_path)

    comparison_image = create_comparison_image(
        raw_text,
        cleaned_text,
        corrected_text,
    )
    comparison_image.save(comparison_path)

    print("\n--- HAM OCR ÇIKTISI ---")
    print(raw_text)

    print("\n--- REGEX SONRASI ---")
    print(cleaned_text)

    print("\n--- LEVENSHTEIN DÜZELTME SONRASI ---")
    print(corrected_text)

    print("\n--- HİZALANMIŞ METİN ---")
    print(aligned_text)

    print("\n--- YAPILAN KELİME DÜZELTMELERİ ---")
    for record in correction_records:
        print(
            f"{record['ocr_word']:<16} -> "
            f"{record['corrected_word']:<16} | "
            f"Mesafe: {record['distance']} | "
            f"Benzerlik: {record['similarity']:.3f}"
        )

    print(f"\nToplam düzeltme sayısı: {len(correction_records)}")
    print(f"Ham metin: {raw_path}")
    print(f"Temizlenmiş metin: {cleaned_path}")
    print(f"Düzeltilmiş metin: {corrected_path}")
    print(f"Hizalanmış metin: {aligned_path}")
    print(f"Düzeltme raporu: {report_path}")
    print(f"Karşılaştırma görseli: {comparison_path}")


if __name__ == "__main__":
    main()