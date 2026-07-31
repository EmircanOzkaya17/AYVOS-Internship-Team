from __future__ import annotations

import csv
import json
import re
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pytesseract


# ---------------------------------------------------------------------------
# 1. DOSYA YOLLARI VE GENEL AYARLAR
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT / "assets" / "images" / "uav_preflight_filled_form.png"
RESULT_DIR = PROJECT_ROOT / "results" / "ocr_form_automation"
REGION_DIR = RESULT_DIR / "regions"

JSON_PATH = RESULT_DIR / "digitized_form.json"
CSV_PATH = RESULT_DIR / "digitized_form.csv"
ANNOTATED_PATH = RESULT_DIR / "annotated_form.png"

TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
REFERENCE_SIZE = (1600, 1500)


# ---------------------------------------------------------------------------
# 2. FORM ŞABLONUNDAKİ ALANLAR
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TextField:
    label: str
    box: tuple[int, int, int, int]
    lang: str = "tur"
    whitelist: str | None = None


# Kutular (x1, y1, x2, y2) biçimindedir.
TEXT_FIELDS = {
    "form_no": TextField(
        "Form No",
        (1090, 245, 1495, 325),
        whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
    ),
    "operator": TextField("Operatör", (440, 355, 1495, 433)),
    "date": TextField(
        "Tarih",
        (440, 455, 850, 533),
        whitelist="0123456789.",
    ),
    "uav_code": TextField(
        "İHA Kodu",
        (1090, 455, 1495, 533),
        whitelist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-",
    ),
    "location": TextField("Konum", (440, 555, 1495, 633)),
    "mission": TextField("Görev", (440, 655, 1495, 733)),
    "wind": TextField(
        "Rüzgâr",
        (440, 755, 850, 833),
        whitelist="0123456789km/h",
    ),
    "battery": TextField(
        "Batarya",
        (1090, 755, 1495, 833),
        whitelist="0123456789%",
    ),
}

CHECKBOX_FIELDS = {
    "gps_connection": ("GPS Bağlantısı", (1190, 970, 1244, 1024)),
    "propeller_check": ("Pervane Kontrolü", (1190, 1050, 1244, 1104)),
    "camera_system": ("Kamera Sistemi", (1190, 1130, 1244, 1184)),
    "memory_card": ("Hafıza Kartı", (1190, 1210, 1244, 1264)),
    "spare_battery": ("Yedek Batarya", (1190, 1290, 1244, 1344)),
}


# ---------------------------------------------------------------------------
# 3. GÖRÜNTÜYÜ ŞABLON BOYUTUNA HAZIRLAMA
# ---------------------------------------------------------------------------

def configure_tesseract() -> None:
    if TESSERACT_PATH.exists():
        pytesseract.pytesseract.tesseract_cmd = str(TESSERACT_PATH)


def load_form() -> np.ndarray:
    image = cv2.imread(str(IMAGE_PATH))
    if image is None:
        raise FileNotFoundError(f"Form görseli açılamadı: {IMAGE_PATH}")

    # Alan koordinatlarının farklı çözünürlüklerde de aynı kalmasını sağlar.
    return cv2.resize(image, REFERENCE_SIZE, interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------------------
# 4. METİN KUTULARINI OCR İLE OKUMA
# ---------------------------------------------------------------------------

def preprocess_text_region(region: np.ndarray) -> np.ndarray:
    grayscale = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY)
    grayscale = cv2.resize(
        grayscale,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC,
    )
    return cv2.threshold(
        grayscale,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )[1]


def clean_field_text(text: str) -> str:
    text = text.replace("\n", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip(" |_-")


def read_text_field(
    image: np.ndarray,
    field_name: str,
    field: TextField,
) -> str:
    x1, y1, x2, y2 = field.box

    # Çerçevenin OCR'a karışmaması için kutunun içinden küçük pay bırakılır.
    region = image[y1 + 5 : y2 - 5, x1 + 8 : x2 - 8]
    processed = preprocess_text_region(region)

    config = "--oem 3 --psm 7"
    if field.whitelist:
        config += f" -c tessedit_char_whitelist={field.whitelist}"

    raw_text = pytesseract.image_to_string(
        processed,
        lang=field.lang,
        config=config,
    )
    value = clean_field_text(raw_text)

    cv2.imwrite(str(REGION_DIR / f"{field_name}.png"), processed)
    return value


# ---------------------------------------------------------------------------
# 5. KONTROL KUTULARININ İŞARETLİ OLUP OLMADIĞINI BULMA
# ---------------------------------------------------------------------------

def read_checkbox(
    image: np.ndarray,
    box: tuple[int, int, int, int],
) -> tuple[bool, float]:
    x1, y1, x2, y2 = box

    # Sadece kutunun içi incelenir; dış çerçeve hesaplamaya katılmaz.
    inner = image[y1 + 7 : y2 - 7, x1 + 7 : x2 - 7]
    grayscale = cv2.cvtColor(inner, cv2.COLOR_BGR2GRAY)

    # Yeşil tik işareti koyu piksel, beyaz zemin açık piksel olur.
    binary = cv2.threshold(
        grayscale,
        200,
        255,
        cv2.THRESH_BINARY_INV,
    )[1]

    dark_pixel_ratio = cv2.countNonZero(binary) / binary.size
    is_checked = dark_pixel_ratio > 0.03

    return is_checked, dark_pixel_ratio


# ---------------------------------------------------------------------------
# 6. FORMU YAPILANDIRILMIŞ DİJİTAL VERİYE DÖNÜŞTÜRME
# ---------------------------------------------------------------------------

def digitize_form(image: np.ndarray) -> dict:
    text_values = {}
    checkbox_values = {}
    checkbox_details = {}

    for field_name, field in TEXT_FIELDS.items():
        text_values[field_name] = read_text_field(image, field_name, field)

    for field_name, (label, box) in CHECKBOX_FIELDS.items():
        is_checked, ratio = read_checkbox(image, box)
        checkbox_values[field_name] = is_checked
        checkbox_details[field_name] = {
            "label": label,
            "checked": is_checked,
            "dark_pixel_ratio": round(ratio, 4),
        }

    required_checks = [
        checkbox_values["gps_connection"],
        checkbox_values["propeller_check"],
        checkbox_values["camera_system"],
        checkbox_values["memory_card"],
    ]

    return {
        "text_fields": text_values,
        "checklist": checkbox_values,
        "checkbox_analysis": checkbox_details,
        "flight_readiness": {
            "required_checks_complete": all(required_checks),
            "status": (
                "UÇUŞA HAZIR"
                if all(required_checks)
                else "EKSİK KONTROL VAR"
            ),
        },
    }


# ---------------------------------------------------------------------------
# 7. JSON, CSV VE İŞARETLENMİŞ FORM ÇIKTILARI
# ---------------------------------------------------------------------------

def save_json_and_csv(result: dict) -> None:
    JSON_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    with CSV_PATH.open("w", encoding="utf-8-sig", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["alan_türü", "alan", "değer"])

        for field_name, value in result["text_fields"].items():
            writer.writerow(["metin", field_name, value])

        for field_name, value in result["checklist"].items():
            writer.writerow(
                ["kontrol_kutusu", field_name, "İŞARETLİ" if value else "BOŞ"]
            )

        writer.writerow(
            ["sonuç", "flight_status", result["flight_readiness"]["status"]]
        )


def create_annotated_form(image: np.ndarray, result: dict) -> None:
    annotated = image.copy()

    for field_name, field in TEXT_FIELDS.items():
        x1, y1, x2, y2 = field.box
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (255, 120, 0), 3)
        cv2.putText(
            annotated,
            field_name,
            (x1, max(y1 - 8, 25)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 120, 0),
            2,
            cv2.LINE_AA,
        )

    for field_name, (_, box) in CHECKBOX_FIELDS.items():
        x1, y1, x2, y2 = box
        checked = result["checklist"][field_name]
        color = (0, 160, 0) if checked else (0, 0, 220)

        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 4)
        cv2.putText(
            annotated,
            "CHECKED" if checked else "EMPTY",
            (x2 + 15, y2 - 15),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            color,
            2,
            cv2.LINE_AA,
        )

    cv2.imwrite(str(ANNOTATED_PATH), annotated)


# ---------------------------------------------------------------------------
# 8. PROGRAM AKIŞI
# ---------------------------------------------------------------------------

def main() -> None:
    configure_tesseract()
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    REGION_DIR.mkdir(parents=True, exist_ok=True)

    form_image = load_form()
    result = digitize_form(form_image)

    save_json_and_csv(result)
    create_annotated_form(form_image, result)

    print("\n--- OCR İLE OKUNAN FORM ALANLARI ---")
    for field_name, field in TEXT_FIELDS.items():
        print(f"{field.label:20} | {result['text_fields'][field_name]}")

    print("\n--- KONTROL KUTULARI ---")
    for field_name, details in result["checkbox_analysis"].items():
        state = "İŞARETLİ" if details["checked"] else "BOŞ"
        print(
            f"{details['label']:20} | {state:9} | "
            f"Koyu piksel oranı: {details['dark_pixel_ratio']:.4f}"
        )

    print("\n--- OTOMATİK FORM KARARI ---")
    print(result["flight_readiness"]["status"])

    print("\nİşlem tamamlandı.")
    print(f"Dijital form (JSON): {JSON_PATH}")
    print(f"Dijital form (CSV):  {CSV_PATH}")
    print(f"İşaretlenmiş form:    {ANNOTATED_PATH}")
    print(f"Metin bölgeleri:      {REGION_DIR}")


if __name__ == "__main__":
    main()