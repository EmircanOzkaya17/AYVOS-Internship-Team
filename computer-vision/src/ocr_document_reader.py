# -*- coding: utf-8 -*-
"""
Görev 26 - OCR ile Belge Okuma Uygulaması

Save Mart fişini anlamlı bölgelere ayırır ve her bölgedeki metni
Tesseract OCR ile ayrı ayrı okur.
"""

from pathlib import Path

import cv2
import pytesseract


# Windows'taki Tesseract kurulum yolu
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# Proje yolları
PROJECT_ROOT = Path(__file__).resolve().parents[1]
IMAGE_PATH = PROJECT_ROOT / "assets" / "images" / "receipt_save_mart.jpg"
OUTPUT_DIR = PROJECT_ROOT / "results" / "ocr_document_reader"
REGIONS_DIR = OUTPUT_DIR / "regions"
TEXTS_DIR = OUTPUT_DIR / "texts"


# Koordinatlar piksel değil, görüntü genişliği/yüksekliği oranıdır.
# Biçim: (sol, üst, sağ, alt)
REGIONS = {
    "01_header": {
        "title": "Mağaza ve iletişim bilgileri",
        "coords": (0.05, 0.05, 0.95, 0.25),
        "psm": 6,
    },
    "02_transaction": {
        "title": "Kasiyer, tarih ve saat bilgileri",
        "coords": (0.05, 0.27, 0.95, 0.375),
        "psm": 6,
    },
    "03_items": {
        "title": "Ürün ve fiyat bilgileri",
        "coords": (0.05, 0.375, 0.95, 0.475),
        "psm": 6,
    },
    "04_payment": {
        "title": "Toplam ve ödeme bilgileri",
        "coords": (0.05, 0.475 , 0.95, 0.58),
        "psm": 6,
    },
    "05_transaction_codes": {
        "title": "Ürün sayısı ve işlem kodları",
        "coords": (0.05, 0.58, 0.95, 0.705),
        "psm": 6,
    },
    "06_footer": {
        "title": "Fiş alt bilgisi",
        "coords": (0.05, 0.705, 0.95, 0.86),
        "psm": 6,
    },
}

def ensure_output_directories():
    """Sonuç klasörlerini oluşturur."""
    REGIONS_DIR.mkdir(parents=True, exist_ok=True)
    TEXTS_DIR.mkdir(parents=True, exist_ok=True)


def crop_by_ratio(image, coords):
    """
    Oransal koordinatları piksel koordinatlarına çevirip bölgeyi kırpar.

    coords: (sol, üst, sağ, alt)
    """
    height, width = image.shape[:2]
    left, top, right, bottom = coords

    x1 = int(width * left)
    y1 = int(height * top)
    x2 = int(width * right)
    y2 = int(height * bottom)

    return image[y1:y2, x1:x2], (x1, y1, x2, y2)


def extract_text(image, psm=6):
    """Verilen görüntü bölgesinden İngilizce metin çıkarır."""
    config = f"--oem 3 --psm {psm}"
    text = pytesseract.image_to_string(
        image,
        lang="eng",
        config=config,
    )
    return text.strip()


def draw_region(image, pixel_coords, label, color):
    """Belge üzerinde seçilen bölgeyi dikdörtgen ve etiketle gösterir."""
    x1, y1, x2, y2 = pixel_coords

    cv2.rectangle(image, (x1, y1), (x2, y2), color, 3)
    cv2.putText(
        image,
        label,
        (x1 + 8, max(y1 + 30, 35)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        color,
        2,
        cv2.LINE_AA,
    )


def main():
    ensure_output_directories()

    original = cv2.imread(str(IMAGE_PATH))
    if original is None:
        raise FileNotFoundError(
            f"Görsel bulunamadı: {IMAGE_PATH}\n"
            "Dosya adının receipt_save_mart.jpg olduğundan emin ol."
        )

    # Küçük fiş yazılarını büyütmek için görseli iki katına çıkarıyoruz.
    resized = cv2.resize(
        original,
        None,
        fx=2,
        fy=2,
        interpolation=cv2.INTER_CUBIC,
    )

    # Önceki görevde en başarılı sonucu verdiği için gri görüntüyü kullanıyoruz.
    grayscale = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    annotated = resized.copy()

    colors = [
        (255, 0, 0),
        (0, 160, 0),
        (0, 0, 255),
        (255, 0, 255),
        (0, 140, 255),
    ]

    document_sections = []

    for index, (region_name, region_info) in enumerate(REGIONS.items()):
        region_image, pixel_coords = crop_by_ratio(
            grayscale,
            region_info["coords"],
        )

        region_text = extract_text(
            region_image,
            psm=region_info["psm"],
        )

        # Her bölgenin görselini ve OCR metnini ayrı kaydet.
        region_image_path = REGIONS_DIR / f"{region_name}.jpg"
        region_text_path = TEXTS_DIR / f"{region_name}.txt"

        cv2.imwrite(str(region_image_path), region_image)
        region_text_path.write_text(
            region_text if region_text else "Metin algılanamadı.",
            encoding="utf-8",
        )

        # Bölgeyi ana görüntü üzerinde göster.
        draw_region(
            annotated,
            pixel_coords,
            region_name,
            colors[index % len(colors)],
        )

        readable_text = region_text if region_text else "Metin algılanamadı."
        document_sections.append(
            f"{'=' * 60}\n"
            f"{region_info['title']} ({region_name})\n"
            f"{'=' * 60}\n"
            f"{readable_text}"
        )

        print(f"\n--- {region_info['title'].upper()} ---")
        print(readable_text)

    combined_text = "\n\n".join(document_sections)

    combined_text_path = OUTPUT_DIR / "receipt_regions_text.txt"
    annotated_path = OUTPUT_DIR / "detected_regions.jpg"
    grayscale_path = OUTPUT_DIR / "receipt_grayscale.jpg"

    combined_text_path.write_text(combined_text, encoding="utf-8")
    cv2.imwrite(str(annotated_path), annotated)
    cv2.imwrite(str(grayscale_path), grayscale)

    print("\nİşlem tamamlandı.")
    print(f"Bölgesel OCR sonucu: {combined_text_path}")
    print(f"İşaretlenmiş bölgeler: {annotated_path}")
    print(f"Bölge görselleri: {REGIONS_DIR}")
    print(f"Bölge metinleri: {TEXTS_DIR}")


if __name__ == "__main__":
    main()