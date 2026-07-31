from pathlib import Path
import csv

import cv2
import numpy as np
import pytesseract


# --------------------------------------------------
# Dosya yolları
# --------------------------------------------------

TESSERACT_PATH = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

PROJECT_ROOT = Path(__file__).resolve().parents[1]

IMAGE_PATH = (
    PROJECT_ROOT
    / "assets"
    / "images"
    / "receipt_save_mart.jpg"
)

RESULTS_DIR = PROJECT_ROOT / "results" / "ocr_preprocessing"
OCR_TEXT_DIR = RESULTS_DIR / "ocr_texts"

COMPARISON_PATH = RESULTS_DIR / "preprocessing_comparison.jpg"
REPORT_PATH = RESULTS_DIR / "ocr_comparison.csv"


def save_image(path, image):
    """OpenCV görüntüsünü belirtilen konuma kaydeder."""

    success = cv2.imwrite(str(path), image)

    if not success:
        raise RuntimeError(f"Görüntü kaydedilemedi: {path}")


def extract_text(image):
    """Görüntüden Tesseract ile İngilizce metin çıkarır."""

    # OpenCV renkli görüntüleri BGR biçiminde tutar.
    # Pytesseract için RGB biçimine dönüştürülür.
    if len(image.shape) == 3:
        ocr_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        ocr_image = image

    text = pytesseract.image_to_string(
        ocr_image,
        lang="eng",
        config="--oem 3 --psm 6"
    )

    return text.strip()


def create_comparison_grid(images):
    """İşlenen görüntüleri tek bir karşılaştırma görselinde toplar."""

    cell_width = 300
    cell_height = 500
    label_height = 40

    cells = []

    for label, image in images.items():
        if len(image.shape) == 2:
            display_image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        else:
            display_image = image.copy()

        available_height = cell_height - label_height

        scale = min(
            cell_width / display_image.shape[1],
            available_height / display_image.shape[0]
        )

        resized_width = int(display_image.shape[1] * scale)
        resized_height = int(display_image.shape[0] * scale)

        resized = cv2.resize(
            display_image,
            (resized_width, resized_height),
            interpolation=cv2.INTER_AREA
        )

        cell = np.full(
            (cell_height, cell_width, 3),
            255,
            dtype=np.uint8
        )

        x_offset = (cell_width - resized_width) // 2
        y_offset = label_height

        cell[
            y_offset:y_offset + resized_height,
            x_offset:x_offset + resized_width
        ] = resized

        cv2.putText(
            cell,
            label,
            (10, 27),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (20, 20, 20),
            1,
            cv2.LINE_AA
        )

        cells.append(cell)

    # Dört sütunlu karşılaştırma tablosu
    column_count = 4
    row_count = int(np.ceil(len(cells) / column_count))

    while len(cells) < row_count * column_count:
        cells.append(
            np.full(
                (cell_height, cell_width, 3),
                255,
                dtype=np.uint8
            )
        )

    rows = []

    for row_index in range(row_count):
        start = row_index * column_count
        end = start + column_count

        row = cv2.hconcat(cells[start:end])
        rows.append(row)

    return cv2.vconcat(rows)


def main():
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_PATH

    if not IMAGE_PATH.exists():
        raise FileNotFoundError(
            f"Fiş görseli bulunamadı: {IMAGE_PATH}\n"
            "Dosya adını ve klasörünü kontrol edin."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    OCR_TEXT_DIR.mkdir(parents=True, exist_ok=True)

    # --------------------------------------------------
    # Görüntüyü yükleme
    # --------------------------------------------------

    original = cv2.imread(str(IMAGE_PATH))

    if original is None:
        raise ValueError(
            f"Görüntü OpenCV tarafından okunamadı: {IMAGE_PATH}"
        )

    # Küçük fiş yazılarını daha belirgin hâle getirmek için
    # görüntüyü iki kat büyütür.
    resized = cv2.resize(
        original,
        None,
        fx=2.0,
        fy=2.0,
        interpolation=cv2.INTER_CUBIC
    )

    # --------------------------------------------------
    # 1. Gri tonlama
    # --------------------------------------------------

    grayscale = cv2.cvtColor(
        resized,
        cv2.COLOR_BGR2GRAY
    )

    # --------------------------------------------------
    # 2. Gaussian Blur
    # --------------------------------------------------

    gaussian_blur = cv2.GaussianBlur(
        grayscale,
        (3, 3),
        0
    )

    # --------------------------------------------------
    # 3. Otsu eşikleme
    # --------------------------------------------------

    _, otsu_threshold = cv2.threshold(
        gaussian_blur,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    # --------------------------------------------------
    # 4. Adaptive Threshold
    # --------------------------------------------------

    adaptive_threshold = cv2.adaptiveThreshold(
        grayscale,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15
    )

    # --------------------------------------------------
    # 5. Erode ve Dilate
    # --------------------------------------------------

    kernel = np.ones(
        (2, 2),
        dtype=np.uint8
    )

    eroded = cv2.erode(
        otsu_threshold,
        kernel,
        iterations=1
    )

    dilated = cv2.dilate(
        otsu_threshold,
        kernel,
        iterations=1
    )

    # --------------------------------------------------
    # Görüntüleri sözlükte toplama
    # --------------------------------------------------

    images = {
        "01_original": original,
        "02_resized": resized,
        "03_grayscale": grayscale,
        "04_gaussian_blur": gaussian_blur,
        "05_otsu_threshold": otsu_threshold,
        "06_adaptive_threshold": adaptive_threshold,
        "07_eroded": eroded,
        "08_dilated": dilated
    }

    # --------------------------------------------------
    # Görüntüleri ve OCR çıktılarını kaydetme
    # --------------------------------------------------

    report_rows = []

    for name, image in images.items():
        image_path = RESULTS_DIR / f"{name}.jpg"
        text_path = OCR_TEXT_DIR / f"{name}.txt"

        save_image(image_path, image)

        extracted_text = extract_text(image)

        text_path.write_text(
            extracted_text,
            encoding="utf-8"
        )

        non_empty_lines = [
            line
            for line in extracted_text.splitlines()
            if line.strip()
        ]

        report_rows.append({
            "variant": name,
            "character_count": len(extracted_text),
            "non_empty_line_count": len(non_empty_lines)
        })

        print(
            f"{name:<24} | "
            f"Karakter: {len(extracted_text):<5} | "
            f"Satır: {len(non_empty_lines)}"
        )

    # --------------------------------------------------
    # Karşılaştırma görseli
    # --------------------------------------------------

    comparison_grid = create_comparison_grid(images)
    save_image(COMPARISON_PATH, comparison_grid)

    # --------------------------------------------------
    # Karşılaştırma raporu
    # --------------------------------------------------

    with REPORT_PATH.open(
        "w",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=[
                "variant",
                "character_count",
                "non_empty_line_count"
            ]
        )

        writer.writeheader()
        writer.writerows(report_rows)

    print("\nÖn işleme tamamlandı.")
    print(f"Görseller: {RESULTS_DIR}")
    print(f"OCR metinleri: {OCR_TEXT_DIR}")
    print(f"Karşılaştırma görseli: {COMPARISON_PATH}")
    print(f"Karşılaştırma raporu: {REPORT_PATH}")


if __name__ == "__main__":
    main()