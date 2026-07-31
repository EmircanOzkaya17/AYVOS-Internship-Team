from __future__ import annotations

import json
import re
import shutil
from pathlib import Path

import camelot
import layoutparser as lp
import numpy as np
import pandas as pd
import pypdfium2 as pdfium
import tabula
from PIL import ImageDraw, ImageFont




PROJECT_ROOT = Path(__file__).resolve().parents[1]
PDF_PATH = (
    PROJECT_ROOT
    / "assets"
    / "documents"
    / "uav_flight_operations_report.pdf"
)
RESULT_DIR = PROJECT_ROOT / "results" / "pdf_table_tools_comparison"

CAMELOT_DIR = RESULT_DIR / "camelot"
TABULA_DIR = RESULT_DIR / "tabula"
LAYOUT_DIR = RESULT_DIR / "layoutparser"
COMPARISON_DIR = RESULT_DIR / "comparison"

TESSERACT_PATH = Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe")
RENDER_SCALE = 2.0


# ---------------------------------------------------------------------------
# 2. GEREKLİ PROGRAMLARI KONTROL ETME
# ---------------------------------------------------------------------------

def check_requirements() -> None:
    if not PDF_PATH.exists():
        raise FileNotFoundError(f"Kaynak PDF bulunamadı: {PDF_PATH}")

    if shutil.which("java") is None:
        raise RuntimeError(
            "Tabula-py için Java bulunamadı. Önce `java -version` komutunu "
            "kontrol et ve Java'yı PATH değişkenine ekle."
        )


# ---------------------------------------------------------------------------
# 3. CAMELOT İLE ÇİZGİLİ TABLOYU ÇIKARMA
# ---------------------------------------------------------------------------

def extract_with_camelot() -> tuple[pd.DataFrame, dict, tuple]:
    tables = camelot.read_pdf(
        str(PDF_PATH),
        pages="1",
        flavor="lattice",
    )

    if len(tables) == 0:
        raise RuntimeError("Camelot PDF içinde tablo bulamadı.")

    table = tables[0]
    dataframe = table.df.copy()
    parsing_report = table.parsing_report

    # Camelot sürümüne göre bbox veya _bbox adı kullanılabilir.
    table_bbox = getattr(table, "bbox", None)
    if table_bbox is None:
        table_bbox = getattr(table, "_bbox", None)

    # Kontrollü PDF şablonumuzdaki tablonun yedek koordinatları.
    if table_bbox is None:
        table_bbox = (45, 155, 795, 395)

    dataframe.to_csv(
        CAMELOT_DIR / "camelot_table.csv",
        index=False,
        header=False,
        encoding="utf-8-sig",
    )
    (CAMELOT_DIR / "camelot_parsing_report.json").write_text(
        json.dumps(parsing_report, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    return dataframe, parsing_report, tuple(table_bbox)


# ---------------------------------------------------------------------------
# 4. TABULA-PY İLE AYNI TABLOYU ÇIKARMA
# ---------------------------------------------------------------------------

def extract_with_tabula() -> pd.DataFrame:
    tables = tabula.read_pdf(
        str(PDF_PATH),
        pages=1,
        multiple_tables=True,
        lattice=True,
        guess=False,
        pandas_options={
            "header": None,
            "dtype": str,
        },
    )

    if not tables:
        raise RuntimeError("Tabula PDF içinde tablo bulamadı.")

    dataframe = tables[0].fillna("")
    dataframe.to_csv(
        TABULA_DIR / "tabula_table.csv",
        index=False,
        header=False,
        encoding="utf-8-sig",
    )
    return dataframe


# ---------------------------------------------------------------------------
# 5. PDF SAYFASINI LAYOUTPARSER İÇİN GÖRSELE DÖNÜŞTÜRME
# ---------------------------------------------------------------------------

def render_pdf_page():
    document = pdfium.PdfDocument(str(PDF_PATH))
    page = document[0]
    page_width, page_height = page.get_size()

    bitmap = page.render(scale=RENDER_SCALE)
    page_image = bitmap.to_pil().convert("RGB")
    page_image.save(LAYOUT_DIR / "page_1_render.png")

    return document, page_image, page_width, page_height


def pdf_bbox_to_image_bbox(
    pdf_bbox: tuple,
    page_width: float,
    page_height: float,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    pdf_x1, pdf_y1, pdf_x2, pdf_y2 = pdf_bbox
    scale_x = image_width / page_width
    scale_y = image_height / page_height

    image_x1 = pdf_x1 * scale_x
    image_y1 = (page_height - pdf_y2) * scale_y
    image_x2 = pdf_x2 * scale_x
    image_y2 = (page_height - pdf_y1) * scale_y

    return image_x1, image_y1, image_x2, image_y2


# ---------------------------------------------------------------------------
# 6. LAYOUTPARSER İLE OCR KELİME YERLEŞİMİNİ ÇIKARMA
# ---------------------------------------------------------------------------

def create_tesseract_agent():
    if TESSERACT_PATH.exists():
        return lp.TesseractAgent.with_tesseract_executable(
            str(TESSERACT_PATH),
            languages="tur",
        )
    return lp.TesseractAgent(languages="tur")


def extract_word_layout(page_image) -> lp.Layout:
    agent = create_tesseract_agent()
    image_array = np.array(page_image)

    response = agent.detect(
        image_array,
        return_response=True,
    )
    word_layout = agent.gather_data(
        response,
        lp.TesseractFeatureType.WORD,
    )

    # Boş OCR elemanlarını kaldırır.
    word_layout = lp.Layout(
        [
            block
            for block in word_layout
            if block.text and block.text.strip()
        ]
    )

    word_layout.to_dataframe().to_csv(
        LAYOUT_DIR / "layoutparser_words.csv",
        index=False,
        encoding="utf-8-sig",
    )

    word_visualization = lp.draw_box(
        page_image,
        word_layout,
        box_width=2,
    )
    word_visualization.save(LAYOUT_DIR / "layoutparser_word_boxes.png")

    return word_layout


# ---------------------------------------------------------------------------
# 7. LAYOUTPARSER İLE SAYFA BÖLGELERİNİ TANIMLAMA
# ---------------------------------------------------------------------------

def make_layout_block(
    pdf_bbox: tuple,
    block_type: str,
    block_id: int,
    page_width: float,
    page_height: float,
    image_width: int,
    image_height: int,
) -> lp.TextBlock:
    image_bbox = pdf_bbox_to_image_bbox(
        pdf_bbox,
        page_width,
        page_height,
        image_width,
        image_height,
    )
    return lp.TextBlock(
        lp.Rectangle(*image_bbox),
        type=block_type,
        id=block_id,
    )


def create_page_layout(
    page_image,
    page_width: float,
    page_height: float,
    camelot_table_bbox: tuple,
) -> lp.Layout:
    image_width, image_height = page_image.size

    # Tablo bölgesi Camelot'un bulduğu koordinatlardan gelir.
    # Diğer bölgeler kontrollü rapor şablonunun bölümleridir.
    page_layout = lp.Layout(
        [
            make_layout_block(
                (40, 525, 805, 565),
                "Title",
                1,
                page_width,
                page_height,
                image_width,
                image_height,
            ),
            make_layout_block(
                (40, 465, 805, 525),
                "Text",
                2,
                page_width,
                page_height,
                image_width,
                image_height,
            ),
            make_layout_block(
                camelot_table_bbox,
                "Table",
                3,
                page_width,
                page_height,
                image_width,
                image_height,
            ),
            make_layout_block(
                (40, 82, 805, 130),
                "Summary",
                4,
                page_width,
                page_height,
                image_width,
                image_height,
            ),
            make_layout_block(
                (40, 35, 805, 80),
                "Footer",
                5,
                page_width,
                page_height,
                image_width,
                image_height,
            ),
        ]
    )

    region_visualization = lp.draw_box(
        page_image,
        page_layout,
        box_width=5,
        box_alpha=0.08,
        color_map={
            "Title": "blue",
            "Text": "orange",
            "Table": "green",
            "Summary": "purple",
            "Footer": "red",
        },
    )

    # LayoutParser 0.3.x'in yeni Pillow sürümlerindeki etiket çizim
    # uyumsuzluğunu aşmak için bölge adlarını PIL ile ekleriz.
    draw = ImageDraw.Draw(region_visualization)
    font_path = Path(r"C:\Windows\Fonts\arialbd.ttf")
    font = (
        ImageFont.truetype(str(font_path), 22)
        if font_path.exists()
        else ImageFont.load_default()
    )
    for block in page_layout:
        x1, y1, _, _ = block.coordinates
        draw.text(
            (x1 + 8, y1 + 8),
            f"{block.id}: {block.type}",
            fill="black",
            font=font,
        )

    region_visualization.save(LAYOUT_DIR / "layoutparser_page_regions.png")

    layout_json = [block.to_dict() for block in page_layout]
    (LAYOUT_DIR / "layoutparser_page_regions.json").write_text(
        json.dumps(layout_json, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )

    return page_layout


def save_words_inside_table(
    word_layout: lp.Layout,
    page_layout: lp.Layout,
) -> None:
    table_block = next(
        block for block in page_layout if block.type == "Table"
    )
    table_words = word_layout.filter_by(table_block, center=True)
    table_words.to_dataframe().to_csv(
        LAYOUT_DIR / "layoutparser_table_words.csv",
        index=False,
        encoding="utf-8-sig",
    )


# ---------------------------------------------------------------------------
# 8. CAMELOT VE TABULA SONUÇLARINI KARŞILAŞTIRMA
# ---------------------------------------------------------------------------

def normalize_dataframe(dataframe: pd.DataFrame) -> pd.DataFrame:
    normalized = dataframe.fillna("").astype(str)
    return normalized.apply(
        lambda column: column.map(
            lambda value: re.sub(r"\s+", " ", value).strip()
        )
    )


def compare_results(
    camelot_dataframe: pd.DataFrame,
    tabula_dataframe: pd.DataFrame,
    camelot_report: dict,
) -> dict:
    camelot_normalized = normalize_dataframe(camelot_dataframe)
    tabula_normalized = normalize_dataframe(tabula_dataframe)

    same_shape = camelot_normalized.shape == tabula_normalized.shape
    same_values = (
        same_shape
        and camelot_normalized.equals(tabula_normalized)
    )

    with pd.ExcelWriter(
        COMPARISON_DIR / "camelot_tabula_comparison.xlsx",
        engine="openpyxl",
    ) as writer:
        camelot_normalized.to_excel(
            writer,
            sheet_name="Camelot",
            index=False,
            header=False,
        )
        tabula_normalized.to_excel(
            writer,
            sheet_name="Tabula",
            index=False,
            header=False,
        )

    comparison = {
        "camelot_shape": list(camelot_normalized.shape),
        "tabula_shape": list(tabula_normalized.shape),
        "same_shape": same_shape,
        "same_values": same_values,
        "camelot_parsing_report": camelot_report,
    }
    (COMPARISON_DIR / "comparison_summary.json").write_text(
        json.dumps(comparison, ensure_ascii=False, indent=4),
        encoding="utf-8",
    )
    return comparison


# ---------------------------------------------------------------------------
# 9. PROGRAM AKIŞI
# ---------------------------------------------------------------------------

def main() -> None:
    for directory in [
        RESULT_DIR,
        CAMELOT_DIR,
        TABULA_DIR,
        LAYOUT_DIR,
        COMPARISON_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    check_requirements()

    camelot_df, camelot_report, table_bbox = extract_with_camelot()
    tabula_df = extract_with_tabula()

    document, page_image, page_width, page_height = render_pdf_page()
    word_layout = extract_word_layout(page_image)
    page_layout = create_page_layout(
        page_image,
        page_width,
        page_height,
        table_bbox,
    )
    save_words_inside_table(word_layout, page_layout)
    document.close()

    comparison = compare_results(
        camelot_df,
        tabula_df,
        camelot_report,
    )

    print("\n--- CAMELOT SONUCU ---")
    print(camelot_df.to_string(index=False, header=False))
    print("Camelot raporu:", camelot_report)

    print("\n--- TABULA SONUCU ---")
    print(tabula_df.to_string(index=False, header=False))

    print("\n--- LAYOUTPARSER SONUCU ---")
    print(f"Algılanan OCR kelimesi: {len(word_layout)}")
    print(f"Tanımlanan sayfa bölgesi: {len(page_layout)}")

    print("\n--- KARŞILAŞTIRMA ---")
    print(f"Boyutlar aynı mı?: {comparison['same_shape']}")
    print(f"Değerler aynı mı?: {comparison['same_values']}")

    print("\nİşlem tamamlandı.")
    print(f"Camelot sonuçları:     {CAMELOT_DIR}")
    print(f"Tabula sonuçları:      {TABULA_DIR}")
    print(f"LayoutParser sonuçları:{LAYOUT_DIR}")
    print(f"Karşılaştırma:          {COMPARISON_DIR}")


if __name__ == "__main__":
    main()