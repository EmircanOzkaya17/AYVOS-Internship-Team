"""

    python src/person_counting_tracking.py --mode density
    python src/person_counting_tracking.py --mode unique
    python src/person_counting_tracking.py --mode line
    python src/person_counting_tracking.py --mode all


"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_VIDEO_DIR = PROJECT_ROOT / "assets" / "videos"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "person_counting_tracking"
SUPPORTED_VIDEO_EXTENSIONS = {
    ".mp4",
    ".avi",
    ".mov",
    ".mkv",
    ".webm",
    ".m4v",
    ".mpeg",
    ".mpg",
    ".wmv",
}

# Kullanıcının istediği yazı ayarları.
# OpenCV BGR kullandığı için kırmızı = (0, 0, 255).
TEXT_COLOR = (0, 0, 255)
TEXT_FONT = cv2.FONT_HERSHEY_PLAIN
TEXT_SCALE = 10.0
TEXT_THICKNESS = 10
TEXT_X = 35
TEXT_TOP = 35
TEXT_LINE_GAP = 55
BACKGROUND_COLOR = (0, 0, 0)
BACKGROUND_ALPHA = 0.45


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "YOLO ile kare bazlı kişi sayımı, kalabalık yoğunluğu, benzersiz "
            "takip kimliği ve çizgi geçiş sayımı yapar."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=None,
        help=(
            "Girdi videosu. Verilmezse assets/videos klasöründeki ilk video "
            "otomatik seçilir."
        ),
    )
    parser.add_argument(
        "--mode",
        choices=("density", "unique", "line", "all"),
        default="all",
        help=(
            "density: anlık kişi + doluluk + yoğunluk, "
            "unique: benzersiz takip ID, line: çizgi geçişi, all: tümü."
        ),
    )
    parser.add_argument(
        "--model",
        default="yolov8n.pt",
        help="YOLO model ağırlığı. Varsayılan: yolov8n.pt",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Çıktı klasörü.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.40,
        help="Minimum güven eşiği. Varsayılan: 0.40",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="YOLO giriş boyutu. Varsayılan: 640",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Çalışma aygıtı: cpu, 0, 1 vb. Boş bırakılırsa otomatik seçilir.",
    )
    parser.add_argument(
        "--tracker",
        default="bytetrack.yaml",
        help="Takip yapılandırması. Varsayılan: bytetrack.yaml",
    )
    parser.add_argument(
        "--line-ratio",
        type=float,
        default=0.60,
        help="Yatay sayım çizgisinin görüntü yüksekliğine oranı.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="İşlenen videoyu pencerede gösterir. Çıkmak için q tuşuna basın.",
    )
    return parser.parse_args()


def resolve_project_path(path: Path) -> Path:
    """Göreli yolları proje köküne göre çözer."""
    return path if path.is_absolute() else PROJECT_ROOT / path


def find_first_video(video_dir: Path) -> Path:
    """assets/videos içindeki ilk desteklenen videoyu bulur."""
    if not video_dir.exists():
        raise FileNotFoundError(f"Video klasörü bulunamadı: {video_dir}")

    videos = sorted(
        path
        for path in video_dir.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_VIDEO_EXTENSIONS
    )

    if not videos:
        raise FileNotFoundError(
            "assets/videos klasöründe desteklenen video bulunamadı. "
            "Videoyu bu klasöre koyun veya --source ile yol verin."
        )

    return videos[0]


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf değeri 0 ile 1 arasında olmalıdır.")
    if args.imgsz <= 0:
        raise ValueError("--imgsz pozitif olmalıdır.")
    if not 0.0 < args.line_ratio < 1.0:
        raise ValueError("--line-ratio değeri 0 ile 1 arasında olmalıdır.")


def load_yolo_model(model_name: str) -> Any:
    """Ultralytics YOLO modelini yükler."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics kurulu değil. Sanal ortam açıkken şu komutu çalıştırın:\n"
            "pip install ultralytics"
        ) from exc

    model_path = Path(model_name)
    if not model_path.is_absolute():
        local_model = PROJECT_ROOT / model_path
        if local_model.exists():
            model_name = str(local_model)

    print(f"[BİLGİ] Model yükleniyor: {model_name}")
    return YOLO(model_name)


def open_video(source_path: Path) -> tuple[cv2.VideoCapture, int, int, float]:
    """Videoyu açar ve temel bilgileri döndürür."""
    cap = cv2.VideoCapture(str(source_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Video açılamadı: {source_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Video çözünürlüğü okunamadı.")

    if fps <= 0:
        fps = 25.0

    return cap, width, height, fps


def create_writer(
    output_path: Path,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    """MP4 video yazıcısı oluşturur."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"VideoWriter oluşturulamadı: {output_path}")
    return writer


def model_kwargs(
    confidence: float,
    image_size: int,
    device: str | None,
) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "classes": [0],
        "conf": confidence,
        "imgsz": image_size,
        "verbose": False,
    }
    if device:
        kwargs["device"] = device
    return kwargs


def draw_large_red_text(
    frame: np.ndarray,
    lines: Iterable[str],
) -> np.ndarray:
    """Bilgi satırlarını kırmızı, font ölçeği 10 olacak şekilde yazar."""
    lines = list(lines)
    if not lines:
        return frame

    measurements: list[tuple[int, int, int]] = []
    max_width = 0
    total_height = 0

    for text in lines:
        (text_width, text_height), baseline = cv2.getTextSize(
            text,
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_THICKNESS,
        )
        measurements.append((text_width, text_height, baseline))
        max_width = max(max_width, text_width)
        total_height += text_height + baseline

    total_height += TEXT_LINE_GAP * (len(lines) - 1)

    # Yazıların daha rahat okunması için yarı saydam siyah arka plan.
    overlay = frame.copy()
    x1 = max(0, TEXT_X - 20)
    y1 = max(0, TEXT_TOP - 20)
    x2 = min(frame.shape[1] - 1, TEXT_X + max_width + 30)
    y2 = min(frame.shape[0] - 1, TEXT_TOP + total_height + 25)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), BACKGROUND_COLOR, -1)
    cv2.addWeighted(
        overlay,
        BACKGROUND_ALPHA,
        frame,
        1.0 - BACKGROUND_ALPHA,
        0,
        frame,
    )

    current_y = TEXT_TOP
    for text, (_, text_height, baseline) in zip(lines, measurements):
        current_y += text_height
        cv2.putText(
            frame,
            text,
            (TEXT_X, current_y),
            TEXT_FONT,
            TEXT_SCALE,
            TEXT_COLOR,
            TEXT_THICKNESS,
            cv2.LINE_AA,
        )
        current_y += baseline + TEXT_LINE_GAP

    return frame


def calculate_occupancy(
    boxes_xyxy: np.ndarray,
    width: int,
    height: int,
) -> float:
    """İnsan kutularının görüntüde kapladığı birleşik alan yüzdesini hesaplar."""
    occupancy_mask = np.zeros((height, width), dtype=np.uint8)

    for box in boxes_xyxy:
        x1, y1, x2, y2 = box.astype(int)
        x1 = max(0, min(x1, width - 1))
        x2 = max(0, min(x2, width - 1))
        y1 = max(0, min(y1, height - 1))
        y2 = max(0, min(y2, height - 1))

        if x2 <= x1 or y2 <= y1:
            continue

        cv2.rectangle(occupancy_mask, (x1, y1), (x2, y2), 1, -1)

    return float(occupancy_mask.mean() * 100.0)


def density_label(occupancy_ratio: float) -> str:
    """Örnek eşiklerle yoğunluk seviyesini belirler."""
    if occupancy_ratio < 10.0:
        return "Dusuk"
    if occupancy_ratio < 25.0:
        return "Orta"
    return "Yuksek"


def process_density(
    model: Any,
    source_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    """Anlık kişi sayısı, bbox doluluk oranı ve yoğunluk seviyesi üretir."""
    cap, width, height, fps = open_video(source_path)
    output_path = output_dir / f"{source_path.stem}_density.mp4"
    writer = create_writer(output_path, fps, width, height)

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            results = model.predict(
                source=frame,
                **model_kwargs(args.conf, args.imgsz, args.device),
            )
            result = results[0]
            annotated_frame = result.plot()

            person_count = 0 if result.boxes is None else len(result.boxes)
            boxes = (
                np.empty((0, 4), dtype=np.float32)
                if result.boxes is None
                else result.boxes.xyxy.cpu().numpy()
            )
            occupancy_ratio = calculate_occupancy(boxes, width, height)
            level = density_label(occupancy_ratio)

            draw_large_red_text(
                annotated_frame,
                [
                    f"Kisi Sayisi: {person_count}",
                    f"Alan Doluluk: %{occupancy_ratio:.1f}",
                    f"Yogunluk: {level}",
                ],
            )

            writer.write(annotated_frame)

            if args.show:
                cv2.imshow("YOLO - Kisi Sayisi ve Yogunluk", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f"[KAYIT] Yoğunluk videosu: {output_path}")
    return output_path


def process_unique_ids(
    model: Any,
    source_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    """Takip ID'lerini kullanarak video boyunca görülen benzersiz ID'leri sayar."""
    cap, width, height, fps = open_video(source_path)
    output_path = output_dir / f"{source_path.stem}_unique_ids.mp4"
    writer = create_writer(output_path, fps, width, height)
    seen_ids: set[int] = set()

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            results = model.track(
                source=frame,
                persist=True,
                tracker=args.tracker,
                **model_kwargs(args.conf, args.imgsz, args.device),
            )
            result = results[0]
            annotated_frame = result.plot()

            current_ids: list[int] = []
            if result.boxes is not None and result.boxes.id is not None:
                current_ids = result.boxes.id.int().cpu().tolist()
                seen_ids.update(current_ids)

            current_person_count = 0 if result.boxes is None else len(result.boxes)

            draw_large_red_text(
                annotated_frame,
                [
                    f"Anlik Kisi: {current_person_count}",
                    f"Benzersiz ID: {len(seen_ids)}",
                ],
            )

            writer.write(annotated_frame)

            if args.show:
                cv2.imshow("YOLO - Benzersiz Kisi Sayimi", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f"[SONUÇ] Benzersiz takip ID sayısı: {len(seen_ids)}")
    print(f"[KAYIT] Benzersiz ID videosu: {output_path}")
    return output_path


def process_line_crossing(
    model: Any,
    source_path: Path,
    output_dir: Path,
    args: argparse.Namespace,
) -> Path:
    """Yukarıdan aşağıya yatay çizgiyi geçen benzersiz ID'leri sayar."""
    cap, width, height, fps = open_video(source_path)
    output_path = output_dir / f"{source_path.stem}_line_crossing.mp4"
    writer = create_writer(output_path, fps, width, height)

    line_y = int(height * args.line_ratio)
    previous_center_y: dict[int, int] = {}
    counted_ids: set[int] = set()
    crossing_count = 0

    try:
        while True:
            success, frame = cap.read()
            if not success:
                break

            results = model.track(
                source=frame,
                persist=True,
                tracker=args.tracker,
                **model_kwargs(args.conf, args.imgsz, args.device),
            )
            result = results[0]
            annotated_frame = result.plot()

            cv2.line(
                annotated_frame,
                (0, line_y),
                (width, line_y),
                TEXT_COLOR,
                10,
            )

            if (
                result.boxes is not None
                and result.boxes.id is not None
                and len(result.boxes) > 0
            ):
                track_ids = result.boxes.id.int().cpu().tolist()
                boxes = result.boxes.xyxy.cpu().numpy().astype(int)

                for box, track_id in zip(boxes, track_ids):
                    x1, y1, x2, y2 = box
                    center_x = int((x1 + x2) / 2)
                    center_y = int((y1 + y2) / 2)

                    cv2.circle(
                        annotated_frame,
                        (center_x, center_y),
                        12,
                        TEXT_COLOR,
                        -1,
                    )

                    old_y = previous_center_y.get(track_id)
                    crossed_downward = (
                        old_y is not None
                        and old_y < line_y
                        and center_y >= line_y
                    )

                    if crossed_downward and track_id not in counted_ids:
                        crossing_count += 1
                        counted_ids.add(track_id)

                    previous_center_y[track_id] = center_y

            draw_large_red_text(
                annotated_frame,
                [f"Cizgiyi Gecen: {crossing_count}"],
            )

            writer.write(annotated_frame)

            if args.show:
                cv2.imshow("YOLO - Cizgi Gecis Sayimi", annotated_frame)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        writer.release()
        if args.show:
            cv2.destroyAllWindows()

    print(f"[SONUÇ] Çizgiyi geçen benzersiz kişi: {crossing_count}")
    print(f"[KAYIT] Çizgi geçiş videosu: {output_path}")
    return output_path


def main() -> int:
    args = parse_args()
    validate_args(args)

    if args.source is None:
        source_path = find_first_video(DEFAULT_VIDEO_DIR)
    else:
        source_path = resolve_project_path(args.source)

    if not source_path.exists():
        raise FileNotFoundError(f"Video bulunamadı: {source_path}")
    if source_path.suffix.lower() not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(f"Desteklenmeyen video uzantısı: {source_path.suffix}")

    output_dir = resolve_project_path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"[BİLGİ] Kullanılan video: {source_path}")
    print(
        "[BİLGİ] Bilgi yazıları: kırmızı, OpenCV font ölçeği 10, "
        "kalınlık 10."
    )

    selected_modes = (
        ("density", "unique", "line")
        if args.mode == "all"
        else (args.mode,)
    )

    for mode in selected_modes:
        # Her modda takip durumunun sıfırdan başlaması için model yeniden yüklenir.
        model = load_yolo_model(args.model)

        if mode == "density":
            process_density(model, source_path, output_dir, args)
        elif mode == "unique":
            process_unique_ids(model, source_path, output_dir, args)
        elif mode == "line":
            process_line_crossing(model, source_path, output_dir, args)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
