"""

    python src/yolo_person_detection.py --source assets/images/person.jpg

    python src/yolo_person_detection.py --source assets/videos/person_video.mp4


"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

import cv2


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = PROJECT_ROOT / "assets" / "images" / "person.jpg"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "yolo_person_detection"

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Hazır eğitilmiş YOLO modeliyle görüntü veya videoda yalnızca "
            "insan tespiti yapar."
        )
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=DEFAULT_SOURCE,
        help=(
            "Girdi görüntüsü veya videosu. Varsayılan: "
            "assets/images/person.jpg"
        ),
    )
    parser.add_argument(
        "--model",
        type=str,
        default="yolov8n.pt",
        help=(
            "YOLO ağırlık dosyası veya model adı. İlk kullanımda ağırlık "
            "internetten otomatik indirilebilir."
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Sonuçların kaydedileceği klasör.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.50,
        help="Minimum güven eşiği. Varsayılan: 0.50",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Model giriş boyutu. Varsayılan: 640",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Çalışma aygıtı: cpu, 0, 1 vb. Boş bırakılırsa otomatik seçilir.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Sonucu OpenCV penceresinde gösterir. Videoda çıkmak için q tuşuna basın.",
    )
    return parser.parse_args()


def resolve_project_path(path: Path) -> Path:
    """Göreli dosya yollarını proje kök klasörüne göre çözer."""
    return path if path.is_absolute() else PROJECT_ROOT / path


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.conf <= 1.0:
        raise ValueError("--conf değeri 0 ile 1 arasında olmalıdır.")

    if args.imgsz <= 0:
        raise ValueError("--imgsz pozitif bir tam sayı olmalıdır.")


def load_yolo_model(model_name: str) -> Any:
    """Ultralytics YOLO modelini yükler."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "Ultralytics kurulu değil. Proje kökünde şu komutu çalıştırın:\n"
            "pip install -r requirements.txt"
        ) from exc

    model_path = Path(model_name)
    if not model_path.is_absolute():
        project_model_path = PROJECT_ROOT / model_path
        if project_model_path.exists():
            model_name = str(project_model_path)

    print(f"[BİLGİ] Model yükleniyor: {model_name}")
    return YOLO(model_name)


def predict_people(
    model: Any,
    frame: Any,
    confidence: float,
    image_size: int,
    device: str | None,
) -> Any:
    """Tek karede yalnızca person sınıfını tespit eder."""
    predict_kwargs: dict[str, Any] = {
        "source": frame,
        "classes": [0],
        "conf": confidence,
        "imgsz": image_size,
        "verbose": False,
    }

    if device:
        predict_kwargs["device"] = device

    results = model.predict(**predict_kwargs)
    if not results:
        raise RuntimeError("Model herhangi bir Results nesnesi döndürmedi.")

    return results[0]


def save_image(path: Path, image: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Görüntü kaydedilemedi: {path}")


def write_image_detections_csv(path: Path, result: Any) -> None:
    """Görüntüdeki bounding box bilgilerini CSV dosyasına yazar."""
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(
            ["detection_id", "class_id", "class_name", "confidence", "x1", "y1", "x2", "y2"]
        )

        if result.boxes is None:
            return

        for detection_id, box in enumerate(result.boxes, start=1):
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
            confidence = float(box.conf[0].cpu())
            class_id = int(box.cls[0].cpu())

            writer.writerow(
                [
                    detection_id,
                    class_id,
                    "person",
                    f"{confidence:.6f}",
                    f"{x1:.2f}",
                    f"{y1:.2f}",
                    f"{x2:.2f}",
                    f"{y2:.2f}",
                ]
            )


def print_detections(result: Any) -> None:
    """Bounding box ve güven bilgilerini terminale yazar."""
    person_count = 0 if result.boxes is None else len(result.boxes)
    print(f"[SONUÇ] Tespit edilen insan sayısı: {person_count}")

    if result.boxes is None or len(result.boxes) == 0:
        return

    for detection_id, box in enumerate(result.boxes, start=1):
        x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
        confidence = float(box.conf[0].cpu())
        print(
            f"  {detection_id}. kişi | "
            f"bbox=({x1:.1f}, {y1:.1f}, {x2:.1f}, {y2:.1f}) | "
            f"güven={confidence:.3f}"
        )


def process_image(
    model: Any,
    source_path: Path,
    output_dir: Path,
    confidence: float,
    image_size: int,
    device: str | None,
    show: bool,
) -> None:
    """Tek görüntüde insan tespiti yapar ve çıktıları kaydeder."""
    image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Görüntü OpenCV ile okunamadı: {source_path}")

    result = predict_people(model, image, confidence, image_size, device)
    annotated_image = result.plot()

    output_image = output_dir / f"{source_path.stem}_person_detection.jpg"
    output_csv = output_dir / f"{source_path.stem}_detections.csv"

    save_image(output_image, annotated_image)
    write_image_detections_csv(output_csv, result)
    print_detections(result)

    print(f"[KAYIT] İşaretlenmiş görüntü: {output_image}")
    print(f"[KAYIT] Tespit bilgileri: {output_csv}")

    if show:
        cv2.imshow("YOLO - Person Detection", annotated_image)
        print("[BİLGİ] Pencereyi kapatmak için herhangi bir tuşa basın.")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def create_video_writer(
    output_path: Path,
    fps: float,
    width: int,
    height: int,
) -> cv2.VideoWriter:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    if not writer.isOpened():
        raise OSError(f"VideoWriter oluşturulamadı: {output_path}")

    return writer


def process_video(
    model: Any,
    source_path: Path,
    output_dir: Path,
    confidence: float,
    image_size: int,
    device: str | None,
    show: bool,
) -> None:
    """Videoyu kare kare işler, insan kutularını ve anlık kişi sayısını çizer."""
    capture = cv2.VideoCapture(str(source_path))
    if not capture.isOpened():
        raise ValueError(f"Video açılamadı: {source_path}")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if width <= 0 or height <= 0:
        capture.release()
        raise ValueError("Videonun genişlik veya yükseklik bilgisi alınamadı.")

    if fps <= 0:
        fps = 25.0
        print("[UYARI] FPS okunamadı; 25 FPS kullanılacak.")

    output_video = output_dir / f"{source_path.stem}_person_detection.mp4"
    output_csv = output_dir / f"{source_path.stem}_frame_counts.csv"
    output_summary = output_dir / f"{source_path.stem}_summary.txt"
    writer = create_video_writer(output_video, fps, width, height)

    frame_index = 0
    person_counts: list[int] = []

    try:
        with output_csv.open("w", newline="", encoding="utf-8-sig") as csv_file:
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["frame", "time_seconds", "person_count"])

            while True:
                success, frame = capture.read()
                if not success:
                    break

                result = predict_people(model, frame, confidence, image_size, device)
                person_count = 0 if result.boxes is None else len(result.boxes)
                person_counts.append(person_count)

                annotated_frame = result.plot()
                cv2.putText(
                    annotated_frame,
                    f"Person Count: {person_count}",
                    (20, 45),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

                writer.write(annotated_frame)
                csv_writer.writerow(
                    [frame_index, f"{frame_index / fps:.3f}", person_count]
                )

                frame_index += 1

                if frame_index % 30 == 0:
                    if total_frames > 0:
                        print(f"[İLERLEME] {frame_index}/{total_frames} kare işlendi.")
                    else:
                        print(f"[İLERLEME] {frame_index} kare işlendi.")

                if show:
                    cv2.imshow("YOLO - Video Person Detection", annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        print("[BİLGİ] Kullanıcı q tuşuyla işlemi durdurdu.")
                        break
    finally:
        capture.release()
        writer.release()
        if show:
            cv2.destroyAllWindows()

    average_count = (
        sum(person_counts) / len(person_counts) if person_counts else 0.0
    )
    maximum_count = max(person_counts, default=0)

    output_summary.write_text(
        "\n".join(
            [
                f"Kaynak video: {source_path}",
                f"İşlenen kare sayısı: {frame_index}",
                f"FPS: {fps:.3f}",
                f"Ortalama anlık kişi sayısı: {average_count:.3f}",
                f"Maksimum anlık kişi sayısı: {maximum_count}",
                "Not: Bu sonuç tracking yapmaz; aynı kişi her karede yeniden tespit edilir.",
            ]
        ),
        encoding="utf-8",
    )

    print(f"[SONUÇ] İşlenen kare sayısı: {frame_index}")
    print(f"[SONUÇ] Ortalama anlık kişi sayısı: {average_count:.2f}")
    print(f"[SONUÇ] Maksimum anlık kişi sayısı: {maximum_count}")
    print(f"[KAYIT] İşaretlenmiş video: {output_video}")
    print(f"[KAYIT] Kare sayımları: {output_csv}")
    print(f"[KAYIT] Çalışma özeti: {output_summary}")


def is_image_file(source_path: Path) -> bool:
    """Uzantı standart olmasa bile OpenCV okuyabiliyorsa görüntü kabul eder."""
    image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
    return image is not None


def main() -> int:
    args = parse_args()

    try:
        validate_args(args)
        source_path = resolve_project_path(args.source).resolve()
        output_dir = resolve_project_path(args.output).resolve()

        if not source_path.exists():
            raise FileNotFoundError(
                f"Girdi dosyası bulunamadı: {source_path}\n"
                "Görseli assets/images veya videoyu assets/videos klasörüne "
                "koyduğunuzdan emin olun."
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        model = load_yolo_model(args.model)

        if is_image_file(source_path):
            print(f"[BİLGİ] Görüntü işleniyor: {source_path}")
            process_image(
                model,
                source_path,
                output_dir,
                args.conf,
                args.imgsz,
                args.device,
                args.show,
            )
        else:
            print(f"[BİLGİ] Video işleniyor: {source_path}")
            process_video(
                model,
                source_path,
                output_dir,
                args.conf,
                args.imgsz,
                args.device,
                args.show,
            )

        return 0

    except (FileNotFoundError, ValueError, RuntimeError, OSError) as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\n[İPTAL] İşlem kullanıcı tarafından durduruldu.", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
