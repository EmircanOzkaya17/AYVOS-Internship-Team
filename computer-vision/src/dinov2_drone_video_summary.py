import csv
import json
import math
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from sklearn.cluster import KMeans
from torchvision import transforms
from torchvision.transforms import InterpolationMode


PROJECT_ROOT = Path(__file__).resolve().parent.parent

VIDEO_PATH = (
    PROJECT_ROOT
    / "assets"
    / "videos"
    / "drone_lauterbrunnen.mp4"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "results"
    / "dinov2_drone_summary"
)

SAMPLED_FRAMES_DIR = OUTPUT_DIR / "sampled_frames"
EMBEDDINGS_PATH = OUTPUT_DIR / "embeddings.npy"
REPRESENTATIVE_FRAMES_DIR = OUTPUT_DIR / "representative_frames"
CLUSTER_CSV_PATH = OUTPUT_DIR / "frame_clusters.csv"
SUMMARY_GRID_PATH = OUTPUT_DIR / "summary_grid.jpg"
SUMMARY_VIDEO_PATH = OUTPUT_DIR / "summary_video.mp4"
SUMMARY_JSON_PATH = OUTPUT_DIR / "summary.json"

SAMPLE_INTERVAL_SEC = 1.0
SAVED_FRAME_WIDTH = 1280
MODEL_NAME = "dinov2_vits14"
BATCH_SIZE = 8
N_CLUSTERS = 5
KMEANS_RANDOM_STATE = 42
SUMMARY_GRID_COLUMNS = 3
SUMMARY_SCENE_DURATION_SEC = 2.0
SUMMARY_VIDEO_FPS = 25


def inspect_video(video_path: Path) -> dict:
    """Videonun temel bilgilerini okur."""

    if not video_path.exists():
        raise FileNotFoundError(
            f"Video bulunamadı:\n{video_path}"
        )

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Video OpenCV ile açılamadı: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    duration_sec = total_frames / fps if fps > 0 else 0

    cap.release()

    video_info = {
        "fps": fps,
        "total_frames": total_frames,
        "width": width,
        "height": height,
        "duration_sec": duration_sec,
    }

    print("\nVideo başarıyla açıldı.")
    print(f"Dosya             : {video_path.name}")
    print(f"Çözünürlük         : {width} x {height}")
    print(f"FPS                : {fps:.2f}")
    print(f"Toplam kare sayısı : {total_frames}")
    print(f"Video süresi       : {duration_sec:.2f} saniye")

    return video_info


def resize_frame(frame, target_width: int):
    """En-boy oranını koruyarak kareyi küçültür."""

    original_height, original_width = frame.shape[:2]

    if original_width <= target_width:
        return frame

    scale = target_width / original_width
    target_height = int(original_height * scale)

    return cv2.resize(
        frame,
        (target_width, target_height),
        interpolation=cv2.INTER_AREA,
    )


def format_timestamp(time_sec: float) -> str:
    """Saniye değerini dakika:saniye biçimine çevirir."""

    total_seconds = int(time_sec)
    minutes = total_seconds // 60
    seconds = total_seconds % 60

    return f"{minutes:02d}:{seconds:02d}"


def extract_frames(
    video_path: Path,
    output_dir: Path,
    sample_interval_sec: float,
    saved_frame_width: int,
) -> list[dict]:
    """Videodan belirli zaman aralıklarıyla kare çıkarır."""

    output_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration_sec = total_frames / fps if fps > 0 else 0

    sampled_frames = []
    sample_index = 0
    current_time_sec = 0.0

    print("\nKare çıkarma işlemi başladı...")

    while current_time_sec < duration_sec:
        cap.set(
            cv2.CAP_PROP_POS_MSEC,
            current_time_sec * 1000,
        )

        ret, frame = cap.read()

        if not ret or frame is None:
            print(
                f"Uyarı: {current_time_sec:.2f}. "
                "saniyedeki kare okunamadı."
            )
            current_time_sec += sample_interval_sec
            continue

        frame = resize_frame(frame, saved_frame_width)
        frame_number = int(round(current_time_sec * fps))

        frame_filename = (
            f"frame_{sample_index:04d}_"
            f"{int(current_time_sec):04d}s.jpg"
        )
        frame_path = output_dir / frame_filename

        save_success = cv2.imwrite(
            str(frame_path),
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )

        if not save_success:
            raise RuntimeError(
                f"Kare kaydedilemedi: {frame_path}"
            )

        sampled_frames.append(
            {
                "sample_index": sample_index,
                "frame_number": frame_number,
                "time_sec": round(current_time_sec, 2),
                "timestamp": format_timestamp(current_time_sec),
                "frame_path": frame_path,
            }
        )

        print(
            f"[{sample_index + 1:02d}] "
            f"Zaman: {format_timestamp(current_time_sec)} "
            f"→ {frame_filename}"
        )

        sample_index += 1
        current_time_sec += sample_interval_sec

    cap.release()

    print("\nKare çıkarma tamamlandı.")
    print(f"Çıkarılan kare sayısı: {len(sampled_frames)}")
    print(f"Kayıt klasörü: {output_dir}")

    return sampled_frames


def select_device() -> torch.device:
    """GPU kullanılabiliyorsa CUDA'yı, değilse CPU'yu seçer."""

    if torch.cuda.is_available():
        device = torch.device("cuda")
    else:
        device = torch.device("cpu")

    print(f"\nKullanılan cihaz: {device}")

    if device.type == "cuda":
        print(
            "GPU modeli      : "
            f"{torch.cuda.get_device_name(0)}"
        )
    else:
        print("GPU bulunamadı. İşlem CPU ile yapılacak.")

    return device


def load_dinov2(
    model_name: str,
    device: torch.device,
):
    """Önceden eğitilmiş DINOv2 modelini yükler."""

    print("\nDINOv2 modeli yükleniyor...")
    print(f"Model: {model_name}")

    try:
        model = torch.hub.load(
            "facebookresearch/dinov2",
            model_name,
            pretrained=True,
            trust_repo=True,
        )
    except Exception as error:
        raise RuntimeError(
            "DINOv2 modeli yüklenemedi. İnternet bağlantısını "
            "ve PyTorch kurulumunu kontrol et."
        ) from error

    model = model.to(device)
    model.eval()

    print("DINOv2 modeli başarıyla yüklendi.")

    return model


def create_dinov2_transform():
    """Görüntüleri DINOv2 giriş biçimine dönüştürür."""

    return transforms.Compose(
        [
            transforms.Resize(
                256,
                interpolation=InterpolationMode.BICUBIC,
            ),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )


def load_image_tensor(
    image_path: Path,
    transform,
) -> torch.Tensor:
    """Bir görüntüyü açar ve modele uygun tensöre çevirir."""

    try:
        with Image.open(image_path) as image:
            image = image.convert("RGB")
            image_tensor = transform(image)
    except Exception as error:
        raise RuntimeError(
            f"Görüntü okunamadı: {image_path}"
        ) from error

    return image_tensor


def extract_embeddings(
    sampled_frames: list[dict],
    model,
    transform,
    device: torch.device,
    batch_size: int,
    embeddings_path: Path,
) -> np.ndarray:
    """Örnek karelerden DINOv2 embedding'leri çıkarır."""

    if not sampled_frames:
        raise ValueError(
            "Embedding üretmek için örnek kare bulunamadı."
        )

    all_embeddings = []
    total_images = len(sampled_frames)

    print("\nEmbedding çıkarma işlemi başladı.")
    print(f"Toplam görüntü : {total_images}")
    print(f"Batch size     : {batch_size}")

    with torch.inference_mode():
        for batch_start in range(0, total_images, batch_size):
            batch_end = min(
                batch_start + batch_size,
                total_images,
            )

            batch_records = sampled_frames[batch_start:batch_end]
            batch_tensors = []

            for record in batch_records:
                image_tensor = load_image_tensor(
                    record["frame_path"],
                    transform,
                )
                batch_tensors.append(image_tensor)

            image_batch = torch.stack(batch_tensors).to(device)

            # Modelin çıktısı her kareyi temsil eden özellik vektörüdür.
            batch_embeddings = model(image_batch)

            # Kosinüs benzerliği ve kümeleme için L2 normalizasyonu.
            batch_embeddings = F.normalize(
                batch_embeddings,
                p=2,
                dim=1,
            )

            batch_embeddings = (
                batch_embeddings
                .cpu()
                .numpy()
                .astype(np.float32)
            )

            all_embeddings.append(batch_embeddings)

            print(
                f"İşlenen kareler: "
                f"{batch_start + 1:02d}-"
                f"{batch_end:02d} / "
                f"{total_images}"
            )

    embeddings = np.concatenate(all_embeddings, axis=0)

    if embeddings.shape[0] != total_images:
        raise RuntimeError(
            "Kare sayısı ile embedding sayısı uyuşmuyor."
        )

    if not np.isfinite(embeddings).all():
        raise RuntimeError(
            "Embedding değerlerinde NaN veya sonsuz değer bulundu."
        )

    embeddings_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(embeddings_path, embeddings)

    embedding_norms = np.linalg.norm(embeddings, axis=1)

    print("\nEmbedding çıkarma tamamlandı.")
    print(f"Embedding boyutu : {embeddings.shape}")
    print(f"Ortalama L2 norm : {embedding_norms.mean():.4f}")
    print(f"Kayıt konumu     : {embeddings_path}")

    return embeddings


def load_cached_embeddings(
    embeddings_path: Path,
    expected_frame_count: int,
) -> np.ndarray | None:
    """Daha önce üretilmiş geçerli embedding dosyasını yükler."""

    if not embeddings_path.exists():
        return None

    try:
        embeddings = np.load(embeddings_path)
    except Exception:
        print(
            "\nMevcut embeddings.npy okunamadı. "
            "Embedding'ler yeniden üretilecek."
        )
        return None

    is_valid = (
        embeddings.ndim == 2
        and embeddings.shape[0] == expected_frame_count
        and np.isfinite(embeddings).all()
    )

    if not is_valid:
        print(
            "\nMevcut embedding dosyası karelerle uyuşmuyor. "
            "Embedding'ler yeniden üretilecek."
        )
        return None

    print("\nMevcut embedding dosyası kullanılıyor.")
    print(f"Embedding boyutu : {embeddings.shape}")
    print(f"Dosya            : {embeddings_path}")

    return embeddings.astype(np.float32)


def cluster_embeddings(
    embeddings: np.ndarray,
    n_clusters: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Embedding'leri K-Means ile benzer sahne gruplarına ayırır."""

    if n_clusters < 2:
        raise ValueError("Küme sayısı en az 2 olmalıdır.")

    if n_clusters > len(embeddings):
        raise ValueError(
            "Küme sayısı, görüntü sayısından fazla olamaz."
        )

    print("\nK-Means kümeleme işlemi başladı.")
    print(f"Küme sayısı : {n_clusters}")

    kmeans = KMeans(
        n_clusters=n_clusters,
        random_state=random_state,
        n_init=10,
    )

    cluster_labels = kmeans.fit_predict(embeddings)
    cluster_centers = kmeans.cluster_centers_

    distances_to_center = np.linalg.norm(
        embeddings - cluster_centers[cluster_labels],
        axis=1,
    )

    print("K-Means kümeleme tamamlandı.")

    for cluster_id in range(n_clusters):
        cluster_size = int(
            np.sum(cluster_labels == cluster_id)
        )
        print(
            f"Küme {cluster_id}: "
            f"{cluster_size} kare"
        )

    return (
        cluster_labels,
        cluster_centers,
        distances_to_center,
    )


def select_representative_frames(
    sampled_frames: list[dict],
    cluster_labels: np.ndarray,
    distances_to_center: np.ndarray,
    n_clusters: int,
    output_dir: Path,
) -> list[dict]:
    """Her kümenin merkezine en yakın kareyi temsilci seçer."""

    output_dir.mkdir(parents=True, exist_ok=True)

    for index, record in enumerate(sampled_frames):
        record["cluster_id"] = int(cluster_labels[index])
        record["distance_to_center"] = float(
            distances_to_center[index]
        )
        record["is_representative"] = False

    representatives = []

    print("\nTemsilci kareler seçiliyor...")

    for cluster_id in range(n_clusters):
        cluster_indices = np.where(
            cluster_labels == cluster_id
        )[0]

        representative_index = cluster_indices[
            np.argmin(
                distances_to_center[cluster_indices]
            )
        ]

        representative = sampled_frames[
            int(representative_index)
        ]
        representative["is_representative"] = True

        representative_filename = (
            f"representative_cluster_{cluster_id}_"
            f"{int(representative['time_sec']):04d}s.jpg"
        )
        representative_path = (
            output_dir / representative_filename
        )

        shutil.copy2(
            representative["frame_path"],
            representative_path,
        )

        representative_info = {
            "cluster_id": cluster_id,
            "sample_index": representative["sample_index"],
            "frame_number": representative["frame_number"],
            "time_sec": representative["time_sec"],
            "timestamp": representative["timestamp"],
            "source_frame_path": representative["frame_path"],
            "representative_path": representative_path,
            "distance_to_center": representative[
                "distance_to_center"
            ],
        }

        representatives.append(representative_info)

        print(
            f"Küme {cluster_id} temsilcisi: "
            f"{representative['timestamp']} "
            f"→ {representative_filename}"
        )

    return representatives


def save_cluster_csv(
    sampled_frames: list[dict],
    csv_path: Path,
) -> None:
    """Karelerin küme bilgilerini CSV dosyasına kaydeder."""

    csv_path.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "sample_index",
        "frame_number",
        "time_sec",
        "timestamp",
        "frame_path",
        "cluster_id",
        "is_representative",
        "distance_to_center",
    ]

    with csv_path.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csv_file:
        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames,
        )
        writer.writeheader()

        for record in sampled_frames:
            writer.writerow(
                {
                    "sample_index": record["sample_index"],
                    "frame_number": record["frame_number"],
                    "time_sec": record["time_sec"],
                    "timestamp": record["timestamp"],
                    "frame_path": str(record["frame_path"]),
                    "cluster_id": record["cluster_id"],
                    "is_representative": record[
                        "is_representative"
                    ],
                    "distance_to_center": round(
                        record["distance_to_center"],
                        6,
                    ),
                }
            )

    print(f"\nKüme bilgileri kaydedildi: {csv_path}")


def fit_image_to_canvas(
    image: np.ndarray,
    target_width: int,
    target_height: int,
    background_color: tuple[int, int, int] = (20, 24, 32),
) -> np.ndarray:
    """Görüntüyü oranını bozmadan hedef tuvale yerleştirir."""

    image_height, image_width = image.shape[:2]

    scale = min(
        target_width / image_width,
        target_height / image_height,
    )

    resized_width = max(1, int(image_width * scale))
    resized_height = max(1, int(image_height * scale))

    resized = cv2.resize(
        image,
        (resized_width, resized_height),
        interpolation=cv2.INTER_AREA,
    )

    canvas = np.full(
        (target_height, target_width, 3),
        background_color,
        dtype=np.uint8,
    )

    x_offset = (target_width - resized_width) // 2
    y_offset = (target_height - resized_height) // 2

    canvas[
        y_offset:y_offset + resized_height,
        x_offset:x_offset + resized_width,
    ] = resized

    return canvas


def create_summary_grid(
    representatives: list[dict],
    output_path: Path,
    columns: int,
) -> None:
    """Temsilci karelerden zaman sıralı bir özet görsel üretir."""

    if not representatives:
        raise ValueError(
            "Özet görsel için temsilci kare bulunamadı."
        )

    ordered_representatives = sorted(
        representatives,
        key=lambda item: item["time_sec"],
    )

    columns = max(1, columns)
    rows = math.ceil(
        len(ordered_representatives) / columns
    )

    cell_width = 480
    image_height = 270
    label_height = 52
    title_height = 70
    cell_height = image_height + label_height

    grid_width = columns * cell_width
    grid_height = title_height + rows * cell_height

    grid = np.full(
        (grid_height, grid_width, 3),
        (20, 24, 32),
        dtype=np.uint8,
    )

    title = "DINOv2 Drone Video Summary"
    cv2.putText(
        grid,
        title,
        (28, 45),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.1,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )

    for scene_number, representative in enumerate(
        ordered_representatives,
        start=1,
    ):
        image = cv2.imread(
            str(representative["representative_path"])
        )

        if image is None:
            raise RuntimeError(
                "Temsilci kare okunamadı: "
                f"{representative['representative_path']}"
            )

        image = fit_image_to_canvas(
            image,
            target_width=cell_width,
            target_height=image_height,
        )

        position = scene_number - 1
        row = position // columns
        column = position % columns

        x_start = column * cell_width
        y_start = title_height + row * cell_height

        grid[
            y_start:y_start + image_height,
            x_start:x_start + cell_width,
        ] = image

        label_y_start = y_start + image_height

        cv2.rectangle(
            grid,
            (x_start, label_y_start),
            (
                x_start + cell_width,
                label_y_start + label_height,
            ),
            (34, 41, 54),
            thickness=-1,
        )

        label = (
            f"Scene {scene_number} | "
            f"Cluster {representative['cluster_id']} | "
            f"{representative['timestamp']}"
        )

        cv2.putText(
            grid,
            label,
            (x_start + 14, label_y_start + 34),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    save_success = cv2.imwrite(
        str(output_path),
        grid,
        [cv2.IMWRITE_JPEG_QUALITY, 95],
    )

    if not save_success:
        raise RuntimeError(
            f"Özet görsel kaydedilemedi: {output_path}"
        )

    print(f"\nÖzet görsel oluşturuldu: {output_path}")


def create_summary_video(
    representatives: list[dict],
    output_path: Path,
    scene_duration_sec: float,
    fps: int,
) -> None:
    """Temsilci karelerden zaman sıralı kısa bir MP4 üretir."""

    if not representatives:
        raise ValueError(
            "Özet video için temsilci kare bulunamadı."
        )

    if scene_duration_sec <= 0:
        raise ValueError(
            "Sahne süresi sıfırdan büyük olmalıdır."
        )

    ordered_representatives = sorted(
        representatives,
        key=lambda item: item["time_sec"],
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    frame_width = 1280
    frame_height = 720
    codec = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(output_path),
        codec,
        fps,
        (frame_width, frame_height),
    )

    if not writer.isOpened():
        raise RuntimeError(
            f"Özet video yazıcısı açılamadı: {output_path}"
        )

    frames_per_scene = max(
        1,
        int(round(scene_duration_sec * fps)),
    )

    try:
        for scene_number, representative in enumerate(
            ordered_representatives,
            start=1,
        ):
            image = cv2.imread(
                str(representative["representative_path"])
            )

            if image is None:
                raise RuntimeError(
                    "Temsilci kare okunamadı: "
                    f"{representative['representative_path']}"
                )

            video_frame = fit_image_to_canvas(
                image,
                target_width=frame_width,
                target_height=frame_height,
            )

            overlay = video_frame.copy()

            cv2.rectangle(
                overlay,
                (0, frame_height - 105),
                (frame_width, frame_height),
                (8, 12, 20),
                thickness=-1,
            )

            video_frame = cv2.addWeighted(
                overlay,
                0.78,
                video_frame,
                0.22,
                0,
            )

            title = (
                f"Scene {scene_number} / "
                f"{len(ordered_representatives)}"
            )
            details = (
                f"Cluster {representative['cluster_id']} | "
                f"Source time {representative['timestamp']}"
            )

            cv2.putText(
                video_frame,
                title,
                (34, frame_height - 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

            cv2.putText(
                video_frame,
                details,
                (34, frame_height - 22),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.72,
                (215, 225, 240),
                2,
                cv2.LINE_AA,
            )

            for _ in range(frames_per_scene):
                writer.write(video_frame)

    finally:
        writer.release()

    total_duration = (
        len(ordered_representatives)
        * frames_per_scene
        / fps
    )

    print(f"Özet video oluşturuldu: {output_path}")
    print(
        f"Özet video süresi: "
        f"{total_duration:.2f} saniye"
    )


def save_summary_json(
    video_path: Path,
    video_info: dict,
    sampled_frames: list[dict],
    representatives: list[dict],
    output_path: Path,
) -> None:
    """Proje ayarlarını ve temsilci sahneleri JSON'a kaydeder."""

    ordered_representatives = sorted(
        representatives,
        key=lambda item: item["time_sec"],
    )

    cluster_counts = {
        str(cluster_id): sum(
            record["cluster_id"] == cluster_id
            for record in sampled_frames
        )
        for cluster_id in range(N_CLUSTERS)
    }

    summary_data = {
        "video": {
            "file_name": video_path.name,
            "width": video_info["width"],
            "height": video_info["height"],
            "fps": round(video_info["fps"], 4),
            "total_frames": video_info["total_frames"],
            "duration_sec": round(
                video_info["duration_sec"],
                2,
            ),
        },
        "processing": {
            "model": MODEL_NAME,
            "sample_interval_sec": SAMPLE_INTERVAL_SEC,
            "sampled_frame_count": len(sampled_frames),
            "embedding_dimension": 384,
            "cluster_count": N_CLUSTERS,
            "kmeans_random_state": KMEANS_RANDOM_STATE,
            "cluster_frame_counts": cluster_counts,
        },
        "representative_scenes": [
            {
                "scene_number": scene_number,
                "cluster_id": representative["cluster_id"],
                "time_sec": representative["time_sec"],
                "timestamp": representative["timestamp"],
                "frame_number": representative["frame_number"],
                "distance_to_center": round(
                    representative["distance_to_center"],
                    6,
                ),
                "file_name": representative[
                    "representative_path"
                ].name,
            }
            for scene_number, representative in enumerate(
                ordered_representatives,
                start=1,
            )
        ],
        "outputs": {
            "summary_grid": SUMMARY_GRID_PATH.name,
            "summary_video": SUMMARY_VIDEO_PATH.name,
            "frame_clusters_csv": CLUSTER_CSV_PATH.name,
            "embeddings": EMBEDDINGS_PATH.name,
        },
    }

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as json_file:
        json.dump(
            summary_data,
            json_file,
            ensure_ascii=False,
            indent=2,
        )

    print(f"JSON özeti oluşturuldu: {output_path}")


def main():
    video_info = inspect_video(VIDEO_PATH)

    sampled_frames = extract_frames(
        video_path=VIDEO_PATH,
        output_dir=SAMPLED_FRAMES_DIR,
        sample_interval_sec=SAMPLE_INTERVAL_SEC,
        saved_frame_width=SAVED_FRAME_WIDTH,
    )

    print("\nKare çıkarma özeti")
    print("-" * 40)
    print(
        f"Video süresi      : "
        f"{video_info['duration_sec']:.2f} saniye"
    )
    print(
        f"Örnekleme aralığı : "
        f"{SAMPLE_INTERVAL_SEC:.1f} saniye"
    )
    print(f"Kaydedilen kare   : {len(sampled_frames)}")

    if sampled_frames:
        print(
            f"İlk kare          : "
            f"{sampled_frames[0]['timestamp']}"
        )
        print(
            f"Son kare          : "
            f"{sampled_frames[-1]['timestamp']}"
        )

    embeddings = load_cached_embeddings(
        embeddings_path=EMBEDDINGS_PATH,
        expected_frame_count=len(sampled_frames),
    )

    if embeddings is None:
        device = select_device()
        model = load_dinov2(
            model_name=MODEL_NAME,
            device=device,
        )
        transform = create_dinov2_transform()

        embeddings = extract_embeddings(
            sampled_frames=sampled_frames,
            model=model,
            transform=transform,
            device=device,
            batch_size=BATCH_SIZE,
            embeddings_path=EMBEDDINGS_PATH,
        )

    (
        cluster_labels,
        _,
        distances_to_center,
    ) = cluster_embeddings(
        embeddings=embeddings,
        n_clusters=N_CLUSTERS,
        random_state=KMEANS_RANDOM_STATE,
    )

    representatives = select_representative_frames(
        sampled_frames=sampled_frames,
        cluster_labels=cluster_labels,
        distances_to_center=distances_to_center,
        n_clusters=N_CLUSTERS,
        output_dir=REPRESENTATIVE_FRAMES_DIR,
    )

    save_cluster_csv(
        sampled_frames=sampled_frames,
        csv_path=CLUSTER_CSV_PATH,
    )

    create_summary_grid(
        representatives=representatives,
        output_path=SUMMARY_GRID_PATH,
        columns=SUMMARY_GRID_COLUMNS,
    )

    create_summary_video(
        representatives=representatives,
        output_path=SUMMARY_VIDEO_PATH,
        scene_duration_sec=SUMMARY_SCENE_DURATION_SEC,
        fps=SUMMARY_VIDEO_FPS,
    )

    save_summary_json(
        video_path=VIDEO_PATH,
        video_info=video_info,
        sampled_frames=sampled_frames,
        representatives=representatives,
        output_path=SUMMARY_JSON_PATH,
    )

    print("\nSahne gruplama aşaması başarıyla tamamlandı.")
    print(
        f"{embeddings.shape[0]} kare için "
        f"{N_CLUSTERS} sahne grubu oluşturuldu."
    )
    print(
        f"{len(representatives)} temsilci kare seçildi."
    )
    print(
        f"Temsilci klasörü: "
        f"{REPRESENTATIVE_FRAMES_DIR}"
    )
    print(f"Özet görsel      : {SUMMARY_GRID_PATH}")
    print(f"Özet video       : {SUMMARY_VIDEO_PATH}")
    print(f"JSON özeti       : {SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    main()