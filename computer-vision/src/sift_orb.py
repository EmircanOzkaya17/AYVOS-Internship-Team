"""

    python src/sift_orb.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_IMAGE = PROJECT_ROOT / "assets" / "images" / "01_orijinal_goruntu.png"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "results" / "sift_orb"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="SIFT ve ORB ile keypoint, eşleştirme ve homography uygulaması."
    )
    parser.add_argument(
        "--image",
        type=Path,
        default=DEFAULT_IMAGE,
        help="Girdi görüntüsünün yolu.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Sonuçların kaydedileceği klasör.",
    )
    parser.add_argument(
        "--sift-features",
        type=int,
        default=1000,
        help="SIFT için tutulacak azami keypoint sayısı.",
    )
    parser.add_argument(
        "--orb-features",
        type=int,
        default=1000,
        help="ORB için tutulacak azami keypoint sayısı.",
    )
    parser.add_argument(
        "--ratio",
        type=float,
        default=0.75,
        help="SIFT Lowe ratio test eşiği.",
    )
    parser.add_argument(
        "--max-matches",
        type=int,
        default=100,
        help="Görselleştirilecek en fazla eşleşme sayısı.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Kaydedilen sonuçları ayrıca ekranda gösterir.",
    )
    return parser.parse_args()


def resolve_path(path: Path) -> Path:
    """Göreli yolları proje köküne göre çözer."""
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_image(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Görüntüyü BGR ve gri tonlamalı biçimde yükler."""
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)

    if image is None:
        raise FileNotFoundError(
            f"Görüntü okunamadı: {path}\n"
            "Dosya yolunu ve uzantısını kontrol edin."
        )

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    return image, gray


def create_perspective_version(
    image: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Görüntünün perspektifi değiştirilmiş bir kopyasını oluşturur."""
    height, width = image.shape[:2]

    source_points = np.float32(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ]
    )

    destination_points = np.float32(
        [
            [width * 0.10, height * 0.08],
            [width * 0.90, height * 0.02],
            [width * 0.95, height * 0.90],
            [width * 0.05, height * 0.97],
        ]
    )

    transformation_matrix = cv2.getPerspectiveTransform(
        source_points,
        destination_points,
    )

    transformed = cv2.warpPerspective(
        image,
        transformation_matrix,
        (width, height),
    )

    return transformed, transformation_matrix


def save_image(path: Path, image: np.ndarray) -> None:
    """Görüntüyü diske kaydeder ve başarısızlıkta hata üretir."""
    path.parent.mkdir(parents=True, exist_ok=True)
    success = cv2.imwrite(str(path), image)

    if not success:
        raise OSError(f"Görüntü kaydedilemedi: {path}")


def create_side_by_side(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    """İki görüntüyü yan yana birleştirir."""
    if first.shape[0] != second.shape[0]:
        target_height = min(first.shape[0], second.shape[0])
        first = cv2.resize(
            first,
            (int(first.shape[1] * target_height / first.shape[0]), target_height),
        )
        second = cv2.resize(
            second,
            (int(second.shape[1] * target_height / second.shape[0]), target_height),
        )

    gap = np.full((first.shape[0], 20, 3), 255, dtype=np.uint8)
    return np.hstack([first, gap, second])


def ratio_test(knn_matches: list[list[cv2.DMatch]], ratio: float) -> list[cv2.DMatch]:
    """Lowe ratio testi ile belirsiz eşleşmeleri eler."""
    good_matches: list[cv2.DMatch] = []

    for pair in knn_matches:
        if len(pair) < 2:
            continue

        best_match, second_best_match = pair
        if best_match.distance < ratio * second_best_match.distance:
            good_matches.append(best_match)

    return good_matches


def run_sift(
    gray1: np.ndarray,
    gray2: np.ndarray,
    color1: np.ndarray,
    color2: np.ndarray,
    output_dir: Path,
    nfeatures: int,
    ratio: float,
    max_matches: int,
) -> dict[str, object]:
    """SIFT keypoint tespiti, descriptor çıkarımı ve eşleştirme."""
    if not hasattr(cv2, "SIFT_create"):
        raise RuntimeError(
            "Bu OpenCV kurulumunda SIFT bulunamadı. "
            "'pip install --upgrade opencv-python' komutunu deneyin."
        )

    sift = cv2.SIFT_create(nfeatures=nfeatures)

    keypoints1, descriptors1 = sift.detectAndCompute(gray1, None)
    keypoints2, descriptors2 = sift.detectAndCompute(gray2, None)

    if descriptors1 is None or descriptors2 is None:
        raise RuntimeError(
            "SIFT descriptor üretemedi. Daha fazla doku ve köşe içeren bir görüntü kullanın."
        )

    keypoints_image1 = cv2.drawKeypoints(
        color1,
        keypoints1,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    keypoints_image2 = cv2.drawKeypoints(
        color2,
        keypoints2,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )

    save_image(output_dir / "sift_keypoints_original.png", keypoints_image1)
    save_image(output_dir / "sift_keypoints_transformed.png", keypoints_image2)

    matcher = cv2.BFMatcher(cv2.NORM_L2)
    knn_matches = matcher.knnMatch(descriptors1, descriptors2, k=2)
    good_matches = ratio_test(knn_matches, ratio)

    matches_image = cv2.drawMatches(
        color1,
        keypoints1,
        color2,
        keypoints2,
        good_matches[:max_matches],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    save_image(output_dir / "sift_matches.png", matches_image)

    return {
        "keypoints1": keypoints1,
        "keypoints2": keypoints2,
        "descriptors1": descriptors1,
        "descriptors2": descriptors2,
        "all_matches_count": len(knn_matches),
        "good_matches": good_matches,
        "matches_image": matches_image,
    }


def run_orb(
    gray1: np.ndarray,
    gray2: np.ndarray,
    color1: np.ndarray,
    color2: np.ndarray,
    output_dir: Path,
    nfeatures: int,
    max_matches: int,
) -> dict[str, object]:
    """ORB keypoint tespiti, binary descriptor çıkarımı ve eşleştirme."""
    orb = cv2.ORB_create(nfeatures=nfeatures)

    keypoints1, descriptors1 = orb.detectAndCompute(gray1, None)
    keypoints2, descriptors2 = orb.detectAndCompute(gray2, None)

    if descriptors1 is None or descriptors2 is None:
        raise RuntimeError(
            "ORB descriptor üretemedi. Daha fazla doku ve köşe içeren bir görüntü kullanın."
        )

    keypoints_image1 = cv2.drawKeypoints(
        color1,
        keypoints1,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )
    keypoints_image2 = cv2.drawKeypoints(
        color2,
        keypoints2,
        None,
        flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS,
    )

    save_image(output_dir / "orb_keypoints_original.png", keypoints_image1)
    save_image(output_dir / "orb_keypoints_transformed.png", keypoints_image2)

    # ORB binary descriptor ürettiği için Hamming mesafesi kullanılır.
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(descriptors1, descriptors2)
    matches = sorted(matches, key=lambda match: match.distance)

    matches_image = cv2.drawMatches(
        color1,
        keypoints1,
        color2,
        keypoints2,
        matches[:max_matches],
        None,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    save_image(output_dir / "orb_matches.png", matches_image)

    return {
        "keypoints1": keypoints1,
        "keypoints2": keypoints2,
        "descriptors1": descriptors1,
        "descriptors2": descriptors2,
        "matches": matches,
        "matches_image": matches_image,
    }


def calculate_homography(
    color1: np.ndarray,
    color2: np.ndarray,
    keypoints1: list[cv2.KeyPoint],
    keypoints2: list[cv2.KeyPoint],
    good_matches: list[cv2.DMatch],
    output_dir: Path,
    max_matches: int,
) -> tuple[np.ndarray | None, int]:
    """SIFT eşleşmelerinden RANSAC ile homography hesaplar."""
    if len(good_matches) < 4:
        print(
            "[UYARI] Homography için en az 4 iyi eşleşme gerekir. "
            f"Bulunan: {len(good_matches)}"
        )
        return None, 0

    source_keypoints = np.float32(
        [keypoints1[match.queryIdx].pt for match in good_matches]
    ).reshape(-1, 1, 2)

    destination_keypoints = np.float32(
        [keypoints2[match.trainIdx].pt for match in good_matches]
    ).reshape(-1, 1, 2)

    homography_matrix, inlier_mask = cv2.findHomography(
        source_keypoints,
        destination_keypoints,
        cv2.RANSAC,
        5.0,
    )

    if homography_matrix is None or inlier_mask is None:
        print("[UYARI] Homography matrisi hesaplanamadı.")
        return None, 0

    height, width = color1.shape[:2]
    corners = np.float32(
        [
            [0, 0],
            [width - 1, 0],
            [width - 1, height - 1],
            [0, height - 1],
        ]
    ).reshape(-1, 1, 2)

    transformed_corners = cv2.perspectiveTransform(corners, homography_matrix)

    detected_image = color2.copy()
    cv2.polylines(
        detected_image,
        [np.int32(transformed_corners)],
        True,
        (0, 255, 0),
        4,
        cv2.LINE_AA,
    )
    save_image(output_dir / "homography_result.png", detected_image)

    selected_matches = good_matches[:max_matches]
    selected_mask = inlier_mask.ravel().tolist()[: len(selected_matches)]

    inlier_matches_image = cv2.drawMatches(
        color1,
        keypoints1,
        color2,
        keypoints2,
        selected_matches,
        None,
        matchesMask=selected_mask,
        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS,
    )
    save_image(output_dir / "sift_inlier_matches.png", inlier_matches_image)

    return homography_matrix, int(inlier_mask.sum())


def show_results(output_dir: Path) -> None:
    """Kaydedilen temel sonuçları matplotlib ile gösterir."""
    filenames = [
        "original_and_transformed.png",
        "sift_keypoints_original.png",
        "sift_matches.png",
        "orb_keypoints_original.png",
        "orb_matches.png",
        "homography_result.png",
    ]

    for filename in filenames:
        path = output_dir / filename
        image = cv2.imread(str(path))
        if image is None:
            continue

        plt.figure(figsize=(14, 7))
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.title(filename)
        plt.axis("off")
        plt.tight_layout()
        plt.show()


def write_summary(
    output_dir: Path,
    image_path: Path,
    sift_result: dict[str, object],
    orb_result: dict[str, object],
    inlier_count: int,
) -> None:
    """Çalışma özetini metin dosyasına kaydeder."""
    sift_keypoints1 = sift_result["keypoints1"]
    sift_keypoints2 = sift_result["keypoints2"]
    sift_descriptors1 = sift_result["descriptors1"]
    good_matches = sift_result["good_matches"]

    orb_keypoints1 = orb_result["keypoints1"]
    orb_keypoints2 = orb_result["keypoints2"]
    orb_descriptors1 = orb_result["descriptors1"]
    orb_matches = orb_result["matches"]

    lines = [
        f"Girdi görüntüsü: {image_path}",
        "",
        "SIFT",
        f"- Orijinal keypoint sayısı: {len(sift_keypoints1)}",
        f"- Dönüştürülmüş keypoint sayısı: {len(sift_keypoints2)}",
        f"- Descriptor boyutu: {sift_descriptors1.shape}",
        f"- Tüm KNN eşleşmeleri: {sift_result['all_matches_count']}",
        f"- Ratio test sonrası iyi eşleşme: {len(good_matches)}",
        f"- RANSAC inlier sayısı: {inlier_count}",
        "",
        "ORB",
        f"- Orijinal keypoint sayısı: {len(orb_keypoints1)}",
        f"- Dönüştürülmüş keypoint sayısı: {len(orb_keypoints2)}",
        f"- Descriptor boyutu: {orb_descriptors1.shape}",
        f"- Eşleşme sayısı: {len(orb_matches)}",
    ]

    (output_dir / "summary.txt").write_text("\n".join(lines), encoding="utf-8")


def main() -> int:
    args = parse_args()

    image_path = resolve_path(args.image).resolve()
    output_dir = resolve_path(args.output).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Girdi: {image_path}")
    print(f"Çıktı klasörü: {output_dir}")

    original_color, original_gray = load_image(image_path)
    transformed_color, _ = create_perspective_version(original_color)
    transformed_gray = cv2.cvtColor(transformed_color, cv2.COLOR_BGR2GRAY)

    save_image(output_dir / "perspective_transformed.png", transformed_color)
    save_image(
        output_dir / "original_and_transformed.png",
        create_side_by_side(original_color, transformed_color),
    )

    sift_result = run_sift(
        original_gray,
        transformed_gray,
        original_color,
        transformed_color,
        output_dir,
        args.sift_features,
        args.ratio,
        args.max_matches,
    )

    orb_result = run_orb(
        original_gray,
        transformed_gray,
        original_color,
        transformed_color,
        output_dir,
        args.orb_features,
        args.max_matches,
    )

    _, inlier_count = calculate_homography(
        original_color,
        transformed_color,
        sift_result["keypoints1"],
        sift_result["keypoints2"],
        sift_result["good_matches"],
        output_dir,
        args.max_matches,
    )

    write_summary(
        output_dir,
        image_path,
        sift_result,
        orb_result,
        inlier_count,
    )

    print("\n--- SIFT ---")
    print(f"Orijinal keypoint: {len(sift_result['keypoints1'])}")
    print(f"Dönüştürülmüş keypoint: {len(sift_result['keypoints2'])}")
    print(f"İyi eşleşme: {len(sift_result['good_matches'])}")
    print(f"RANSAC inlier: {inlier_count}")

    print("\n--- ORB ---")
    print(f"Orijinal keypoint: {len(orb_result['keypoints1'])}")
    print(f"Dönüştürülmüş keypoint: {len(orb_result['keypoints2'])}")
    print(f"Eşleşme: {len(orb_result['matches'])}")

    print(f"\nSonuçlar kaydedildi: {output_dir}")

    if args.show:
        show_results(output_dir)

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (FileNotFoundError, RuntimeError, OSError, ValueError) as exc:
        print(f"[HATA] {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
