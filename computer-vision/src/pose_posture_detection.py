from pathlib import Path
from collections import defaultdict, deque
import argparse

import cv2
import numpy as np
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "pose_posture_detection"

VIDEO_SCALE = 0.30
KEYPOINT_CONFIDENCE = 0.20

SITTING_KNEE_ANGLE = 150
SITTING_HIP_ANGLE = 160
STANDING_KNEE_ANGLE = 150
STANDING_HIP_ANGLE = 150

WALKING_SPEED = 0.12
RUNNING_SPEED = 0.45
ANKLE_MOTION_WEIGHT = 0.60
RISING_SPEED = -0.15


def parse_arguments():
    parser = argparse.ArgumentParser(description="YOLO Pose ile duruş ve hareket tespiti")
    parser.add_argument("--source", required=True, help="Video yolu")
    parser.add_argument("--show", action="store_true", help="Videoyu ekranda göster")
    return parser.parse_args()


def calculate_angle(a, b, c):
    ba, bc = a - b, c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator == 0:
        return None
    cosine = np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def valid_point(keypoints, confidences, index):
    point = keypoints[index]
    if np.all(point == 0):
        return None
    if confidences is not None and confidences[index] < KEYPOINT_CONFIDENCE:
        return None
    return point.astype(float)


def average(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def calculate_motion(history, fps):
    if len(history) < 5:
        return 0.0, 0.0, 0.0

    old_frame, old_hip, old_left, old_right, old_height = history[0]
    new_frame, new_hip, new_left, new_right, new_height = history[-1]

    elapsed_time = max((new_frame - old_frame) / fps, 1.0 / fps)
    body_height = max((old_height + new_height) / 2, 1.0)

    hip_movement = new_hip - old_hip
    hip_speed = np.linalg.norm(hip_movement) / body_height / elapsed_time
    vertical_speed = hip_movement[1] / body_height / elapsed_time

    ankle_speeds = []
    if old_left is not None and new_left is not None:
        ankle_speeds.append(
            np.linalg.norm(new_left - old_left) / body_height / elapsed_time
        )
    if old_right is not None and new_right is not None:
        ankle_speeds.append(
            np.linalg.norm(new_right - old_right) / body_height / elapsed_time
        )

    ankle_speed = average(ankle_speeds) or 0.0
    return hip_speed, ankle_speed, vertical_speed


def classify_posture(
    keypoints, confidences, box, track_id, frame_number, fps,
    motion_history, previous_state, rising_frames
):
    left_shoulder = valid_point(keypoints, confidences, 5)
    right_shoulder = valid_point(keypoints, confidences, 6)
    left_hip = valid_point(keypoints, confidences, 11)
    right_hip = valid_point(keypoints, confidences, 12)
    left_knee = valid_point(keypoints, confidences, 13)
    right_knee = valid_point(keypoints, confidences, 14)
    left_ankle = valid_point(keypoints, confidences, 15)
    right_ankle = valid_point(keypoints, confidences, 16)

    hips = [point for point in (left_hip, right_hip) if point is not None]
    if not hips:
        return "Belirsiz"

    hip_center = np.mean(hips, axis=0)

    left_knee_angle = calculate_angle(left_hip, left_knee, left_ankle)         if all(p is not None for p in (left_hip, left_knee, left_ankle)) else None
    right_knee_angle = calculate_angle(right_hip, right_knee, right_ankle)         if all(p is not None for p in (right_hip, right_knee, right_ankle)) else None
    knee_angle = average([left_knee_angle, right_knee_angle])

    left_hip_angle = calculate_angle(left_shoulder, left_hip, left_knee)         if all(p is not None for p in (left_shoulder, left_hip, left_knee)) else None
    right_hip_angle = calculate_angle(right_shoulder, right_hip, right_knee)         if all(p is not None for p in (right_shoulder, right_hip, right_knee)) else None
    hip_angle = average([left_hip_angle, right_hip_angle])

    is_sitting = (
        knee_angle is not None and hip_angle is not None
        and knee_angle < SITTING_KNEE_ANGLE
        and hip_angle < SITTING_HIP_ANGLE
    )
    is_standing = (
        knee_angle is not None and hip_angle is not None
        and knee_angle > STANDING_KNEE_ANGLE
        and hip_angle > STANDING_HIP_ANGLE
    )

    body_height = max(float(box[3] - box[1]), 1.0)
    left_relative = left_ankle - hip_center if left_ankle is not None else None
    right_relative = right_ankle - hip_center if right_ankle is not None else None

    history = motion_history[track_id]
    history.append(
        (frame_number, hip_center.copy(), left_relative, right_relative, body_height)
    )

    hip_speed, ankle_speed, vertical_speed = calculate_motion(history, fps)
    movement_score = max(hip_speed, ANKLE_MOTION_WEIGHT * ankle_speed)

    if (
        previous_state.get(track_id) == "sitting"
        and not is_sitting
        and vertical_speed < RISING_SPEED
    ):
        rising_frames[track_id] = max(int(fps * 0.7), 1)
        previous_state[track_id] = "rising"

    if rising_frames[track_id] > 0:
        rising_frames[track_id] -= 1
        return "Kalkiyor"

    if movement_score > RUNNING_SPEED:
        previous_state[track_id] = "running"
        return "Kosuyor"

    if movement_score > WALKING_SPEED:
        previous_state[track_id] = "walking"
        return "Yuruyor"

    if is_sitting:
        previous_state[track_id] = "sitting"
        return "Oturuyor"

    if is_standing:
        previous_state[track_id] = "standing"
        return "Ayakta"

    return "Belirsiz"


def draw_label(frame, box, track_id, posture):
    x1, y1, _, y2 = map(int, box)
    text = f"ID {track_id}: {posture}"

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.8
    thickness = 2
    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )

    text_x = min(max(x1, 5), max(frame.shape[1] - text_width - 10, 5))
    text_y = y1 - 15 if y1 > text_height + 25 else y2 + text_height + 15
    text_y = min(text_y, frame.shape[0] - baseline - 5)

    cv2.rectangle(
        frame,
        (text_x, text_y - text_height - 6),
        (text_x + text_width + 8, text_y + baseline + 3),
        (0, 0, 0),
        -1
    )
    cv2.putText(
        frame, text, (text_x + 4, text_y),
        font, scale, (0, 0, 255), thickness, cv2.LINE_AA
    )


def process_video(video_path: Path, show: bool):
    if not video_path.exists():
        raise FileNotFoundError(f"Video bulunamadı: {video_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO("yolov8n-pose.pt")
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")

    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0:
        fps = 25

    width = int(original_width * VIDEO_SCALE)
    height = int(original_height * VIDEO_SCALE)
    width -= width % 2
    height -= height % 2

    output_path = OUTPUT_DIR / f"{video_path.stem}_posture.mp4"
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Sonuç videosu oluşturulamadı.")

    frame_number = 0
    motion_history = defaultdict(lambda: deque(maxlen=8))
    previous_state = {}
    rising_frames = defaultdict(int)

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_number += 1
        frame = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)

        result = model.track(
            source=frame, persist=True, tracker="bytetrack.yaml", verbose=False
        )[0]

        annotated_frame = result.plot(labels=False, conf=False)

        if result.keypoints is not None and result.boxes is not None and len(result.boxes):
            all_keypoints = result.keypoints.xy.cpu().numpy()
            all_boxes = result.boxes.xyxy.cpu().numpy()
            confidences = (
                result.keypoints.conf.cpu().numpy()
                if result.keypoints.conf is not None
                else [None] * len(all_keypoints)
            )
            track_ids = (
                result.boxes.id.int().cpu().tolist()
                if result.boxes.id is not None
                else list(range(len(all_boxes)))
            )

            for points, conf, box, track_id in zip(
                all_keypoints, confidences, all_boxes, track_ids
            ):
                posture = classify_posture(
                    points, conf, box, track_id, frame_number, fps,
                    motion_history, previous_state, rising_frames
                )
                draw_label(annotated_frame, box, track_id, posture)

        writer.write(annotated_frame)

        if show:
            cv2.imshow("Pose ve Durus Tespiti", annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    writer.release()
    cv2.destroyAllWindows()
    print(f"İşlem tamamlandı: {output_path}")


def main():
    args = parse_arguments()
    source_path = Path(args.source)

    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    process_video(source_path, args.show)


if __name__ == "__main__":
    main()