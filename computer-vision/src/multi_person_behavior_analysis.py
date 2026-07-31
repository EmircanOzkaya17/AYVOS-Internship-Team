from pathlib import Path
from collections import Counter, defaultdict, deque
import argparse
import csv
import json
import time

import cv2
import numpy as np
import torch
from ultralytics import YOLO


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "results" / "multi_person_behavior_analysis"
TRACKER_CONFIG = PROJECT_ROOT / "config" / "custom_botsort.yaml"

MODEL_PATH = "yolov8n-pose.pt"
VIDEO_SCALE = 0.30
DEFAULT_IMGSZ = 640
MAX_DETECTIONS = 50

KEYPOINT_CONFIDENCE = 0.20
SMOOTHING_WINDOW = 7
TRACK_TIMEOUT_SECONDS = 1.0

SITTING_KNEE_ANGLE = 150
SITTING_HIP_ANGLE = 160
SITTING_HIP_KNEE_RATIO = 0.32
STANDING_KNEE_ANGLE = 150
STANDING_HIP_ANGLE = 150

WALKING_SPEED = 0.12
RUNNING_SPEED = 0.45
MIN_RUNNING_ANKLE_SPEED = 0.25
ANKLE_MOTION_WEIGHT = 0.60
RISING_SPEED = -0.15
MIN_ANKLE_STEP_RATIO = 0.01


def parse_args():
    parser = argparse.ArgumentParser(
        description="Çoklu kişi sayımı, davranış analizi ve performans takibi."
    )
    parser.add_argument("--source", required=True, help="Video yolu")
    parser.add_argument("--show", action="store_true", help="Sonucu ekranda göster")
    parser.add_argument("--frame-skip", type=int, default=1,
                        help="1=tüm kareler, 2=iki karede bir analiz")
    parser.add_argument("--imgsz", type=int, default=DEFAULT_IMGSZ,
                        help="YOLO giriş boyutu")
    return parser.parse_args()


def angle(a, b, c):
    ba, bc = a - b, c - b
    denominator = np.linalg.norm(ba) * np.linalg.norm(bc)
    if denominator == 0:
        return None
    cosine = np.clip(np.dot(ba, bc) / denominator, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def valid_point(keypoints, confidences, index):
    value = keypoints[index]
    if np.all(value == 0):
        return None
    if confidences is not None and confidences[index] < KEYPOINT_CONFIDENCE:
        return None
    return value.astype(float)


def average(values):
    values = [value for value in values if value is not None]
    return float(np.mean(values)) if values else None


def motion_speeds(history, fps):
    if len(history) < 5:
        return 0.0, 0.0, 0.0

    samples = list(history)
    elapsed = max((samples[-1][0] - samples[0][0]) / fps, 1.0 / fps)
    body_height = max(average([sample[4] for sample in samples]) or 0.0, 1.0)

    hip_movement = samples[-1][1] - samples[0][1]
    hip_speed = np.linalg.norm(hip_movement) / body_height / elapsed
    vertical_speed = hip_movement[1] / body_height / elapsed

    def ankle_path_speed(index):
        distance, duration = 0.0, 0.0

        for old_sample, new_sample in zip(samples, samples[1:]):
            old_ankle, new_ankle = old_sample[index], new_sample[index]
            if old_ankle is None or new_ankle is None:
                continue

            step_time = max((new_sample[0] - old_sample[0]) / fps, 1.0 / fps)
            step_distance = np.linalg.norm(new_ankle - old_ankle)
            duration += step_time

            if step_distance / body_height >= MIN_ANKLE_STEP_RATIO:
                distance += step_distance

        return distance / body_height / duration if duration > 0 else 0.0

    ankle_speed = average([ankle_path_speed(2), ankle_path_speed(3)]) or 0.0
    return hip_speed, ankle_speed, vertical_speed


def classify_posture(
    keypoints, confidences, box, track_id, frame_number, fps,
    motion_history, previous_state, rising_frames
):
    ls = valid_point(keypoints, confidences, 5)
    rs = valid_point(keypoints, confidences, 6)
    lh = valid_point(keypoints, confidences, 11)
    rh = valid_point(keypoints, confidences, 12)
    lk = valid_point(keypoints, confidences, 13)
    rk = valid_point(keypoints, confidences, 14)
    la = valid_point(keypoints, confidences, 15)
    ra = valid_point(keypoints, confidences, 16)

    hips = [point for point in (lh, rh) if point is not None]
    if not hips:
        return "Belirsiz"

    hip_center = np.mean(hips, axis=0)
    body_height = max(float(box[3] - box[1]), 1.0)

    knees = [point for point in (lk, rk) if point is not None]
    knee_center = np.mean(knees, axis=0) if knees else None
    hip_knee_ratio = (
        abs(knee_center[1] - hip_center[1]) / body_height
        if knee_center is not None else None
    )

    left_knee_angle = angle(lh, lk, la) if all(p is not None for p in (lh, lk, la)) else None
    right_knee_angle = angle(rh, rk, ra) if all(p is not None for p in (rh, rk, ra)) else None
    knee_angle = average([left_knee_angle, right_knee_angle])

    left_hip_angle = angle(ls, lh, lk) if all(p is not None for p in (ls, lh, lk)) else None
    right_hip_angle = angle(rs, rh, rk) if all(p is not None for p in (rs, rh, rk)) else None
    hip_angle = average([left_hip_angle, right_hip_angle])

    sitting_geometry = (
        knee_angle is not None and hip_angle is not None
        and hip_knee_ratio is not None
        and knee_angle < SITTING_KNEE_ANGLE
        and hip_angle < SITTING_HIP_ANGLE
        and hip_knee_ratio < SITTING_HIP_KNEE_RATIO
    )

    standing_geometry = (
        knee_angle is not None and hip_angle is not None
        and knee_angle > STANDING_KNEE_ANGLE
        and hip_angle > STANDING_HIP_ANGLE
    )

    left_relative = la - hip_center if la is not None else None
    right_relative = ra - hip_center if ra is not None else None

    history = motion_history[track_id]
    history.append(
        (frame_number, hip_center.copy(), left_relative, right_relative, body_height)
    )

    hip_speed, ankle_speed, vertical_speed = motion_speeds(history, fps)
    movement_score = max(hip_speed, ANKLE_MOTION_WEIGHT * ankle_speed)

    if (
        previous_state.get(track_id) == "sitting"
        and not sitting_geometry
        and vertical_speed < RISING_SPEED
    ):
        rising_frames[track_id] = max(int(fps * 0.7), 1)
        previous_state[track_id] = "rising"

    if rising_frames[track_id] > 0:
        rising_frames[track_id] -= 1
        return "Kalkiyor"

    if movement_score > RUNNING_SPEED and ankle_speed > MIN_RUNNING_ANKLE_SPEED:
        previous_state[track_id] = "running"
        return "Kosuyor"

    if movement_score > WALKING_SPEED:
        previous_state[track_id] = "walking"
        return "Yuruyor"

    if sitting_geometry:
        previous_state[track_id] = "sitting"
        rising_frames[track_id] = 0
        return "Oturuyor"

    if standing_geometry:
        previous_state[track_id] = "standing"
        return "Ayakta"

    return "Belirsiz"


def smooth_posture(history, raw_posture):
    history.append(raw_posture)
    labels = [label for label in history if label != "Belirsiz"] or list(history)
    counts = Counter(labels)
    highest = max(counts.values())

    for label in reversed(labels):
        if counts[label] == highest:
            return label

    return raw_posture


def close_segment(track_id, end_frame, active_segments, segments, fps):
    current = active_segments.pop(track_id, None)
    if current is None:
        return

    start_frame = current["start_frame"]
    end_frame = max(end_frame, start_frame)

    segments.append({
        "track_id": int(track_id),
        "posture": current["posture"],
        "start_frame": int(start_frame),
        "end_frame": int(end_frame),
        "start_time_sec": round((start_frame - 1) / fps, 3),
        "end_time_sec": round(end_frame / fps, 3),
        "duration_sec": round((end_frame - start_frame + 1) / fps, 3),
    })


def update_segment(track_id, posture, frame_number, active_segments, segments, fps):
    current = active_segments.get(track_id)

    if current is None:
        active_segments[track_id] = {"posture": posture, "start_frame": frame_number}
    elif current["posture"] != posture:
        close_segment(track_id, frame_number - 1, active_segments, segments, fps)
        active_segments[track_id] = {"posture": posture, "start_frame": frame_number}


def draw_person_label(frame, box, track_id, posture, duration):
    x1, y1, _, y2 = map(int, box)
    text = f"ID {track_id}: {posture} ({duration:.1f} sn)"
    font, scale, thickness = cv2.FONT_HERSHEY_SIMPLEX, 0.70, 2

    (text_width, text_height), baseline = cv2.getTextSize(
        text, font, scale, thickness
    )

    text_x = min(max(x1, 5), max(frame.shape[1] - text_width - 10, 5))
    text_y = y1 - 12 if y1 > text_height + 22 else y2 + text_height + 12
    text_y = min(text_y, frame.shape[0] - baseline - 5)

    cv2.rectangle(
        frame,
        (text_x, text_y - text_height - 5),
        (text_x + text_width + 8, text_y + baseline + 3),
        (0, 0, 0),
        -1,
    )
    cv2.putText(
        frame, text, (text_x + 4, text_y),
        font, scale, (0, 0, 255), thickness, cv2.LINE_AA
    )


def draw_dashboard(frame, current_count, unique_count, processing_fps):
    lines = [
        f"Anlik kisi: {current_count}",
        f"Toplam track ID: {unique_count}",
        f"Isleme FPS: {processing_fps:.1f}",
    ]

    cv2.rectangle(frame, (8, 8), (215, 88), (0, 0, 0), -1)

    for index, text in enumerate(lines):
        cv2.putText(
            frame, text, (15, 31 + index * 24),
            cv2.FONT_HERSHEY_SIMPLEX, 0.60,
            (255, 255, 255), 2, cv2.LINE_AA
        )


def save_outputs(
    video_path, fps, frame_count, frame_skip, imgsz, device_name,
    segments, count_rows, unique_ids, peak_count,
    average_count, average_processing_fps
):
    segments.sort(key=lambda row: (row["track_id"], row["start_frame"]))

    history_csv = OUTPUT_DIR / f"{video_path.stem}_behavior_history.csv"
    summary_csv = OUTPUT_DIR / f"{video_path.stem}_posture_summary.csv"
    count_csv = OUTPUT_DIR / f"{video_path.stem}_people_count.csv"
    json_path = OUTPUT_DIR / f"{video_path.stem}_analysis_summary.json"

    history_fields = [
        "track_id", "posture", "start_frame", "end_frame",
        "start_time_sec", "end_time_sec", "duration_sec",
    ]

    with history_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=history_fields)
        writer.writeheader()
        writer.writerows(segments)

    totals = defaultdict(float)
    people = defaultdict(
        lambda: {"segments": [], "totals_seconds": defaultdict(float)}
    )

    for segment in segments:
        totals[(segment["track_id"], segment["posture"])] += segment["duration_sec"]
        person = people[str(segment["track_id"])]
        person["segments"].append(segment)
        person["totals_seconds"][segment["posture"]] += segment["duration_sec"]

    with summary_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(["track_id", "posture", "total_duration_sec"])

        for (track_id, posture), duration in sorted(totals.items()):
            writer.writerow([track_id, posture, round(duration, 3)])

    count_fields = [
        "time_sec", "visible_person_count",
        "cumulative_track_ids", "processing_fps",
    ]

    with count_csv.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=count_fields)
        writer.writeheader()
        writer.writerows(count_rows)

    json_people = {
        track_id: {
            "segments": person["segments"],
            "totals_seconds": {
                posture: round(duration, 3)
                for posture, duration in person["totals_seconds"].items()
            },
        }
        for track_id, person in people.items()
    }

    data = {
        "video": video_path.name,
        "model": MODEL_PATH,
        "tracker": "BoT-SORT + ReID",
        "fps": round(fps, 3),
        "video_duration_sec": round(frame_count / fps, 3),
        "frame_skip": frame_skip,
        "inference_size": imgsz,
        "device": device_name,
        "counting": {
            "unique_track_ids": len(unique_ids),
            "peak_visible_people": peak_count,
            "average_visible_people": round(average_count, 3),
        },
        "performance": {
            "average_processing_fps": round(average_processing_fps, 3),
        },
        "people": json_people,
    }

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)

    return history_csv, summary_csv, count_csv, json_path


def process_video(video_path, show, frame_skip, imgsz):
    if not video_path.exists():
        raise FileNotFoundError(f"Video bulunamadı: {video_path}")

    if not TRACKER_CONFIG.exists():
        raise FileNotFoundError(
            f"BoT-SORT ayar dosyası bulunamadı: {TRACKER_CONFIG}"
        )

    frame_skip = max(frame_skip, 1)
    imgsz = max(imgsz, 320)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    use_cuda = torch.cuda.is_available()
    device = 0 if use_cuda else "cpu"
    device_name = torch.cuda.get_device_name(0) if use_cuda else "CPU"

    model = YOLO(MODEL_PATH)
    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(f"Video açılamadı: {video_path}")

    original_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    original_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    output_width = max(int(original_width * VIDEO_SCALE), 2)
    output_height = max(int(original_height * VIDEO_SCALE), 2)
    output_width -= output_width % 2
    output_height -= output_height % 2

    output_video = OUTPUT_DIR / f"{video_path.stem}_multi_analysis.mp4"
    output_fps = max(fps / frame_skip, 1.0)

    writer = cv2.VideoWriter(
        str(output_video), cv2.VideoWriter_fourcc(*"mp4v"),
        output_fps, (output_width, output_height)
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Sonuç videosu oluşturulamadı.")

    frame_number = 0
    processed_frames = 0
    timeout_frames = max(int(fps * TRACK_TIMEOUT_SECONDS), 1)
    log_interval = max(int(fps), 1)
    last_log_frame = -log_interval

    motion_history = defaultdict(lambda: deque(maxlen=8))
    label_history = defaultdict(lambda: deque(maxlen=SMOOTHING_WINDOW))
    previous_state = {}
    rising_frames = defaultdict(int)

    active_segments = {}
    last_seen = {}
    segments = []
    unique_ids = set()
    count_rows = []

    rolling_times = deque(maxlen=30)
    total_processing_time = 0.0
    count_sum = 0
    count_samples = 0
    peak_count = 0

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame_number += 1

        if (frame_number - 1) % frame_skip != 0:
            continue

        start_time = time.perf_counter()

        result = model.track(
            source=frame,
            persist=True,
            tracker=str(TRACKER_CONFIG),
            conf=0.15,
            iou=0.70,
            imgsz=imgsz,
            max_det=MAX_DETECTIONS,
            device=device,
            quantize=16 if use_cuda else 32,
            verbose=False,
        )[0]

        annotated = result.plot(labels=False, conf=False)
        visible_ids = set()
        display_labels = []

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
                else [None] * len(all_boxes)
            )

            for keypoints, confidence, box, track_id in zip(
                all_keypoints, confidences, all_boxes, track_ids
            ):
                if track_id is None:
                    continue

                visible_ids.add(track_id)
                unique_ids.add(track_id)
                last_seen[track_id] = frame_number

                raw_posture = classify_posture(
                    keypoints, confidence, box, track_id, frame_number, fps,
                    motion_history, previous_state, rising_frames
                )
                stable_posture = smooth_posture(
                    label_history[track_id], raw_posture
                )

                update_segment(
                    track_id, stable_posture, frame_number,
                    active_segments, segments, fps
                )

                start_frame = active_segments[track_id]["start_frame"]
                duration = (frame_number - start_frame + 1) / fps
                display_labels.append((box, track_id, stable_posture, duration))

        for track_id in list(active_segments):
            last_frame = last_seen.get(track_id, frame_number)

            if (
                track_id not in visible_ids
                and frame_number - last_frame > timeout_frames
            ):
                close_segment(
                    track_id, last_frame,
                    active_segments, segments, fps
                )

        output_frame = cv2.resize(
            annotated, (output_width, output_height),
            interpolation=cv2.INTER_AREA
        )

        scale_x = output_width / original_width
        scale_y = output_height / original_height

        for box, track_id, posture, duration in display_labels:
            scaled_box = np.array([
                box[0] * scale_x, box[1] * scale_y,
                box[2] * scale_x, box[3] * scale_y,
            ])
            draw_person_label(
                output_frame, scaled_box,
                track_id, posture, duration
            )

        elapsed = time.perf_counter() - start_time
        rolling_times.append(elapsed)
        total_processing_time += elapsed
        processed_frames += 1

        processing_fps = (
            len(rolling_times) / sum(rolling_times)
            if rolling_times else 0.0
        )

        current_count = len(visible_ids)
        peak_count = max(peak_count, current_count)
        count_sum += current_count
        count_samples += 1

        draw_dashboard(
            output_frame, current_count,
            len(unique_ids), processing_fps
        )

        if frame_number - last_log_frame >= log_interval:
            count_rows.append({
                "time_sec": round((frame_number - 1) / fps, 3),
                "visible_person_count": current_count,
                "cumulative_track_ids": len(unique_ids),
                "processing_fps": round(processing_fps, 3),
            })
            last_log_frame = frame_number

        writer.write(output_frame)

        if show:
            cv2.imshow(
                "Coklu Kisi Sayimi ve Davranis Analizi",
                output_frame
            )
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    for track_id in list(active_segments):
        close_segment(
            track_id,
            last_seen.get(track_id, frame_number),
            active_segments,
            segments,
            fps,
        )

    cap.release()
    writer.release()
    cv2.destroyAllWindows()

    average_count = count_sum / count_samples if count_samples else 0.0
    average_processing_fps = (
        processed_frames / total_processing_time
        if total_processing_time > 0 else 0.0
    )

    history_csv, summary_csv, count_csv, json_path = save_outputs(
        video_path, fps, frame_number, frame_skip, imgsz, device_name,
        segments, count_rows, unique_ids, peak_count,
        average_count, average_processing_fps
    )

    print(f"Cihaz: {device_name}")
    print(f"Video: {output_video}")
    print(f"Davranış geçmişi CSV: {history_csv}")
    print(f"Poz süreleri CSV: {summary_csv}")
    print(f"Kişi sayımı CSV: {count_csv}")
    print(f"Analiz özeti JSON: {json_path}")


def main():
    args = parse_args()
    source_path = Path(args.source)

    if not source_path.is_absolute():
        source_path = PROJECT_ROOT / source_path

    process_video(
        source_path,
        args.show,
        args.frame_skip,
        args.imgsz,
    )


if __name__ == "__main__":
    main()