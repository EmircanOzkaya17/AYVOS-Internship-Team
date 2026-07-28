"""V4 veriseti — v3 özellikleri + kutu oranı + gövde eğimi (40 özellik).

Videolar aynı: sitting1..7 -> 0 | standing1..2 -> 1
"""
import csv
import os
import sys

import cv2
from ultralytics import YOLO

sys.path.append("src/07_pose_estimation")
from ozellik import ozellik_cikar_v4

csv_dosyasi = "results/07_pose_estimation/eylem_veriseti_v4.csv"
model = YOLO("yolov8n-pose.pt")

kaynaklar = [(f"sitting{i}.mp4", 0) for i in range(1, 8)] + \
            [(f"standing{i}.mp4", 1) for i in range(1, 3)]

with open(csv_dosyasi, mode="w", newline="") as file:
    writer = csv.writer(file)
    for video_adi, etiket in kaynaklar:
        video_path = f"assets/07_pose_estimation/{video_adi}"
        if not os.path.exists(video_path):
            continue
        print(f"{video_adi} işleniyor (etiket={etiket})...", flush=True)
        cap = cv2.VideoCapture(video_path)
        sayac = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            r = model(frame, verbose=False)[0]
            if r.keypoints is None or len(r.keypoints.xy) == 0:
                continue
            kconf = (r.keypoints.conf.cpu().numpy()
                     if r.keypoints.conf is not None else None)
            for i, kisi in enumerate(r.keypoints.xy):
                conf = kconf[i] if kconf is not None else [1.0] * 17
                bbox_wh = None
                if r.boxes is not None and len(r.boxes.xyxy) > i:
                    b = r.boxes.xyxy[i].tolist()
                    bbox_wh = (b[2] - b[0], b[3] - b[1])
                feats = ozellik_cikar_v4(kisi.cpu().numpy(), conf, bbox_wh)
                if feats is None:
                    continue
                writer.writerow(feats + [etiket, video_adi])
                sayac += 1
        cap.release()
        print(f"  -> {sayac} örnek", flush=True)

print(f"\nV4 veriseti hazır: {csv_dosyasi}")
