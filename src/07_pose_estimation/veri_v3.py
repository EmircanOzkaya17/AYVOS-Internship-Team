"""V3 veriseti — normalize özelliklerle (ham piksel DEĞİL).

Videolar v2 ile aynı:
  sitting1..7  -> etiket 0 | standing1..2 -> etiket 1
  sitting0 karışık -> alınmadı | sitting8/9/10 -> test için ayrı

Her satır: 38 özellik + etiket + kaynak video adı.
"""
import csv
import os
import sys

import cv2
from ultralytics import YOLO

sys.path.append("src/07_pose_estimation")
from ozellik import ozellik_cikar

csv_dosyasi = "results/07_pose_estimation/eylem_veriseti_v3.csv"
model = YOLO("yolov8n-pose.pt")

kaynaklar = [(f"sitting{i}.mp4", 0) for i in range(1, 8)] + \
            [(f"standing{i}.mp4", 1) for i in range(1, 3)]

with open(csv_dosyasi, mode="w", newline="") as file:
    writer = csv.writer(file)

    for video_adi, etiket in kaynaklar:
        video_path = f"assets/07_pose_estimation/{video_adi}"
        if not os.path.exists(video_path):
            print(f"Uyarı: {video_adi} yok, atlanıyor...")
            continue

        print(f"{video_adi} işleniyor (etiket={etiket})...", flush=True)
        cap = cv2.VideoCapture(video_path)
        sayac, atlanan = 0, 0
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
                bbox_h = None
                if r.boxes is not None and len(r.boxes.xyxy) > i:
                    b = r.boxes.xyxy[i].tolist()
                    bbox_h = b[3] - b[1]
                feats = ozellik_cikar(kisi.cpu().numpy(), conf, bbox_h)
                if feats is None:
                    atlanan += 1
                    continue
                writer.writerow(feats + [etiket, video_adi])
                sayac += 1
        cap.release()
        print(f"  -> {sayac} örnek ({atlanan} güvenilmez kare atlandı)", flush=True)

print(f"\nV3 veriseti hazır: {csv_dosyasi}")
