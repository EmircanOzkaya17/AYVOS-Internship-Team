"""V3 modelin gerçek sınavı — sitting8/9/10 (eğitimde hiç görülmedi).

Test tarafı da AYNI özellik çıkarımını kullanır (ozellik.py).
Çıktılar: results/07_pose_estimation/v3_test_sitting{8,9,10}.mp4
"""
import os
import sys

import cv2
import joblib
import numpy as np
from ultralytics import YOLO

sys.path.append("src/07_pose_estimation")
from ozellik import ozellik_cikar

yolo_model = YOLO("yolov8n-pose.pt")
eylem_modeli = joblib.load("results/07_pose_estimation/eylem_modeli_v3.pkl")

print("--- V3 MODEL TESTİ (normalize özellikler, sitting8/9/10) ---")

for i in range(8, 11):
    video_adi = f"sitting{i}.mp4"
    video_path = f"assets/07_pose_estimation/{video_adi}"
    if not os.path.exists(video_path):
        continue

    cap = cv2.VideoCapture(video_path)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    kayit_yolu = f"results/07_pose_estimation/v3_test_sitting{i}.mp4"
    out = cv2.VideoWriter(kayit_yolu, cv2.VideoWriter_fourcc(*"mp4v"),
                          fps, (w, h))

    print(f"\n{video_adi} işleniyor...", flush=True)
    sayac = {"Oturuyor": 0, "Ayakta": 0, "Belirsiz": 0}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        r = yolo_model.track(frame, persist=True, tracker="bytetrack.yaml",
                             verbose=False)[0]
        cizimli = r.plot()

        if r.boxes is not None and r.boxes.id is not None and r.keypoints is not None:
            kconf = (r.keypoints.conf.cpu().numpy()
                     if r.keypoints.conf is not None else None)
            for idx, id_num in enumerate(r.boxes.id):
                kutu = r.boxes.xyxy[idx].tolist()
                conf = kconf[idx] if kconf is not None else [1.0] * 17
                feats = ozellik_cikar(r.keypoints.xy[idx].cpu().numpy(),
                                      conf, kutu[3] - kutu[1])
                if feats is None:
                    sayac["Belirsiz"] += 1
                    durum, renk = "?", (160, 160, 160)
                else:
                    tahmin = eylem_modeli.predict(
                        np.array(feats).reshape(1, -1))[0]
                    durum = "Oturuyor" if tahmin == 0 else "Ayakta"
                    renk = (0, 0, 255) if tahmin == 0 else (0, 255, 0)
                    sayac[durum] += 1
                cv2.putText(cizimli, f"ID:{int(id_num)} {durum}",
                            (int(kutu[0]), max(15, int(kutu[1]) - 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, renk, 2)

        out.write(cizimli)

    cap.release()
    out.release()
    karar = sayac["Oturuyor"] + sayac["Ayakta"]
    print(f"{video_adi} bitti -> {kayit_yolu}")
    print(f"  Tahminler: {sayac} "
          f"(Ayakta orani: %{100*sayac['Ayakta']/max(1,karar):.0f})")

print("\nV3 testi tamamlandı.")
