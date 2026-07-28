"""V2 modelin gerçek sınavı — eğitime HİÇ girmeyen sitting8/9/10.

Çıktılar öncekilerden ayrı isimlerle kaydedilir:
  results/07_pose_estimation/v2_test_sitting{8,9,10}.mp4
"""
import cv2
import joblib
import numpy as np
import os
from ultralytics import YOLO

yolo_model = YOLO('yolov8n-pose.pt')
eylem_modeli = joblib.load('results/07_pose_estimation/eylem_modeli_v2.pkl')

print("--- V2 MODEL TESTİ (sitting8/9/10 — eğitimde hiç görülmedi) ---")

for i in range(8, 11):
    video_adi = f'sitting{i}.mp4'
    video_path = f'assets/07_pose_estimation/{video_adi}'
    if not os.path.exists(video_path):
        print(f"Uyarı: {video_path} yok, atlanıyor...")
        continue

    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    kayit_yolu = f'results/07_pose_estimation/v2_test_sitting{i}.mp4'
    out = cv2.VideoWriter(kayit_yolu, cv2.VideoWriter_fourcc(*'mp4v'),
                          fps, (width, height))

    print(f"\n{video_adi} işleniyor...", flush=True)
    sayac = {"Oturuyor": 0, "Ayakta": 0}

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        results = yolo_model.track(frame, persist=True,
                                   tracker="bytetrack.yaml", verbose=False)
        result = results[0]
        cizimli = result.plot()

        if result.boxes is not None and result.boxes.id is not None:
            for idx, id_num in enumerate(result.boxes.id):
                kutu = result.boxes.xyxy[idx]
                noktalar = result.keypoints.xy[idx]
                if len(noktalar) == 0:
                    continue
                girdi = []
                for nokta in noktalar:
                    girdi.append(float(nokta[0]))
                    girdi.append(float(nokta[1]))
                tahmin = eylem_modeli.predict(np.array(girdi).reshape(1, -1))[0]

                durum = "Oturuyor" if tahmin == 0 else "Ayakta"
                renk = (0, 0, 255) if tahmin == 0 else (0, 255, 0)
                sayac[durum] += 1
                cv2.putText(cizimli, f"ID:{int(id_num)} {durum}",
                            (int(kutu[0]), max(15, int(kutu[1]) - 15)),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, renk, 2)

        out.write(cizimli)

    cap.release()
    out.release()
    toplam = max(1, sum(sayac.values()))
    print(f"{video_adi} bitti -> {kayit_yolu}")
    print(f"  Tahminler: {sayac} (Ayakta orani: %{100*sayac['Ayakta']/toplam:.0f})")

print("\nV2 testi tamamlandı.")
