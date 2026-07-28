"""V2 veriseti — temiz kurallarla sıfırdan oluşturulur (mode='w').

Kurallar (video içerikleri doğrulanarak belirlendi):
  - sitting1..7  : kişi baştan sona oturuyor  -> tüm kareler etiket 0
  - standing1..2 : kişi baştan sona ayakta    -> tüm kareler etiket 1
  - sitting0     : KARIŞIK içerik (yürüme/oturma/kalkma) -> v2'ye ALINMADI
  - sitting8/9/10: TEST için ayrıldı -> eğitim verisine asla girmez

Ek olarak her satıra kaynak video adı yazılır (son sütun) -> ileride
video bazlı bölme/analiz yapılabilir. Eğitim scripti bu sütunu atar.
"""
import cv2
import csv
import os
from ultralytics import YOLO

csv_dosyasi = 'results/07_pose_estimation/eylem_veriseti_v2.csv'
model = YOLO('yolov8n-pose.pt')

# (video_adi, etiket)
kaynaklar = [(f'sitting{i}.mp4', 0) for i in range(1, 8)] + \
            [(f'standing{i}.mp4', 1) for i in range(1, 3)]

with open(csv_dosyasi, mode='w', newline='') as file:
    writer = csv.writer(file)

    for video_adi, etiket in kaynaklar:
        video_path = f'assets/07_pose_estimation/{video_adi}'
        if not os.path.exists(video_path):
            print(f"Uyarı: {video_adi} yok, atlanıyor...")
            continue

        print(f"{video_adi} işleniyor (etiket={etiket})...", flush=True)
        cap = cv2.VideoCapture(video_path)
        sayac = 0
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            results = model(frame, verbose=False)
            result = results[0]
            if result.keypoints is not None and len(result.keypoints.xy) > 0:
                for kisi in result.keypoints.xy:
                    satir = []
                    for nokta in kisi:
                        satir.append(float(nokta[0]))
                        satir.append(float(nokta[1]))
                    satir.append(etiket)
                    satir.append(video_adi)   # kaynak bilgisi
                    writer.writerow(satir)
                    sayac += 1
        cap.release()
        print(f"  -> {sayac} örnek", flush=True)

print(f"\nV2 veriseti hazır: {csv_dosyasi}")
