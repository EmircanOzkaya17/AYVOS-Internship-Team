"""data.py'nin ayakta (standing) sürümü.

standing1-2 videolarından eklem koordinatlarını çıkarıp AYNI verisetine
etiket 1 (Ayakta) ile EKLER. Mevcut oturma verileri silinmez (mode='a').

Amaç: verisetindeki ağır dengesizliği (6356 oturma / 35 ayakta) gidermek —
model_egitim'in %98.83 "accuracy"sinin sahte olduğu, ayakta sınıfının
recall'ünün 0 çıkmasıyla kanıtlanmıştı.
"""
import cv2
import csv
import os
from ultralytics import YOLO

# 1. Ayarlar
csv_dosyasi = 'results/07_pose_estimation/eylem_veriseti.csv'
etiket = 1  # 1: Ayakta

# Modeli Yükle
model = YOLO('yolov8n-pose.pt')

# 2. CSV dosyasını ekleme modunda ('a') aç — oturma verilerinin üzerine ekler
with open(csv_dosyasi, mode='a', newline='') as file:
    writer = csv.writer(file)

    # 3. standing1 ve standing2 videolarını dön
    for i in range(1, 3):
        video_adi = f'standing{i}.mp4'
        video_path = f'assets/07_pose_estimation/{video_adi}'

        if not os.path.exists(video_path):
            print(f"Uyarı: {video_adi} bulunamadı, bu video atlanıyor...")
            continue

        print(f"{video_adi} analiz ediliyor ve veriler çıkarılıyor...")
        cap = cv2.VideoCapture(video_path)

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            results = model(frame, verbose=False)
            result = results[0]

            if result.keypoints is not None and len(result.keypoints.xy) > 0:
                for kisi_noktalari in result.keypoints.xy:
                    satir_verisi = []

                    for nokta in kisi_noktalari:
                        satir_verisi.append(float(nokta[0]))  # X
                        satir_verisi.append(float(nokta[1]))  # Y

                    # 34 koordinatın sonuna 1 (Ayakta) etiketini ekle
                    satir_verisi.append(etiket)
                    writer.writerow(satir_verisi)

        cap.release()

print(f"\nAyakta verileri {csv_dosyasi} dosyasına eklendi (etiket=1).")
