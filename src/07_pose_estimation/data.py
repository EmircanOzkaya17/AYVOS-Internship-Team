import cv2
import csv
import os
from ultralytics import YOLO

# 1. Ayarlar
csv_dosyasi = 'results/07_pose_estimation/eylem_veriseti.csv'
etiket = 0 # 0: Oturuyor

# Modeli Yükle
model = YOLO('yolov8n-pose.pt')

# 2. CSV dosyasını ekleme modunda ('a') aç
with open(csv_dosyasi, mode='a', newline='') as file:
    writer = csv.writer(file)
    
    # 3. 0'dan 4'e kadar (5 dahil değil) videoları dön
    for i in range(5):
        video_adi = f'sitting{i}.mp4'
        video_path = f'assets/07_pose_estimation/{video_adi}'
        
        # Güvenlik Kontrolü: Video o klasörde var mı?
        if not os.path.exists(video_path):
            print(f"Uyarı: {video_adi} bulunamadı, bu video atlanıyor...")
            continue
            
        print(f"{video_adi} analiz ediliyor ve veriler çıkarılıyor...")
        cap = cv2.VideoCapture(video_path)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break
            
            # Veri toplarken ID takibine gerek yok, sadece koordinatları çekiyoruz
            results = model(frame, verbose=False)
            result = results[0]
            
            if result.keypoints is not None and len(result.keypoints.xy) > 0:
                for kisi_noktalari in result.keypoints.xy:
                    satir_verisi = []
                    
                    for nokta in kisi_noktalari:
                        satir_verisi.append(float(nokta[0])) # X
                        satir_verisi.append(float(nokta[1])) # Y
                    
                    # 34 koordinatın sonuna 0 etiketini ekle ve kaydet
                    satir_verisi.append(etiket)
                    writer.writerow(satir_verisi)
                    
        cap.release()

print(f"\nMuazzam! Tüm oturma videolarından veriler başarıyla {csv_dosyasi} dosyasına çıkarıldı.")