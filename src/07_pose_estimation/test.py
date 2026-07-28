import cv2
import joblib
import numpy as np
import os
from ultralytics import YOLO

# 1. Modelleri Yükle
yolo_model = YOLO('yolov8n-pose.pt') 
eylem_modeli = joblib.load('results/07_pose_estimation/eylem_modeli.pkl')

print("--- YAPAY ZEKA TEST SÜRECİ (sitting9 + sitting10, eğitimde hiç görülmedi) ---")

# 2. Eğitim dışı bırakılmış test videoları: sitting9 ve sitting10
for i in range(9, 11):
    video_adi = f'sitting{i}.mp4'
    video_path = f'assets/07_pose_estimation/{video_adi}'
    
    if not os.path.exists(video_path):
        print(f"Uyarı: {video_path} bulunamadı, bu video atlanıyor...")
        continue

    cap = cv2.VideoCapture(video_path)
    
    # Her video için kendi boyutlarına göre ayrı kayıt ayarı yapıyoruz
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    kayit_yolu = f'results/07_pose_estimation/yapay_zeka_test_sitting{i}.mp4'
    out = cv2.VideoWriter(kayit_yolu, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))
    
    print(f"\n{video_adi} işleniyor. Model tahminleri yapıyor, lütfen bekleyin...")
    tahmin_sayaci = {"Oturuyor": 0, "Ayakta": 0}   # tahmin istatistiği

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        # YOLO ile tek geçişte ızgara (grid) bölmelerinden noktaları ve ID'leri çıkar
        results = yolo_model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
        result = results[0]
        cizimli_kare = result.plot() 

        if result.boxes is not None and result.boxes.id is not None:
            for idx, id_num in enumerate(result.boxes.id):
                kutu = result.boxes.xyxy[idx]
                noktalar = result.keypoints.xy[idx]
                
                if len(noktalar) > 0:
                    koordinat_listesi = []
                    for nokta in noktalar:
                        koordinat_listesi.append(float(nokta[0]))
                        koordinat_listesi.append(float(nokta[1]))
                    
                    # 34 koordinatı modele verilecek satır formatına çevir
                    model_girdisi = np.array(koordinat_listesi).reshape(1, -1)
                    
                    # --- EĞİTİLEN MODEL İLE TAHMİN ---
                    tahmin = eylem_modeli.predict(model_girdisi)[0]
                    
                    if tahmin == 0:
                        durum = "Oturuyor"
                        renk = (0, 0, 255) # Kırmızı
                    else:
                        durum = "Ayakta"
                        renk = (0, 255, 0) # Yeşil
                    tahmin_sayaci[durum] += 1

                    # Sonucu kutunun üstüne yaz
                    text_x = int(kutu[0])
                    text_y = max(15, int(kutu[1]) - 15)
                    cv2.putText(cizimli_kare, f"ID:{int(id_num)} {durum}", (text_x, text_y), 
                                cv2.FONT_HERSHEY_SIMPLEX, 1, renk, 2)

        out.write(cizimli_kare)

    cap.release()
    out.release()
    toplam = sum(tahmin_sayaci.values())
    print(f"{video_adi} için test bitti! Çıktı: {kayit_yolu}")
    print(f"  Tahmin dağılımı: {tahmin_sayaci} "
          f"(Ayakta oranı: %{100 * tahmin_sayaci['Ayakta'] / max(1, toplam):.0f})")

print("\nİşlem başarıyla tamamlandı.")