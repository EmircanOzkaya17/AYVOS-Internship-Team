# SİHA/drone senaryoları için özellikle güçlüdür 
# BoT-SORT, ByteTrack’in iki aşamalı fikrini alır ve üç “kritik iyileştirme” ekler. 

# Kamera Hareketi Telafisi (GMC): Ardışık kareler arasındaki küresel hareket (optik akış / özellik eşleştirme ile) 
# tahmin edilir ve Kalman tahminleri buna göre düzeltilir. Hareketli kamerada IoU’yu kurtarır.

# Daha iyi Kalman durumu: Alan+oran yerine doğrudan genişlik ve yükseklik modellenir → kutu boyutu tahmini daha kararlı.

# IoU + Re-ID füzyonu: with_reid=True ile görünüm mesafesi de maliyete katılır (BoT-SORT-ReID). 
# Hareket + görünümün birlikte kullanımı.


import cv2
from ultralytics import YOLO


TRACK_CLASS_IDS = [0, 32]  

# Modeli yükle
model = YOLO("yolo11n.pt")   

# Video kaynağı
video_path = r"C:\Users\MELSA ÖZKAYA\Desktop\AYVOS-Internship-Team\13- people counting density\assets\futbol_match.mp4"     # 0 yazarak webcam de kullanabilirsiniz

# BoT-SORT ile takip başlat
results = model.track(
    source=video_path,
    stream=True,
    tracker="botsort.yaml",      # BoT-SORT algoritması
    classes=TRACK_CLASS_IDS,     # sadece bu sınıfları izle
    conf=0.5,
    iou=0.5,
    persist=True,                # ID'leri kareler arasında koru
    verbose=False
)

for result in results:
    frame = result.orig_img

    
    # Alan Bazlı Yoğunluk ve Toplam Kişi Sayısı için sayaçlar
    
    total_people = 0     # Bu karedeki toplam kişi sayısı (yalnızca insan sınıfı = 0)
    total_box_area = 0   # Kişi kutularının kapladığı toplam alan (piksel^2)

    if result.boxes is not None and result.boxes.id is not None:
        boxes = result.boxes.xyxy.cpu().numpy().astype(int)
        track_ids = result.boxes.id.cpu().numpy().astype(int)
        cls_ids = result.boxes.cls.cpu().numpy().astype(int)

        for box, tid, cid in zip(boxes, track_ids, cls_ids):
            x1, y1, x2, y2 = box
            class_name = model.names[cid]   # indis -> isim (sadece etiket için)
            label = f"ID:{tid} {class_name}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        # Takip edilen kutulardan yalnızca insan (sınıf 0) olanları say ve alanlarını topla
        for box, cid in zip(boxes, cls_ids):
            if cid == 0:  # 0: insan
                x1, y1, x2, y2 = box
                total_people += 1
                total_box_area += (x2 - x1) * (y2 - y1)

    # Alan bazlı yoğunluk: kişi kutularının kapladığı alanın kare alanına oranı (%)
    frame_area = frame.shape[0] * frame.shape[1]  # Karenin toplam alanı (yükseklik x genişlik)
    density = (total_box_area / frame_area) * 100 if frame_area > 0 else 0

    
    cv2.putText(
        frame,
        f"Toplam Kisi: {total_people}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Alan Yogunlugu: %{density:.2f}",
        (20, 85),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )
    frame=cv2.resize(frame,(960,960))
    cv2.imshow("BoT-SORT Tracking", frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cv2.destroyAllWindows()