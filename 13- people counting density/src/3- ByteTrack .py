# Düşük skorlu tespitleri çöpe atma
# ByteTrack iki aşamalı ilişkilendirme (BYTE) kullanır:

# Aşama 1: Yüksek skorlu tespitler, Kalman tahminleriyle (IoU üzerinden) eşleştirilir — normal takip.

# Aşama 2: Hâlâ eşleşmemiş track'ler, düşük skorlu tespitlerle eşleştirilir. 
# Bu adım örtüşmede kaybolmak üzere olan nesneleri kurtarır → az ID switch, az kayıp.

# Re-ID yoktur: sadece hareket + IoU. Bu yüzden hem hızlı hem de doğruluğu yüksektir

from ultralytics import YOLO
import cv2


model = YOLO("yolo11s.pt")  # s model speed + accuracy dengesi


video_path = r"C:\Users\MELSA ÖZKAYA\Desktop\AYVOS-Internship-Team\13- people counting density\assets\futbol_match.mp4"

cap = cv2.VideoCapture(video_path)

classes_to_track = [0, 32]      # İnsan ve spor topu

while True:

    ret, frame = cap.read()

    if not ret:
        break


    # Burada aslında iki işlem aynı anda gerçekleşir:
    # YOLOv11 görüntüde nesneleri tespit eder.
    # ByteTrack bu tespitlere ID atayarak takip eder. 
       
    results = model.track(
        source=frame,
        persist=True,              # ByteTrack'in belleğini korumasını sağlar.
        tracker="bytetrack.yaml",  # Ultralytics'in hangi takip algoritmasını kullanacağını söyler.
        classes=classes_to_track,  # talep edilen sınfıları takip etmek için atama 
        conf=0.6,                  # !!! Değeri yükseltmek daha az nesenin takibine sebep olur ama stabilizasyonu arttırabilir 
        verbose=False,             # --> True ise her frame için detaylı bilgi verir, False ise vermez
        device=0,                  # İş yükünü GPU'ya vermiş olduk
        imgsz=640              
    )

    annotated_frame = frame.copy()

    
    # Alan Bazlı Yoğunluk ve Toplam Kişi Sayısı için sayaçlar
    
    total_people = 0     # Bu karedeki toplam kişi sayısı (yalnızca insan sınıfı = 0)
    total_box_area = 0   # Kişi kutularının kapladığı toplam alan (piksel^2)

    if len(results) > 0:  # --> Model gerçekten bir sonuç döndürmüş mü?

        result = results[0]

        boxes = result.boxes

        if boxes.id is not None: # ByteTrack gerçekten ID üretmiş mi?

            ids = boxes.id.int().tolist() # ID'ler numpy dizisine çevrilir. NumPy GPU üzerinde çalışamaz.

            xyxy = boxes.xyxy.int().tolist() # Bounding box kordinatları 

            cls = boxes.cls.int().tolist()  # Sınıf bilgielri 

            conf = boxes.conf.tolist() # Güven skoru 

            for box, track_id, class_id, score in zip(
                    xyxy, ids, cls, conf):

                x1, y1, x2, y2 = map(int, box) # Kutu koordinatlarını ayırma

                label = model.names[class_id] # Sınıf adını alma 

                cv2.rectangle(
                    annotated_frame,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2
                )

                cv2.putText(
                    annotated_frame,
                    f"ID:{track_id} ",
                    (x1, y1 - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    (0, 255, 255),
                    2
                )

            # Takip edilen kutulardan yalnızca insan (sınıf 0) olanları say ve alanlarını topla
            for class_id, box in zip(cls, xyxy):
                if class_id == 0:  # 0: insan (top = 32 sayıma dahil edilmez)
                    x1, y1, x2, y2 = box
                    total_people += 1
                    total_box_area += (x2 - x1) * (y2 - y1)

    # Alan bazlı yoğunluk: kişi kutularının kapladığı alanın kare alanına oranı (%)
    frame_area = frame.shape[0] * frame.shape[1]  # Karenin toplam alanı (orijinal çözünürlük)
    density = (total_box_area / frame_area) * 100 if frame_area > 0 else 0

    annotated_frame =cv2.resize(annotated_frame, (720,720))

    # Sol üste toplam kişi sayısı ve alan bazlı yoğunluk
    cv2.putText(
        annotated_frame,
        f"Toplam Kisi: {total_people}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        f"Alan Yogunlugu: %{density:.2f}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.imshow("YOLOv11 + ByteTrack", annotated_frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()


# FP16 Nedir?
# Normalde model hesaplamaları FP32 (32-bit float) ile yapılır.
# model.model.half() olarak kodu güncellersek -->>  Modeli FP32 → FP16 (16-bit) hale getiriyorsun.
# GPU daha az veri taşıyor ||  Daha hızlı hesap yapıyor  ||   VRAM daha az kullanılıyor
# Çok küçük farklarla confidence değişebilir  ||   Nadiren küçük objelerde  kaçırma olabilir