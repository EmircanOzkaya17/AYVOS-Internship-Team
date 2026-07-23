
#               SORT (Simple Online and Realtime Tracking) TAKİP ALGORİTMASI

# Yalnızca hareket bilgisini kullanır. Kalman filtresi ile birlikte her nesene 
# için durum vektörü [u, v, s, r] (merkez, alan, en-boy oranı) ve bunların hızlarıdır.

# Predict: Her mevcut track için Kalman filtresi bir sonraki konumu tahmin eder.

# İlişkilendir: Tahminler ile yeni tespitler arasında IoU maliyet matrisi kurulur, 
# Macar algoritmasıyla eşleştirilir.

# Güncelle: Eşleşen track'ler yeni ölçümle güncellenir. Eşleşmeyen tespitler yeni track başlatır; 
# belli süre görünmeyen track'ler silinir.


from csv import writer

from ultralytics import YOLO
from sort import Sort
import cv2
import numpy as np

VIDEO_PATH = r"C:\Users\MELSA ÖZKAYA\Desktop\AYVOS-Internship-Team\13- people counting density\assets\futbol_match.mp4"  # Video yolu
MODEL_PATH = "yolo11m.pt"
CONFIDENCE = 0.3                  # Minimum güven skoru

TRACK_CLASSES = [0]  # 0: insan, 32: top



model = YOLO(MODEL_PATH)

tracker = Sort(
    max_age=20,      # ---> Track tespit edilemezse kaç frame sonra silineceğini belirtir
    min_hits=10,      # --> Bir track’in “onaylanması” için gereken ardışık eşleşme sayısı. Yanlış pozitifleri filtreler.
    iou_threshold=0.3 # --> Eşleşme için gereken minimum IoU
)

cap = cv2.VideoCapture(VIDEO_PATH)


while True:

    ret, frame = cap.read()  # --> Frame'in okunup okunmadığını kontrol eder. 
                             # --> ret True ise frame okundu, False ise okunamadı demektir.

    if not ret:
        break

    
    results = model(
        frame,
        conf=CONFIDENCE,
        classes=TRACK_CLASSES,
        imgsz=1280,
        device=0, # --> GPU kullanmak için 0, CPU kullanmak için -1
        verbose=False # --> True ise her frame için detaylı bilgi verir, False ise vermez
    )[0] # --> YOLO modelinin çıktısı bir liste döndürür, bu yüzden [0] ile ilk elemanı alıyoruz.
    # Tek bir kare (frame) gönderdiğimiz için çıktı şu şekilde olur --> [Results] bunu da 0. index ile alıyoruz.
    # ve aşğıdaki gibi results.boxes ile kullanıyoruz.
    # results --> bir kareye ait bütün tahminleri içeren bir nesnedir (Results objesi). 
    # içinde boxes, masks, probs, keypoints gibi tahminleri içeren alt nesneler vardır.
    # boxes --> tespit edilen nesnelerin sınırlayıcı kutularını (bounding box) içerir. Frame de ki tüm nesenler için.
    detections = [] 

    for box in results.boxes:

        cls = int(box.cls[0]) # --> tespit edilen nesnenin sınıf (class) numarasını alır.

        if TRACK_CLASSES is not None:
            if cls not in TRACK_CLASSES:
                continue

        conf = float(box.conf[0]) # --> YOLO'nun bu tespitten ne kadar emin olduğunu alır. 


        if conf < CONFIDENCE: # güven skoru belirlenen eşik değerinden düşükse, bu tespiti atla
            continue

        x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()

        detections.append([
            x1,
            y1,
            x2,
            y2,
            conf
        ])  # --> tespit edilen nesenlerin keypointleri ve güven skorunu detections listesine ekler.
        # Dikkat sınıf bilgisi eklenmedi. SORT algoritması sınıf bilgisine ihtiyaç duymaz. 
        # Sadece nesnelerin konum ve güven skoruna ihtiyaç duyar.

    if len(detections) == 0: # SORT'un çalışabilmesi için np dizisine dönüştürülmüş detections listesi gereklidir. 
        detections = np.empty((0, 5), dtype=np.float32)
    else:
        detections = np.array(detections, dtype=np.float32)

    # SORT
    tracks = tracker.update(detections)

    # Çizimler
    for track in tracks:

        x1, y1, x2, y2, track_id = track.astype(int)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"ID {track_id}",
            (x1, y1 - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            3
        )

    
    # Alan Bazlı Yoğunluk ve Toplam Kişi Sayısı
    
    total_people = len(tracks)  # --> Ekranda takip edilen (onaylanmış) track sayısı = kişi sayısı
    # Not: SORT sınıf bilgisi taşımadığından track sayısı kişi sayısı olarak alınır.

    frame_area = frame.shape[0] * frame.shape[1]  # --> Karenin toplam alanı (yükseklik x genişlik) piksel cinsinden
    # Dikkat: resize'dan ÖNCE hesaplanmalı ki track koordinatları ile aynı ölçekte olsun.

    # Tüm track kutularının (bounding box) kapladığı toplam alanı topla
    total_box_area = sum((t[2] - t[0]) * (t[3] - t[1]) for t in tracks)

    # Alan bazlı yoğunluk: kutuların kapladığı alanın kare alanına oranı (%)
    # Karenin yüzde kaçının kişilerle kaplı olduğunu ifade eder.
    density = (total_box_area / frame_area) * 100 if frame_area > 0 else 0

    
    frame = cv2.resize(frame, (720, 720))

    
    cv2.putText(
        frame,
        f"Toplam Kisi: {total_people}",
        (10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.putText(
        frame,
        f"Alan Yogunlugu: %{density:.2f}",
        (10, 60),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (0, 0, 255),
        2
    )

    cv2.imshow("YOLO11 + SORT", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()

cv2.destroyAllWindows()

print("Takip tamamlandı.")