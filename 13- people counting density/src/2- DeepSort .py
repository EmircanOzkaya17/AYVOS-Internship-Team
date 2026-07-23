# SORT’un üstüne derin görünüm özelliği ekler. Böylece nesne örtüşüp tekrar göründüğünde kimliğini korur.

# Hareket: Kalman tahmini ile tespit arasında Mahalanobis mesafesi.

# Görünüm: Bir Re-ID CNN’in çıkardığı embedding'ler arasında cosine mesafe. Her track için son N özellik saklanır (galeri).

# Matching cascade: Yakın zamanda görülen track'lere öncelik verilerek eşleştirme yapılır; 
# bu, uzun süre kayıp track'lerin yanlış eşleşmesini azaltır.

# Uzun occlusion sonrası kimlik geri gelir

from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort
import cv2
import time


model = YOLO("yolo11m.pt")     


tracker = DeepSort(
    max_age=30,             # kaç kare kayıp track korunur
    n_init=6,               # onay için gereken tespit sayısı
    max_cosine_distance=0.45,# görünüm eşleşme eşiği (kritik!)
    nn_budget=100           # Track başına saklanan özellik sayısı  
)

TRACK_CLASSES = { 0 }  

cap = cv2.VideoCapture(r"C:\Users\MELSA ÖZKAYA\Desktop\AYVOS-Internship-Team\13- people counting density\assets\futbol_match.mp4")

prev_time = time.time()

while True:

    ret, frame = cap.read()

    if not ret:
        break

    # YOLO 
    results = model(
        frame,
        conf=0.3,
        verbose=False,
        imgsz=1280
    )

    detections = []

    for box in results[0].boxes:

        x1, y1, x2, y2 = box.xyxy[0].tolist() # Bounding Box koordinatlarını alma 

        conf = float(box.conf[0])
        cls = int(box.cls[0])

        
        if cls not in TRACK_CLASSES:
            continue

        w = x2 - x1 # Genişlik 
        h = y2 - y1 # Yükseklik 

        detections.append(
            (
                [x1, y1, w, h],
                conf,
                cls
            )
        )

   
    tracks = tracker.update_tracks( # Tracklerin eşleştirilimesi ve son karede uygun şekilde güncellenmesi 
        detections,
        frame=frame
    )

   
    for track in tracks:

        if not track.is_confirmed(): # Onaylanmamış trackleri atlama 
            continue

        track_id = track.track_id

        l, t, r, b = track.to_ltrb() # Left, Top, Right, Bottom (x1,y1,x2,y2)

        # Integer'a çevirme
        l = int(l)
        t = int(t)
        r = int(r)
        b = int(b)

        cv2.rectangle(frame,
                      (l, t),
                      (r, b),
                      (0,255,0),
                      2)

        cv2.putText(
            frame,
            f"ID: {track_id}",
            (l, t-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0,255,0),
            2
        )

   
    # Alan Bazlı Yoğunluk ve Toplam Kişi Sayısı

    confirmed_tracks = [tr for tr in tracks if tr.is_confirmed()]  # Yalnızca onaylanmış track'ler = kişiler (ekrandaki kutularla aynı)
    total_people = len(confirmed_tracks)

    frame_area = frame.shape[0] * frame.shape[1]  # Karenin toplam alanı (yükseklik x genişlik) -- resize'dan ÖNCE

    # Onaylanmış tüm track kutularının kapladığı toplam alanı topla
    total_box_area = 0
    for tr in confirmed_tracks:
        l, t, r, b = tr.to_ltrb()          # Left, Top, Right, Bottom
        total_box_area += (r - l) * (b - t)  # Genişlik x Yükseklik

    # Alan bazlı yoğunluk: kutuların kapladığı alanın kare alanına oranı (%)
    density = (total_box_area / frame_area) * 100 if frame_area > 0 else 0

    
    # FPS
    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    cv2.putText(
        frame,
        f"FPS: {fps:.2f}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        2
    )

    
    cv2.putText(
        frame,
        f"Toplam Kisi: {total_people}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        2
    )

    cv2.putText(
        frame,
        f"Alan Yogunlugu: %{density:.2f}",
        (20,120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,0,255),
        2
    )

    frame=cv2.resize(frame, (720,720))
    cv2.imshow("YOLO11 + DeepSORT", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()