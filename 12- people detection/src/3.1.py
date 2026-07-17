# 3.0'dan farklı olarak n olan modeli m modeline çevirdim. (yolo11m.pt)
# Aradaki performans farkını gözlemledim. 

from ultralytics import YOLO
from sahi import AutoDetectionModel
from sahi.predict import get_sliced_prediction
import cv2
import time

# YOLO modelini SAHI ile kullanmak için yükle
detection_model = AutoDetectionModel.from_pretrained(
    model_type="ultralytics", # --> hangi dedektörün kullanılacağını belirler. (ultralytics, detectron2, yolov5, yolov8)
    model_path="yolo11m.pt",
    confidence_threshold=0.25,
    device="cuda"
)

cap = cv2.VideoCapture(r"C:\Users\MELSA ÖZKAYA\Desktop\AYVOS-Internship-Team\12- people detection\assets\drone.mp4")

prev_time = time.time() 

while cap.isOpened():

    ok, frame = cap.read()

    if not ok:
        break

    result = get_sliced_prediction(
        frame,
        detection_model,
        slice_height=640,
        slice_width=640,
        overlap_height_ratio=0.20,  # --> dikey örtüşme 
        overlap_width_ratio=0.20    # --> yatay örtüşme

    )

    person_count = 0

    for obj in result.object_prediction_list:
        # Kutuların koordinatlarını almak için obj.bbox kullanılır.
        # COCO veri kümesinde "person" sınıfını filtrele
        if obj.category.name != "person":
            continue

        person_count += 1

        bbox = obj.bbox

        x1 = int(bbox.minx)
        y1 = int(bbox.miny)
        x2 = int(bbox.maxx)
        y2 = int(bbox.maxy)

        score = obj.score.value

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0,255,0), 2)

        cv2.putText(
            frame,
            f"person {score:.2f}",
            (x1, y1-10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0,255,0),
            2
        )

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time  # --> son 3 satır FPS hesaplamak için kullanılır.
    
    cv2.putText(
        frame,
        f"FPS: {fps:.1f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),   # Kırmızı (BGR)
        2
    )
    cv2.putText(
        frame,
        f"Insan: {person_count}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    frame = cv2.resize(
        frame,
        None,
        fx=0.5,                   # Genişliği %50 yap
        fy=0.5,                   # Yüksekliği %50 yap
        interpolation=cv2.INTER_AREA
    )

    cv2.imshow("m model + SAHI + YOLO11", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

# Düşen FPS miktarını arttırmak için slice_height ve slice_width değerlerini büyütebilirsiniz.
# Overlap oranını düşürmek de FPS'i arttırır, ancak tespit kalitesini düşürebilir.
# Veya mdoel küçültülebilir ama tespit kalitesi düşer. (yolo11n.pt, yolo11s.pt, yolo11m.pt)