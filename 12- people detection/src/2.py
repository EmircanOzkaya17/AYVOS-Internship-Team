from ultralytics import YOLO 
import cv2 
import time
# İnsan saymadaki kaliteyi arttırmak için modeli n veya s yerine m modelini kullandım. 

# Görüntü üsten çekim olduğu için insanlar küçülüyor ve tespiti zorlaşıyo bü yüzden kabul eşğini (conf) değerini 
# düşürdüm ama ona rağmen görüntü anlayabildğim kadarıyla insan dışındaki nesenleri kutu içine almadı. 

# İnsanlar kamera açısından dolayı küçük olduğundan tespit öncesinde görüntüyü büyüterek modele veridim ama
# ekrana yansıtırken tekrardan küçülttüm. 


model = YOLO("yolo11m.pt")

cap = cv2.VideoCapture(r"C:\Users\MELSA ÖZKAYA\Desktop\AYVOS-Internship-Team\12- people detection\assets\drone.mp4")
# Video okumak için VideoCapture nesnesi oluşturuyoruz

prev_time = time.time() 

while cap.isOpened(): # --> videeo açıldı mı 
    ok, frame = cap.read()   # Dönen nesne tipleri : ok → bool      frame → numpy.ndarray
    if not ok:
        break
       
    # Sadece insan, sessiz mod
    results = model(frame,imgsz=1280, classes=[0], conf=0.25, verbose=False) 
    #verbose parametresi, modelin konsola bilgi yazdırıp yazdırmayacağını belirler

    annotated = results[0].plot()        # kutuları çizer
    sayi = len(results[0].boxes)         # bu karedeki kişi sayısı

    current_time = time.time()

    fps = 1 / (current_time - prev_time)

    prev_time = current_time

    cv2.putText(
        annotated,
        f"FPS: {fps:.1f}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),   # Kırmızı (BGR)
        2
    )

    cv2.putText(annotated, f"Insan: {sayi}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    
    annotated = cv2.resize(
    annotated,
    None,
    fx=0.5,
    fy=0.5,
    interpolation=cv2.INTER_AREA
        )



    cv2.imshow("YOLOv11 - Insan Tespiti", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):  # q ile çık
        break



cv2.waitKey(0)
cv2.destroyAllWindows()