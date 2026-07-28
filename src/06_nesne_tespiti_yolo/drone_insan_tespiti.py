import cv2
from ultralytics import YOLO

# Dosya yolları
video_path = "assets/06_nesne_tespiti_yolo/drone.mp4"
kayit_ismi = "results/06_nesne_tespiti_yolo/drone_cozunurluk_1920_esik02.mp4"

# Drone görüntüsü için ayarlar:
# - imgsz=1920: video 1080p olduğu için kare hiç küçültülmeden işlenir
# - conf=0.2: yukarıdan bakış COCO eğitim verisine yabancı olduğundan model
#   gerçek insanlara bile düşük güven veriyor; eşik buna göre düşürüldü
IMGSZ = 1920
CONF = 0.2

print("YOLO nano modeli yükleniyor...")
model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f"Video açılamadı: {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
toplam_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

fourcc = cv2.VideoWriter_fourcc(*"mp4v")
writer = cv2.VideoWriter(kayit_ismi, fourcc, fps, (width, height))

print(f"Video: {width}x{height} @ {fps:.1f} FPS, {toplam_kare} kare")
print("İnsan tespiti başlıyor...")

kare_no = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    kare_no += 1

    results = model(frame, classes=[0], conf=CONF, imgsz=IMGSZ, verbose=False)

    insan_sayisi = 0
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        insan_sayisi += 1

        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"{conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

    cv2.putText(frame, f"Insan sayisi: {insan_sayisi}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    writer.write(frame)

    if kare_no % 50 == 0:
        print(f"  Kare {kare_no}/{toplam_kare} - {insan_sayisi} insan")

cap.release()
writer.release()
print(f"Bitti! Sonuç kaydedildi: {kayit_ismi}")
