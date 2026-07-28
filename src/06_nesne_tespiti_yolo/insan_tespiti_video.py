import cv2
from ultralytics import YOLO

# Dosya yolları
video_path = "assets/06_nesne_tespiti_yolo/kalabalık.mp4"
kayit_ismi = "results/06_nesne_tespiti_yolo/kalabalik_cozunurluk_2560.mp4"

# Inference çözünürlüğü. YOLO varsayılan olarak kareyi 640 piksele küçültür;
# 4K görüntüde uzaktaki insanlar bu küçültmede kaybolur. 2560 ile kare çok
# daha az küçültülür ve küçük insanlar da tespit edilir (bedeli: ~5 kat yavaş).
IMGSZ = 2560

# YOLO nano modelini yükle (ilk çalıştırmada otomatik indirilir)
print("YOLO nano modeli yükleniyor...")
model = YOLO("yolo11n.pt")

# Videoyu aç
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f"Video açılamadı: {video_path}")

fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
toplam_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

# Sonuç videosunu kaydetmek için writer oluştur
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

    # Sadece insan sınıfını (class 0) tespit et
    results = model(frame, classes=[0], conf=0.3, imgsz=IMGSZ, verbose=False)

    insan_sayisi = 0
    for box in results[0].boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        conf = float(box.conf[0])
        insan_sayisi += 1

        # Yeşil kutu ve güven skoru
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"insan {conf:.2f}", (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    # Sol üst köşeye toplam insan sayısını yaz
    cv2.putText(frame, f"Insan sayisi: {insan_sayisi}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    writer.write(frame)

    if kare_no % 50 == 0:
        print(f"  Kare {kare_no}/{toplam_kare} - {insan_sayisi} insan")

cap.release()
writer.release()
print(f"Bitti! Sonuç kaydedildi: {kayit_ismi}")
