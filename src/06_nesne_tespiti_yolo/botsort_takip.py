from ultralytics import YOLO
import cv2

# Modeli yükle
print("Model yükleniyor...")
model = YOLO("yolo11n.pt")

# Video yolları
video_path = "assets/06_nesne_tespiti_yolo/kalabalık.mp4"
kayit_ismi = "results/06_nesne_tespiti_yolo/botsort_sonuc.mp4"

# Videoyu aç ve kaydedici hazırla
cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(kayit_ismi, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

print("BoT-SORT ile takip yapılıyor...")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # BoT-SORT ile takip: sadece insan (class 0), yüksek çözünürlük
    results = model.track(frame, persist=True, tracker="botsort.yaml",
                          classes=[0], imgsz=1920)

    # Kutuları ve ID'leri otomatik çizdir
    annotated_frame = results[0].plot()
    writer.write(annotated_frame)

cap.release()
writer.release()
print(f"İşlem tamamlandı! Sonuç '{kayit_ismi}' olarak kaydedildi.")
