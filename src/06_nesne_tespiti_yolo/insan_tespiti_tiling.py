import cv2
import numpy as np
from ultralytics import YOLO

# Dosya yolları
video_path = "assets/06_nesne_tespiti_yolo/kalabalık.mp4"
kayit_ismi = "results/06_nesne_tespiti_yolo/kalabalik_tiling.mp4"

# Tiling ayarları: 4K kare 3x2 = 6 parçaya bölünür, %20 bindirme payı ile.
# Amaç: YOLO her kareyi 640 piksele küçülttüğü için uzaktaki insanlar
# kayboluyor; parça parça verince model her bölgeyi yüksek çözünürlükte görür.
COLS, ROWS = 3, 2
OVERLAP = 0.2

print("YOLO nano modeli yükleniyor...")
model = YOLO("yolo11n.pt")


def tiled_detect(frame):
    """Kareyi bindirmeli parçalara bölüp her parçada tespit yapar,
    kutuları global koordinata çevirir ve NMS ile birleştirir."""
    h, w = frame.shape[:2]
    tw, th = w // COLS, h // ROWS
    ox, oy = int(tw * OVERLAP), int(th * OVERLAP)

    boxes, confs = [], []
    for r in range(ROWS):
        for c in range(COLS):
            x1 = max(0, c * tw - ox)
            y1 = max(0, r * th - oy)
            x2 = min(w, (c + 1) * tw + ox)
            y2 = min(h, (r + 1) * th + oy)

            results = model(frame[y1:y2, x1:x2], classes=[0], conf=0.3, verbose=False)
            for box in results[0].boxes:
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                # Parça koordinatını tam kare koordinatına taşı
                boxes.append([bx1 + x1, by1 + y1, bx2 - bx1, by2 - by1])
                confs.append(float(box.conf[0]))

    # Bindirme bölgelerinde aynı insan iki parçada da bulunur; NMS temizler
    idx = cv2.dnn.NMSBoxes(boxes, confs, 0.3, 0.5)
    if len(idx) == 0:
        return []
    return [(boxes[i], confs[i]) for i in np.array(idx).flatten()]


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
print(f"Tiling: {COLS}x{ROWS} parça, %{int(OVERLAP * 100)} bindirme")
print("İnsan tespiti başlıyor...")

kare_no = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break
    kare_no += 1

    tespitler = tiled_detect(frame)

    for (x, y, bw, bh), conf in tespitler:
        x, y, bw, bh = int(x), int(y), int(bw), int(bh)
        cv2.rectangle(frame, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.putText(frame, f"{conf:.2f}", (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

    cv2.putText(frame, f"Insan sayisi: {len(tespitler)}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

    writer.write(frame)

    if kare_no % 50 == 0:
        print(f"  Kare {kare_no}/{toplam_kare} - {len(tespitler)} insan")

cap.release()
writer.release()
print(f"Bitti! Sonuç kaydedildi: {kayit_ismi}")
