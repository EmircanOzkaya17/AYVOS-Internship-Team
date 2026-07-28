"""Verilen videoyu üç yöntemle işleyip üç ayrı çıktı üretir.

Kullanım: python yontem_karsilastirma.py <video.mp4> [imgsz]

Güven eşiği verilmez — ultralytics varsayılanı (0.25) kullanılır; amaç
çözünürlük stratejilerinin farkını izole etmek.

1) 640    : YOLO varsayılan küçültmesi
2) tiling : bindirmeli parçalama + NMS (yatay video 3x2, dikey video 2x3)
3) imgsz  : kare olabildiğince az küçültülerek modele verilir
"""
import sys
import time
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

video_path = sys.argv[1] if len(sys.argv) > 1 else "assets/06_nesne_tespiti_yolo/drone.mp4"
imgsz_buyuk = int(sys.argv[2]) if len(sys.argv) > 2 else 2560
video_adi = Path(video_path).stem
sonuc_klasoru = "results/06_nesne_tespiti_yolo"
OVERLAP = 0.2

print("YOLO nano modeli yükleniyor...")
model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    raise FileNotFoundError(f"Video açılamadı: {video_path}")
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
cap.release()

# Dikey videoda parçalar kareye yakın kalsın diye düzen çevrilir
COLS, ROWS = (3, 2) if width >= height else (2, 3)


def tespit_640(f):
    r = model(f, classes=[0], verbose=False)
    return [(b.xyxy[0].tolist(), float(b.conf[0])) for b in r[0].boxes]


def tespit_imgsz(f):
    r = model(f, classes=[0], imgsz=imgsz_buyuk, verbose=False)
    return [(b.xyxy[0].tolist(), float(b.conf[0])) for b in r[0].boxes]


def tespit_tiling(f):
    h, w = f.shape[:2]
    tw, th = w // COLS, h // ROWS
    ox, oy = int(tw * OVERLAP), int(th * OVERLAP)
    boxes, confs = [], []
    for r_ in range(ROWS):
        for c in range(COLS):
            x1 = max(0, c * tw - ox)
            y1 = max(0, r_ * th - oy)
            x2 = min(w, (c + 1) * tw + ox)
            y2 = min(h, (r_ + 1) * th + oy)
            res = model(f[y1:y2, x1:x2], classes=[0], verbose=False)
            for b in res[0].boxes:
                bx1, by1, bx2, by2 = b.xyxy[0].tolist()
                boxes.append([bx1 + x1, by1 + y1, bx2 - bx1, by2 - by1])
                confs.append(float(b.conf[0]))
    idx = cv2.dnn.NMSBoxes(boxes, confs, 0.25, 0.5)
    if len(idx) == 0:
        return []
    return [([boxes[i][0], boxes[i][1], boxes[i][0] + boxes[i][2],
              boxes[i][1] + boxes[i][3]], confs[i])
            for i in np.array(idx).flatten()]


yontemler = [
    ("normal_640", tespit_640),
    ("tiling", tespit_tiling),
    (f"cozunurluk_{imgsz_buyuk}", tespit_imgsz),
]

for isim, tespit_fn in yontemler:
    kayit_ismi = f"{sonuc_klasoru}/{video_adi}_{isim}.mp4"
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    toplam_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(kayit_ismi, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    print(f"\n[{isim}] işleniyor... (tiling düzeni {COLS}x{ROWS})")
    sayilar = []
    kare_no = 0
    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        kare_no += 1

        tespitler = tespit_fn(frame)
        sayilar.append(len(tespitler))

        for (x1, y1, x2, y2), conf in tespitler:
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"{conf:.2f}", (x1, y1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        cv2.putText(frame, f"{isim} - Insan sayisi: {len(tespitler)}", (10, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
        writer.write(frame)

        if kare_no % 100 == 0:
            print(f"  Kare {kare_no}/{toplam_kare} - {len(tespitler)} insan")

    cap.release()
    writer.release()
    sure = time.time() - t0
    print(f"[{isim}] bitti -> {kayit_ismi}")
    print(f"[{isim}] kare başına ortalama {np.mean(sayilar):.1f} insan "
          f"(min {min(sayilar)}, max {max(sayilar)}) | "
          f"{sure / len(sayilar):.2f} sn/kare")

print("\nÜç yöntem de tamamlandı.")
