"""Aynı drone videosunu üç yöntemle işleyip üç ayrı çıktı üretir.

Güven eşiği kasıtlı olarak verilmedi — ultralytics varsayılanı (0.25)
kullanılır. Amaç yöntemlerin (çözünürlük stratejisinin) farkını izole etmek.

1) 640    : en baştaki yöntem, YOLO varsayılan küçültmesi
2) tiling : kare 3x2 bindirmeli parçaya bölünür, tespitler NMS ile birleşir
3) 1920   : kare hiç küçültülmeden modele verilir
"""
import cv2
import numpy as np
from ultralytics import YOLO

video_path = "assets/06_nesne_tespiti_yolo/drone.mp4"
sonuc_klasoru = "results/06_nesne_tespiti_yolo"

COLS, ROWS, OVERLAP = 3, 2, 0.2

print("YOLO nano modeli yükleniyor...")
model = YOLO("yolo11n.pt")


def tespit_640(frame):
    r = model(frame, classes=[0], verbose=False)
    return [(b.xyxy[0].tolist(), float(b.conf[0])) for b in r[0].boxes]


def tespit_1920(frame):
    r = model(frame, classes=[0], imgsz=1920, verbose=False)
    return [(b.xyxy[0].tolist(), float(b.conf[0])) for b in r[0].boxes]


def tespit_tiling(frame):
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
            res = model(frame[y1:y2, x1:x2], classes=[0], verbose=False)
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
    ("cozunurluk_1920", tespit_1920),
]

for isim, tespit_fn in yontemler:
    kayit_ismi = f"{sonuc_klasoru}/drone_{isim}.mp4"
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    toplam_kare = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(kayit_ismi, cv2.VideoWriter_fourcc(*"mp4v"),
                             fps, (width, height))

    print(f"\n[{isim}] işleniyor...")
    sayilar = []
    kare_no = 0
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

        cv2.putText(frame, f"{isim} - Insan sayisi: {len(tespitler)}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        writer.write(frame)

        if kare_no % 100 == 0:
            print(f"  Kare {kare_no}/{toplam_kare} - {len(tespitler)} insan")

    cap.release()
    writer.release()
    print(f"[{isim}] bitti -> {kayit_ismi}")
    print(f"[{isim}] kare başına ortalama {np.mean(sayilar):.1f} insan "
          f"(min {min(sayilar)}, max {max(sayilar)})")

print("\nÜç yöntem de tamamlandı.")
