"""OC-SORT (optimize: buffer 60 + use_byte) takip videosu üretir.

Diğer takipçi videolarıyla (kalabalık_bytetrack/botsort/deepsort.mp4) aynı
format ve aynı tespit ayarları -> seri karşılaştırılabilir olsun.

Çıktı: results/06_nesne_tespiti_yolo/kalabalık_ocsort.mp4
"""
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

video_path = sys.argv[1] if len(sys.argv) > 1 else "assets/06_nesne_tespiti_yolo/kalabalık.mp4"
video_adi = Path(video_path).stem
kayit_ismi = f"results/06_nesne_tespiti_yolo/{video_adi}_ocsort.mp4"

model = YOLO("yolo11n.pt")

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
N = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
writer = cv2.VideoWriter(kayit_ismi, cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))


def renk(idx):
    np.random.seed(int(idx))
    return tuple(int(c) for c in np.random.randint(64, 256, 3))


id_kare = defaultdict(int)
kare = 0
print(f"OC-SORT takip videosu üretiliyor ({N} kare)...")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    kare += 1
    r = model.track(frame, persist=True,
                    tracker="src/06_nesne_tespiti_yolo/ocsort_opt.yaml",
                    classes=[0], conf=0.3, imgsz=1920, device="mps",
                    verbose=False)
    aktif = 0
    if r[0].boxes.id is not None:
        for box, tid in zip(r[0].boxes.xyxy, r[0].boxes.id.int().tolist()):
            x1, y1, x2, y2 = map(int, box)
            c = renk(tid)
            cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
            cv2.putText(frame, f"ID:{tid}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)
            id_kare[tid] += 1
            aktif += 1
    cv2.putText(frame, "ocsort (buffer60+byte)", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.putText(frame, f"Karede: {aktif}  Toplam ID: {len(id_kare)}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
    writer.write(frame)
    if kare % 200 == 0:
        print(f"  {kare}/{N}", flush=True)

cap.release()
writer.release()
omur = list(id_kare.values())
print(f"Bitti -> {kayit_ismi}")
print(f"Toplam tekil ID: {len(omur)} | ort. iz ömrü: {np.mean(omur):.1f} kare")
