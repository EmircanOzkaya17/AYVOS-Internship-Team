"""Kişi sayma + akıcı kutu takibi.

kisi_sayma.py'nin üstüne iki görsel iyileştirme ekler:
  - EMA yumuşatma: kutu her karede önceki konumla harmanlanır -> titreme azalır
  - Boşluk doldurma: tespit birkaç kare kaybolunca kutu son yerinde tutulur
    -> göz kırpması (blink) gider, kutu akıcı görünür

Sayım mantığı aynı: tekil ID'ler bir kümede toplanır.
Kullanım: python kisi_sayma_akici.py <video.mp4>
"""
from ultralytics import YOLO
import cv2
import sys
from pathlib import Path

model = YOLO("yolo11n.pt")
video_path = sys.argv[1] if len(sys.argv) > 1 else "assets/06_nesne_tespiti_yolo/hindistan.mp4"
video_adi = Path(video_path).stem
kayit_ismi = f"results/06_nesne_tespiti_yolo/kisi_sayma_akici_{video_adi}.mp4"

ALPHA = 0.4   # yumuşatma: küçük = daha akıcı ama daha yavaş tepki
HOLD = 8      # tespit kaybolunca kutuyu kaç kare daha tut
MIN_ONAY = 10  # iz bu kadar kare yaşamadan ne çizilir ne sayılır (hayalet filtresi)

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(kayit_ismi, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

gorulen_idler = set()
yumusak = {}      # tid -> [x1,y1,x2,y2] yumuşatılmış kutu
son_gorulme = {}  # tid -> en son görüldüğü kare
yasam = {}        # tid -> kaç kare görüldü (onay için)

kare_no = 0
print("Akıcı takip + sayma başlıyor...")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    kare_no += 1

    r = model.track(frame, persist=True,
                    tracker="src/06_nesne_tespiti_yolo/ocsort_opt.yaml",
                    classes=[0], conf=0.3, imgsz=1920, verbose=False)

    if r[0].boxes.id is not None:
        for box, tid in zip(r[0].boxes.xyxy, r[0].boxes.id.int().tolist()):
            yeni = box.tolist()
            if tid in yumusak:
                # EMA: yeni kutuyu eskisiyle harmanla -> titremeyi süz
                yumusak[tid] = [ALPHA * n + (1 - ALPHA) * e
                                for n, e in zip(yeni, yumusak[tid])]
            else:
                yumusak[tid] = yeni
            son_gorulme[tid] = kare_no
            yasam[tid] = yasam.get(tid, 0) + 1
            # Hayalet filtresi: iz ancak MIN_ONAY kare yaşarsa sayılır
            if yasam[tid] >= MIN_ONAY:
                gorulen_idler.add(tid)

    # Çizim: bu karede görünen VEYA son HOLD kare içinde görülen kutular
    karede = 0
    for tid, kutu in yumusak.items():
        if kare_no - son_gorulme[tid] > HOLD:
            continue  # çok eski, çizme
        if yasam.get(tid, 0) < MIN_ONAY:
            continue  # henüz onaylanmamış aday iz (hayalet olabilir), çizme
        x1, y1, x2, y2 = map(int, kutu)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame, f"ID:{tid}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        if son_gorulme[tid] == kare_no:
            karede += 1

    cv2.putText(frame, f"Karede: {karede}", (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.putText(frame, f"Toplam gecen kisi: {len(gorulen_idler)}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    writer.write(frame)

cap.release()
writer.release()
print(f"Bitti! Toplam {len(gorulen_idler)} farklı kişi. Sonuç: {kayit_ismi}")
