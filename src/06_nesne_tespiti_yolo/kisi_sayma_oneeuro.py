"""Kişi sayma + OneEuro filtreli kutu yumuşatma (karşılaştırma sürümü).

kisi_sayma_akici.py'nin EMA'sı yerine One-Euro filtresi kullanır
(pre_procesing.py'den içe aktarılır). Diğer her şey birebir aynı
(OC-SORT, conf, imgsz, hayalet filtresi) — böylece çıktı farkı
tamamen filtre seçiminden gelir.

EMA vs One-Euro farkı:
  EMA sabit oranda harmanlar -> titremeyi bastırır ama hızlı harekette
  kutu geriden gelir (gecikme). One-Euro yumuşatma miktarını anlık hıza
  göre ayarlar: yavaşken güçlü bastırır, hızlanınca gevşetir -> hem
  titreşimsiz hem gecikmesiz.

Ek olarak titreme METRİĞİ basar: uzun yaşayan izlerde kutu merkezinin
kare-kare ortalama oynaması (piksel) — ham vs filtreli.

Kullanım: python kisi_sayma_oneeuro.py <video.mp4>
Çıktı:    results/06_nesne_tespiti_yolo/kisi_sayma_oneeuro_<video>.mp4
"""
from ultralytics import YOLO
import cv2
import sys
from pathlib import Path
from collections import defaultdict

import numpy as np

# OneEuroFilter 07'nin ön işleme modülünden alınır
sys.path.append("src/07_pose_estimation")
from pre_procesing import OneEuroFilter

model = YOLO("yolo11n.pt")
video_path = sys.argv[1] if len(sys.argv) > 1 else "assets/06_nesne_tespiti_yolo/hindistan.mp4"
video_adi = Path(video_path).stem
kayit_ismi = f"results/06_nesne_tespiti_yolo/kisi_sayma_oneeuro_{video_adi}.mp4"

HOLD = 8       # tespit kaybolunca kutuyu kaç kare daha tut
MIN_ONAY = 10  # iz bu kadar kare yaşamadan ne çizilir ne sayılır
OE_MIN_CUTOFF = 1.2
OE_BETA = 0.02

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(kayit_ismi, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

gorulen_idler = set()
filtreler = {}    # tid -> OneEuroFilter (kutu icin, 4 elemanli)
son_kutu = {}     # tid -> filtreli kutu
son_gorulme = {}  # tid -> son gorulme karesi
yasam = defaultdict(int)

# titreme metrigi: kare-kare merkez kaymasi (ham vs filtreli)
ham_onceki, fil_onceki = {}, {}
ham_kayma, fil_kayma = [], []

kare_no = 0
print("OneEuro filtreli takip + sayma başlıyor...")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    kare_no += 1
    t = kare_no / fps

    r = model.track(frame, persist=True,
                    tracker="src/06_nesne_tespiti_yolo/ocsort_opt.yaml",
                    classes=[0], conf=0.3, imgsz=1920, verbose=False)

    if r[0].boxes.id is not None:
        for box, tid in zip(r[0].boxes.xyxy, r[0].boxes.id.int().tolist()):
            ham = np.array(box.tolist(), dtype=float)

            if tid not in filtreler:
                filtreler[tid] = OneEuroFilter(OE_MIN_CUTOFF, OE_BETA)
            fil = filtreler[tid](ham, t)

            son_kutu[tid] = fil
            son_gorulme[tid] = kare_no
            yasam[tid] += 1
            if yasam[tid] >= MIN_ONAY:
                gorulen_idler.add(tid)

            # titreme metrigi (sadece onaylanmis izlerde)
            if yasam[tid] >= MIN_ONAY:
                hc = np.array([(ham[0] + ham[2]) / 2, (ham[1] + ham[3]) / 2])
                fc = np.array([(fil[0] + fil[2]) / 2, (fil[1] + fil[3]) / 2])
                if tid in ham_onceki:
                    ham_kayma.append(float(np.linalg.norm(hc - ham_onceki[tid])))
                    fil_kayma.append(float(np.linalg.norm(fc - fil_onceki[tid])))
                ham_onceki[tid], fil_onceki[tid] = hc, fc

    karede = 0
    for tid, kutu in son_kutu.items():
        if kare_no - son_gorulme[tid] > HOLD:
            continue
        if yasam[tid] < MIN_ONAY:
            continue
        if not np.all(np.isfinite(kutu)):
            continue
        x1, y1, x2, y2 = map(int, kutu)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 200, 0), 2)
        cv2.putText(frame, f"ID:{tid}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 200, 0), 2)
        if son_gorulme[tid] == kare_no:
            karede += 1

    cv2.putText(frame, f"OneEuro | Karede: {karede}", (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.putText(frame, f"Toplam gecen kisi: {len(gorulen_idler)}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    writer.write(frame)

cap.release()
writer.release()

print(f"Bitti! Toplam {len(gorulen_idler)} farklı kişi. Sonuç: {kayit_ismi}")
if ham_kayma:
    print(f"Titreme (kare başı ort. merkez kayması):")
    print(f"  ham kutu     : {np.mean(ham_kayma):.2f} px")
    print(f"  OneEuro kutu : {np.mean(fil_kayma):.2f} px "
          f"(%{100 * (1 - np.mean(fil_kayma) / np.mean(ham_kayma)):.0f} azalma)")
