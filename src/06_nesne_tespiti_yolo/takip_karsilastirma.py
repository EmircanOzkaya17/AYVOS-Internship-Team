"""Aynı videoyu üç takip algoritmasıyla işleyip karşılaştırır.

Kullanım: python takip_karsilastirma.py <video.mp4> [imgsz]

Takipçiler:
  - ByteTrack : sadece kutu konumu + Kalman (ultralytics yerleşik)
  - BoT-SORT  : konum + görünüm özelliği + kamera hareketi telafisi (yerleşik)
  - DeepSORT  : konum + derin görünüm (ReID) embedding'i (harici paket)

Tespit üçünde de aynı: yolo11n, aynı imgsz, aynı conf. Böylece fark
tamamen takip algoritmasından gelir.

Karşılaştırma metrikleri (yer gerçeği olmadan, davranışsal göstergeler):
  - toplam tekil ID  : algoritma videoda kaç farklı kişi gördüğünü sanıyor
  - ort. iz ömrü     : bir ID ortalama kaç kare yaşıyor (uzun = kararlı takip)
  - kısa ömürlü iz   : <10 kare yaşayan ID sayısı (yüksek = parçalanma/ID atlama)
  - hız              : sn/kare
"""
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

video_path = sys.argv[1] if len(sys.argv) > 1 else "assets/06_nesne_tespiti_yolo/kalabalık.mp4"
IMGSZ = int(sys.argv[2]) if len(sys.argv) > 2 else 1920
CONF, DEV = 0.3, "mps"
video_adi = Path(video_path).stem
sonuc_klasoru = "results/06_nesne_tespiti_yolo"


def renk(idx):
    """ID'ye göre sabit renk üretir."""
    np.random.seed(int(idx))
    return tuple(int(c) for c in np.random.randint(64, 256, 3))


def video_bilgi():
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return fps, w, h, n


fps, W, H, N = video_bilgi()
print(f"Video: {W}x{H}, {N} kare | imgsz={IMGSZ}, conf={CONF}")


def ciz(frame, x1, y1, x2, y2, tid):
    c = renk(tid)
    cv2.rectangle(frame, (x1, y1), (x2, y2), c, 2)
    cv2.putText(frame, f"ID:{tid}", (x1, y1 - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 2)


def yaz_ozet(frame, isim, aktif, toplam):
    cv2.putText(frame, f"{isim}", (10, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.putText(frame, f"Karede: {aktif}  Toplam ID: {toplam}", (10, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)


def metrikler(isim, id_kare_sayisi, sure, kare):
    omurler = list(id_kare_sayisi.values())
    kisa = sum(1 for o in omurler if o < 10)
    print(f"\n[{isim}]")
    print(f"  toplam tekil ID : {len(omurler)}")
    print(f"  ort. iz ömrü    : {np.mean(omurler):.1f} kare")
    print(f"  kısa ömürlü iz  : {kisa} ({100*kisa/max(1,len(omurler)):.0f}%)")
    print(f"  hız             : {sure/kare:.2f} sn/kare")


def calistir_ultralytics(tracker_yaml, isim):
    model = YOLO("yolo11n.pt")  # temiz durum için her takipçiye yeni model
    cap = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(f"{sonuc_klasoru}/{video_adi}_{isim}.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    id_kare = defaultdict(int)
    kare = 0
    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        kare += 1
        r = model.track(frame, persist=True, tracker=tracker_yaml, classes=[0],
                        conf=CONF, imgsz=IMGSZ, device=DEV, verbose=False)
        aktif = 0
        if r[0].boxes.id is not None:
            for box, tid in zip(r[0].boxes.xyxy, r[0].boxes.id.int().tolist()):
                x1, y1, x2, y2 = map(int, box)
                ciz(frame, x1, y1, x2, y2, tid)
                id_kare[tid] += 1
                aktif += 1
        yaz_ozet(frame, isim, aktif, len(id_kare))
        writer.write(frame)
        if kare % 100 == 0:
            print(f"  [{isim}] {kare}/{N}", flush=True)
    cap.release()
    writer.release()
    metrikler(isim, id_kare, time.time() - t0, kare)


def calistir_deepsort(isim):
    model = YOLO("yolo11n.pt")
    ds = DeepSort(max_age=30, n_init=3)
    cap = cv2.VideoCapture(video_path)
    writer = cv2.VideoWriter(f"{sonuc_klasoru}/{video_adi}_{isim}.mp4",
                             cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    id_kare = defaultdict(int)
    kare = 0
    t0 = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        kare += 1
        r = model(frame, classes=[0], conf=CONF, imgsz=IMGSZ, device=DEV, verbose=False)
        dets = []
        for b in r[0].boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            dets.append(([x1, y1, x2 - x1, y2 - y1], float(b.conf[0]), "person"))
        tracks = ds.update_tracks(dets, frame=frame)
        aktif = 0
        for t in tracks:
            if not t.is_confirmed():
                continue
            x1, y1, x2, y2 = map(int, t.to_ltrb())
            tid = int(t.track_id)
            ciz(frame, x1, y1, x2, y2, tid)
            id_kare[tid] += 1
            aktif += 1
        yaz_ozet(frame, isim, aktif, len(id_kare))
        writer.write(frame)
        if kare % 100 == 0:
            print(f"  [{isim}] {kare}/{N}", flush=True)
    cap.release()
    writer.release()
    metrikler(isim, id_kare, time.time() - t0, kare)


print("\n=== ByteTrack ===")
calistir_ultralytics("bytetrack.yaml", "bytetrack")
print("\n=== BoT-SORT ===")
calistir_ultralytics("botsort.yaml", "botsort")
print("\n=== DeepSORT ===")
calistir_deepsort("deepsort")
print("\nTüm takipçiler tamamlandı.")
