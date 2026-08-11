"""DENEY SÜRÜMÜ — kisi_sayma_akici.py kopyası üzerinde iyileştirme testleri.

Ana sürümden farkları:
  1. Takipçi: OC-SORT yerine BoT-SORT + GMC (kamera hareketi telafisi).
     Yürüyen kamerada kutu kaymalarını telafi eder -> ID kopması azalır.
  2. Çift kutu filtresi: IoU > 0.6 iç içe kutulardan düşük skorlusu elenir
     -> aynı kişiye ikinci ID açılması engellenir.
  3. Minimum boy şartı: yüksekliği ekranın %15'inden küçük kutular sayılmaz
     (uzak/güvenilmez hedefler ID churn kaynağı; büyüyünce sayılırlar).
     Sayılmayanlar gri çizilir -> neyin dışarıda kaldığı görülür.
  4. Ardışık onay: iz kesintiye uğrayınca yaşam sayacı sıfırlanır ->
     MIN_ONAY karesi KESİNTİSİZ görünmeyen titrek izler sayıma giremez.

Kullanım: python kisi_sayma_deney.py <video.mp4>
"""
from ultralytics import YOLO
import cv2
import sys
from pathlib import Path

model = YOLO("yolo11n.pt")
video_path = sys.argv[1] if len(sys.argv) > 1 else "assets/06_nesne_tespiti_yolo/hindistan.mp4"
video_adi = Path(video_path).stem
kayit_ismi = f"results/06_nesne_tespiti_yolo/kisi_sayma_deney_{video_adi}.mp4"

ALPHA = 0.4   # yumuşatma: küçük = daha akıcı ama daha yavaş tepki
HOLD = 8      # tespit kaybolunca kutuyu kaç kare daha tut
MIN_ONAY = 10  # iz bu kadar kare KESİNTİSİZ yaşamadan sayılmaz (hayalet filtresi)
IOU_ESIK = 0.6  # bu orandan fazla örtüşen iki kutudan biri kopya sayılıp elenir
MIN_BOY_ORAN = 0.10  # kutu boyu ekranın bu oranından küçükse sayılmaz (uzak hedef)
# Not: 0.15 denendi -> orta mesafedeki bariz görünen insanları da eledi (fazla katı).
# Sahte sayım yaratan kutular %6-9 bandında olduğundan sınır 0.10'a çekildi.


def iou(a, b):
    """İki kutunun kesişim/birleşim oranı (0-1)."""
    kx1, ky1 = max(a[0], b[0]), max(a[1], b[1])
    kx2, ky2 = min(a[2], b[2]), min(a[3], b[3])
    kesisim = max(0, kx2 - kx1) * max(0, ky2 - ky1)
    alan_a = (a[2] - a[0]) * (a[3] - a[1])
    alan_b = (b[2] - b[0]) * (b[3] - b[1])
    birlesim = alan_a + alan_b - kesisim
    return kesisim / birlesim if birlesim > 0 else 0


def kopya_kutulari_ele(kutular):
    """IoU > IOU_ESIK olan çiftlerden küçük alanlı kutuyu (muhtemel kopya) eler."""
    elenen = set()
    for i in range(len(kutular)):
        for j in range(i + 1, len(kutular)):
            if i in elenen or j in elenen:
                continue
            if iou(kutular[i][1], kutular[j][1]) > IOU_ESIK:
                alan_i = (kutular[i][1][2] - kutular[i][1][0]) * (kutular[i][1][3] - kutular[i][1][1])
                alan_j = (kutular[j][1][2] - kutular[j][1][0]) * (kutular[j][1][3] - kutular[j][1][1])
                elenen.add(i if alan_i < alan_j else j)
    return [k for idx, k in enumerate(kutular) if idx not in elenen]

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
                    tracker="src/06_nesne_tespiti_yolo/botsort_opt.yaml",
                    classes=[0], conf=0.3, imgsz=1920, verbose=False)

    if r[0].boxes.id is not None:
        kutular = [(tid, box.tolist()) for box, tid in
                   zip(r[0].boxes.xyxy, r[0].boxes.id.int().tolist())]
        for tid, yeni in kopya_kutulari_ele(kutular):
            if tid in yumusak:
                # EMA: yeni kutuyu eskisiyle harmanla -> titremeyi süz
                yumusak[tid] = [ALPHA * n + (1 - ALPHA) * e
                                for n, e in zip(yeni, yumusak[tid])]
            else:
                yumusak[tid] = yeni
            # Ardışık onay: iz bir kare bile kaçırdıysa yaşam sıfırdan başlar
            if tid in son_gorulme and kare_no - son_gorulme[tid] == 1:
                yasam[tid] += 1
            else:
                yasam[tid] = 1
            son_gorulme[tid] = kare_no
            # Sayım şartları: kesintisiz MIN_ONAY kare + yeterince büyük kutu
            boy = yeni[3] - yeni[1]
            if yasam[tid] >= MIN_ONAY and boy >= MIN_BOY_ORAN * h:
                gorulen_idler.add(tid)

    # Çizim: sayılanlar yeşil, takip edilip de (küçük diye) sayılmayanlar gri
    karede = 0
    for tid, kutu in yumusak.items():
        if kare_no - son_gorulme[tid] > HOLD:
            continue  # çok eski, çizme
        sayildi = tid in gorulen_idler
        if not sayildi and yasam.get(tid, 0) < MIN_ONAY:
            continue  # henüz onaylanmamış aday iz (hayalet olabilir), çizme
        x1, y1, x2, y2 = map(int, kutu)
        renk = (0, 255, 0) if sayildi else (160, 160, 160)
        cv2.rectangle(frame, (x1, y1), (x2, y2), renk, 2)
        cv2.putText(frame, f"ID:{tid}", (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, renk, 2)
        if sayildi and son_gorulme[tid] == kare_no:
            karede += 1

    cv2.putText(frame, f"Karede: {karede}", (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.putText(frame, f"Toplam gecen kisi: {len(gorulen_idler)}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    writer.write(frame)

cap.release()
writer.release()
print(f"Bitti! Toplam {len(gorulen_idler)} farklı kişi. Sonuç: {kayit_ismi}")
