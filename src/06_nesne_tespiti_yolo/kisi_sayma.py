from ultralytics import YOLO
import cv2
import sys
from pathlib import Path

# Model ve video (video yolu argüman olarak verilebilir)
print("Model yükleniyor...")
model = YOLO("yolo11n.pt")
video_path = sys.argv[1] if len(sys.argv) > 1 else "assets/06_nesne_tespiti_yolo/kalabalık.mp4"
video_adi = Path(video_path).stem
kayit_ismi = f"results/06_nesne_tespiti_yolo/kisi_sayma_{video_adi}.mp4"

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
writer = cv2.VideoWriter(kayit_ismi, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

# "Aynı kişiyi tekrar saymama"nın tüm sırrı bu küme:
# takipçi aynı kişiye hep aynı ID'yi verdiği için, gördüğümüz tüm ID'leri
# bir kümede toplarsak küme boyutu = kaç FARKLI kişi geçti.
gorulen_idler = set()

print("Takip + sayma başlıyor...")
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # OC-SORT (optimize: buffer=60 + use_byte) ile takip.
    # Örtülmeye dayanıklı: biri önünden geçince iz kopmaz, kişi çıkınca
    # aynı ID'ye bağlanır. conf=0.3 titrek zayıf tespitleri eler.
    results = model.track(frame, persist=True,
                          tracker="src/06_nesne_tespiti_yolo/ocsort_opt.yaml",
                          classes=[0], conf=0.3, imgsz=1920, verbose=False)

    karede = 0
    if results[0].boxes.id is not None:
        for box, tid in zip(results[0].boxes.xyxy, results[0].boxes.id.int().tolist()):
            x1, y1, x2, y2 = map(int, box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"ID:{tid}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
            gorulen_idler.add(tid)  # kümeye ekle; aynı ID zaten tekrar sayılmaz
            karede += 1

    # Yoğunluk (o an karede kaç kişi) + tekil sayım (toplam kaç farklı kişi)
    cv2.putText(frame, f"Karede: {karede}", (10, 45),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    cv2.putText(frame, f"Toplam gecen kisi: {len(gorulen_idler)}", (10, 90),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
    writer.write(frame)

cap.release()
writer.release()
print(f"Bitti! Toplam {len(gorulen_idler)} farklı kişi sayıldı.")
print(f"Sonuç: {kayit_ismi}")
