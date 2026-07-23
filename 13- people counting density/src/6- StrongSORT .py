""" 
StrongSORT, DeepSORT’un iskeletini korur ama her parçasini modernize eder (“bag of tricks”). Yüksek doğruluk hedefler:

Güçlü Re-ID: Zayif eski CNN yerine güçlü bir BoT tabanli özellik çikarici.

EMA güncelleme: Track’in görünüm vektörü, üstel hareketli ortalama ile yumuşatilir → gürültüye dayanikli kimlik.

NSA Kalman: Tespit güvenine göre ölçüm gürültüsünü ayarlayan uyarlanabilir Kalman.

ECC kamera telafisi + basitleştirilmiş eşleşme (matching cascade kaldirilir).

Post-processing (offline): AFLink (kopuk track parçalarini birleştirir) ve GSI (Gauss interpolasyonuyla boşluklari doldurur).
"""


from pathlib import Path

import cv2
import numpy as np
import torch
from boxmot.trackers.bbox.strongsort import StrongSort
from boxmot.reid.core.reid import ReID
from ultralytics import YOLO


TARGET_CLASSES = [0,32]

YOLO_MODEL = "yolo11m.pt"  
SOURCE = r"C:\Users\MELSA ÖZKAYA\Desktop\AYVOS-Internship-Team\13- people counting density\assets\futbol_match.mp4"
CONF_THRES = 0.4           
IOU_THRES = 0.5            # YOLO NMS IoU esigi

# ReID modeli (ilk calistirmada otomatik indirilir).
# Hafif -> osnet_x0_25_msmt17.pt | Daha guclu -> osnet_x1_0_msmt17.pt
REID_WEIGHTS = "osnet_x0_25_msmt17.pt"

SHOW = True                          




def get_devices():
    """YOLO icin cihaz (str) ve StrongSORT icin torch.device dondurur."""
    if torch.cuda.is_available():
        print(f"[INFO] GPU bulundu: {torch.cuda.get_device_name(0)}")
        return "0", torch.device("cuda:0")
    print("[INFO] GPU bulunamadi, CPU kullanilacak.")
    return "cpu", torch.device("cpu")


def color_for_id(track_id: int) -> tuple:
    """Her takip ID'sine sabit, benzersiz bir renk uretir (BGR)."""
    np.random.seed(int(track_id) * 3 + 1)
    return tuple(int(c) for c in np.random.randint(64, 256, size=3))


def draw_tracks(frame, tracks, names):
    """tracker.update ciktisini (M, 8) cerceve uzerine cizer."""
    for x1, y1, x2, y2, track_id, conf, cls, _ in tracks:
        p1, p2 = (int(x1), int(y1)), (int(x2), int(y2))
        color = color_for_id(track_id)
        label = f"ID {int(track_id)} {names[int(cls)]} {conf:.2f}"

        cv2.rectangle(frame, p1, p2, color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(frame, (p1[0], p1[1] - th - 6),
                      (p1[0] + tw + 2, p1[1]), color, -1)
        cv2.putText(frame, label, (p1[0] + 1, p1[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
    return frame


def main():
    yolo_device, reid_device = get_devices()
    use_half = torch.cuda.is_available()

    
    model = YOLO(YOLO_MODEL)
    names = model.names  # {0: 'person', 1: 'bicycle', ...}

    reid = ReID( 
    weights=REID_WEIGHTS, # Yüklenecek ReID modelidir.
    device=reid_device,
    half=use_half
    )
    # --- StrongSORT takipcisi (hareket + gorunum/ReID) ---
    tracker = StrongSort(
    reid_model=reid.model,  # Görünüm özelliği çıkaran Re-ID ağı. Kalitesi doğruluğu doğrudan belirler.
    max_cos_dist=0.2,       # görünüm eşleşme eşiği
    max_iou_dist=0.7,       # Kutuların ne kadar örtüşmesi gerektiğini belirler.
    n_init=3,               # Yeni görülen bir nesnenin gerçek bir takip (track) olarak kabul edilmesi 
                            # için arka arkaya kaç kare görülmesi gerektiğini belirler.
    nn_budget=100,          # ReID geçmişinde kaç embedding saklanacağını belirler.
    ema_alpha=0.9,          # EMA yumuşatma katsayısı (0-1)
    )

    
    cap = cv2.VideoCapture(SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Kaynak acilamadi: {SOURCE}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    
    

    classes = TARGET_CLASSES if TARGET_CLASSES else None
    print(f"[INFO] Takip edilen siniflar: "
          f"{[names[c] for c in TARGET_CLASSES] if classes else 'TUMU'}")

    prev = cv2.getTickCount()
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        # Tespit — sadece istenen siniflar dondurulur
        results = model.predict(
            frame,
            classes=classes,
            conf=CONF_THRES,
            iou=IOU_THRES,
            device=yolo_device,
            half=use_half,
            verbose=False,
        )
        r = results[0]

        # Tespitleri (N, 6) formatina getir: [x1, y1, x2, y2, conf, cls]
        if r.boxes is not None and len(r.boxes) > 0:
            dets = r.boxes.data.cpu().numpy()
        else:
            dets = np.empty((0, 6))

        # Takip guncelle -> (M, 8): [x1, y1, x2, y2, id, conf, cls, det_ind]
        #    StrongSORT ReID icin orijinal kareye (frame) ihtiyac duyar.
        tracks = tracker.update(dets, frame)

        # Ciz
        frame = draw_tracks(frame, tracks, names)

        # FPS bilgisi
        now = cv2.getTickCount()
        fps_now = cv2.getTickFrequency() / (now - prev)
        prev = now
        cv2.putText(frame, f"StrongSORT | FPS: {fps_now:.1f} | iz: {len(tracks)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        # --- Alan Bazlı Yoğunluk ve Toplam Kişi Sayısı ---
        total_people = 0        # yalnızca insan sınıfı (0)
        total_box_area = 0      # kişi kutularının kapladığı toplam alan (piksel^2)
        for x1, y1, x2, y2, track_id, conf, cls, _ in tracks:
            if int(cls) == 0:   # 0: insan (top = 32 sayıma dahil edilmez)
                total_people += 1
                total_box_area += (x2 - x1) * (y2 - y1)

        frame_area = frame.shape[0] * frame.shape[1]   # Karenin toplam alanı (resize'dan ÖNCE)
        density = (total_box_area / frame_area) * 100 if frame_area > 0 else 0

        # Sol üste (FPS satırının altına) toplam kişi sayısı ve alan bazlı yoğunluk
        cv2.putText(frame, f"Toplam Kisi: {total_people}",
                    (10, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        cv2.putText(frame, f"Alan Yogunlugu: %{density:.2f}",
                    (10, 85), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        frame=cv2.resize(frame,(720,720))
        if SHOW:
            cv2.imshow("YOLOv11 + StrongSORT", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()