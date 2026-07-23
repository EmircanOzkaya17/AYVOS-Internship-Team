"""
SORT’un iki zayifiliğin hedefler: (1) uzun occlusion’da Kalman filtresinin hatasinin birikmesi, 
(2) doğrusal olmayan/ani hareketlerde başarisizlik.

ORU (Observation-Centric Re-Update): Bir track occlusion’dan geri döndüğünde, kayip süre boyunca birikmiş 
Kalman hatasi, kaybolmadan önceki ve sonraki gerçek gözlemlerle sanal bir yörünge kurularak geri düzeltilir.

OCM (Observation-Centric Momentum): Hareketin yönü/hizi maliyet matrisine eklenir → yön tutarliliği ile daha doğru eşleşme.
OCR (Observation-Centric Recovery): Kaybolan track, son gözlemi kullanilarak yeniden yakalanmaya çalişilir.

"""
from pathlib import Path

import cv2
import numpy as np
import torch
from boxmot.trackers.bbox.ocsort import OcSort
from ultralytics import YOLO


TARGET_CLASSES = [0,32]

YOLO_MODEL = "yolo11m.pt"  
SOURCE = r"C:\Users\MELSA ÖZKAYA\Desktop\AYVOS-Internship-Team\13- people counting density\assets\futbol_match.mp4"

CONF_THRES = 0.4   # minimum güven skorudur.          
IOU_THRES = 0.5    # Non-Maximum Suppression (NMS) sırasında kullanılır. 

SHOW = True                          
                        




def get_device() -> str:
    """YOLO icin cihaz secimi: GPU varsa 0, yoksa cpu."""
    if torch.cuda.is_available():
        print(f"[INFO] GPU bulundu: {torch.cuda.get_device_name(0)}")
        return "0"
    print("[INFO] GPU bulunamadi, CPU kullanilacak.")
    return "cpu"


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
    device = get_device()

    
    model = YOLO(YOLO_MODEL)
    names = model.names  

    # --- OC-SORT takipcisi (hareket-tabanli, ReID gerektirmez) ---
    tracker = OcSort(
        det_thresh=CONF_THRES, # OC-SORT'un hangi tespitleri gerçekten kullanacağını belirleyen eşiktir. Conf ile aynı.
        max_age=30,            # Kayıp track’in korunma süresi; ORU sayesinde yüksek tutmak daha güvenlidir.        
        min_hits=3,            # bir iz "onaylanmadan" once gereken tespit sayisi
        iou_threshold=0.3,     # Bir track ile yeni bir tespitin eşleşebilmesi için gereken minimum IoU değerini belirler.
        delta_t=3,             # OC-SORT birkaç kare geriye bakarak nesnenin gerçek hareket yönünü hesaplar. (OCM için)
        inertia=0.2,           # Geçmiş hareket yönüne ne kadar güvenileceğini belirler.
        use_byte=False,        # ByteTrack de olduğu gibi düşük skorlu kutuları da kullanıp kullamayacağımızın kararı verilir.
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
            device=device,
            half=torch.cuda.is_available(),  # GPU'da fp16 ile hizlan
            verbose=False,
        )
        r = results[0]

        # Tespitleri (N, 6) formatina getir: [x1, y1, x2, y2, conf, cls]
        if r.boxes is not None and len(r.boxes) > 0:
            dets = r.boxes.data.cpu().numpy()
        else:
            dets = np.empty((0, 6))

        # Takip guncelle -> (M, 8): [x1, y1, x2, y2, id, conf, cls, det_ind]
        tracks = tracker.update(dets, frame)

        # Ciz
        frame = draw_tracks(frame, tracks, names)

        # FPS bilgisi
        now = cv2.getTickCount()
        fps_now = cv2.getTickFrequency() / (now - prev)
        prev = now
        cv2.putText(frame, f"OC-SORT | FPS: {fps_now:.1f} | iz: {len(tracks)}",
                    (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (180, 255, 0), 2)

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

        
        if SHOW:
            frame=cv2.resize(frame,(720,720))
            cv2.imshow("YOLOv11 + OC-SORT", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    
        
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()