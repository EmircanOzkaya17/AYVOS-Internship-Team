import cv2
import math
import sys
from pathlib import Path
from ultralytics import YOLO

# --- YARDIMCI FONKSİYON 1: Bacak Açısını Hesapla (3 Nokta) ---
def aci_hesapla(p1, p2, p3):
    if p1[0] == 0 or p2[0] == 0 or p3[0] == 0:
        return 0 
    
    aci = math.degrees(math.atan2(p3[1] - p2[1], p3[0] - p2[0]) - math.atan2(p1[1] - p2[1], p1[0] - p2[0]))
    aci = abs(aci)
    return 360 - aci if aci > 180 else aci
# -----------------------------------------------------------

# --- YENİ YARDIMCI FONKSİYON 2: Üst Bacağın Yere Olan Eğimi (2 Nokta) ---
def uyluk_egimi_hesapla(kalca, diz):
    if kalca[0] == 0 or diz[0] == 0:
        return -1 # İkisi de yoksa hesaplanamaz
    
    dy = diz[1] - kalca[1]
    dx = diz[0] - kalca[0]
    
    # Sıfıra bölünme hatasını önlemek için ufak bir pay (+0.0001) ekliyoruz
    aci = math.degrees(math.atan2(abs(dy), abs(dx) + 0.0001))
    return aci
# ------------------------------------------------------------------------

# 1. Modeli Yükle
model = YOLO('yolov8n-pose.pt') 

# 2. Videoyu Aç ve Çıktı Ayarlarını Yap
# Video argümanla verilebilir: python pose_estimation.py sitting10.mp4
video_adi = sys.argv[1] if len(sys.argv) > 1 else 'sitting2.mp4'
video_path = f'assets/07_pose_estimation/{video_adi}'
cap = cv2.VideoCapture(video_path)

width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

kayit_yolu = f'results/07_pose_estimation/{Path(video_adi).stem}_analiz.mp4'
out = cv2.VideoWriter(kayit_yolu, cv2.VideoWriter_fourcc(*'mp4v'), fps, (width, height))

print("Çok Katmanlı Takip ve Analiz Başlıyor. Lütfen bekleyin...")

# 3. Kare Kare İşleme Döngüsü
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
    result = results[0]
    cizimli_kare = result.plot()

    if result.boxes is not None and result.boxes.id is not None:
        for i, id_num in enumerate(result.boxes.id):
            
            kutu = result.boxes.xyxy[i]
            noktalar = result.keypoints.xy[i]
            
            kalca = noktalar[12]
            diz = noktalar[14]
            bilek = noktalar[16]

            # --- HESAPLAMALAR ---
            bacak_acisi = aci_hesapla(kalca, diz, bilek)
            ust_bacak_acisi = uyluk_egimi_hesapla(kalca, diz)
            
            # Kutu orantısını hesapla (Yükseklik / Genişlik)
            kutu_genislik = kutu[2] - kutu[0]
            kutu_yukseklik = kutu[3] - kutu[1]
            kutu_orani = kutu_yukseklik / (kutu_genislik + 0.0001)

            # --- ÇOK KATMANLI KURAL BAZLI KARAR MEKANİZMASI ---
            
            # PLAN A: Tüm bacak görünüyorsa (Bilek dahil)
            if bacak_acisi != 0: 
                if 0 < bacak_acisi < 120:
                    durum = "Oturuyor"
                    renk = (0, 0, 255) # Kırmızı
                else:
                    durum = "Ayakta"
                    renk = (0, 255, 0) # Yeşil
            
            # PLAN B: Bilek yok ama Diz ve Kalça görünüyorsa (Üst Bacak Eğimi)
            elif ust_bacak_acisi != -1:
                if ust_bacak_acisi < 35: 
                    durum = "Oturuyor (Uyluk)"
                    renk = (0, 165, 255) # Turuncu
                else:
                    durum = "Ayakta (Uyluk)"
                    renk = (0, 255, 0)
            
            # PLAN C: Bacak tamamen kadraj dışıysa veya masa altındaysa (Kutu Oranı)
            else:
                if kutu_orani < 1.6:
                    durum = "Oturuyor (Kutu)"
                    renk = (0, 255, 255) # Sarı
                else:
                    durum = "Ayakta (Kutu)"
                    renk = (0, 255, 0)

            # Kararı (Durum ve ID) kişinin hemen üzerine yazdır
            text_x = int(kutu[0])
            text_y = max(15, int(kutu[1]) - 15) 
            cv2.putText(cizimli_kare, f"ID:{int(id_num)} {durum}", (text_x, text_y), 
                        cv2.FONT_HERSHEY_SIMPLEX, 1, renk, 2)

    out.write(cizimli_kare)

cap.release()
out.release()
print(f"İşlem Tamamlandı! Çok katmanlı analiz edilen video şuraya kaydedildi: {kayit_yolu}")