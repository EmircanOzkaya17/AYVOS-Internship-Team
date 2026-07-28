import cv2
import csv
import os
from ultralytics import YOLO

# 1. Modeli ve Kayıt Dosyasını Ayarla
model = YOLO('yolov8n-pose.pt')
csv_dosyasi = 'results/07_pose_estimation/eylem_veriseti.csv'

with open(csv_dosyasi, mode='a', newline='') as file:
    writer = csv.writer(file)
    
    print("--- İNTERAKTİF SERİ VERİ TOPLAYICI ---")
    print("KİŞİ AYAKTAYKEN   -> '1' tuşuna basılı tutun.")
    print("KİŞİ OTURURKEN    -> '0' tuşuna basılı tutun.")
    print("GEÇİŞ ANINDA      -> Hiçbir tuşa basmayın (Veri atlanır).")
    print("SIRADAKİ VİDEOYA GEÇMEK İÇİN -> 'q' tuşuna basın.\n")
    
    # Sadece 1, 2, 3 ve 4 numaralı videoları döner
    for i in range(1, 5):
        video_adi = f'sitting{i}.mp4'
        video_path = f'assets/07_pose_estimation/{video_adi}'
        
        # Dosya yolunda video yoksa çökmesini engeller, sonrakine geçer
        if not os.path.exists(video_path):
            print(f"Uyarı: {video_path} bulunamadı, atlanıyor...")
            continue
            
        print(f">>> {video_adi} EKRANDA OYNATILIYOR...")
        cap = cv2.VideoCapture(video_path)
        
        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            # YOLO ile kilit noktaları tek geçişte ızgara bölmelerinden (single-pass grid partitioning) çıkar
            results = model.track(frame, persist=True, tracker="bytetrack.yaml", verbose=False)
            result = results[0]
            
            # İskelet çizimlerini ekranda göster
            cizimli_kare = result.plot()
            cv2.imshow("Veri Toplayici (1: Ayakta, 0: Oturuyor)", cizimli_kare)

            # Klavyeden gelen tuşu dinle (30 ms bekle)
            key = cv2.waitKey(30) & 0xFF

            if key == ord('q'):
                print(f"{video_adi} manuel olarak atlandı, sıradakine geçiliyor.")
                break 
                
            # Sadece '0' veya '1' tuşuna basıldığında veriyi işle ve kaydet
            if key == ord('0') or key == ord('1'):
                etiket = 0 if key == ord('0') else 1
                
                if result.keypoints is not None and len(result.keypoints.xy) > 0:
                    for kisi_noktalari in result.keypoints.xy:
                        satir_verisi = []
                        
                        for nokta in kisi_noktalari:
                            satir_verisi.append(float(nokta[0]))
                            satir_verisi.append(float(nokta[1]))
                        
                        satir_verisi.append(etiket)
                        writer.writerow(satir_verisi)
                        
                # Ekranda geri bildirim göster (Konsola yazdır)
                durum = "OTURUYOR" if etiket == 0 else "AYAKTA"
                print(f"{video_adi} - Kaydedildi: {durum} etiketi basıldı.")

        cap.release()

cv2.destroyAllWindows()
print("\nTüm videoların etiketleme işlemi başarıyla tamamlandı!")