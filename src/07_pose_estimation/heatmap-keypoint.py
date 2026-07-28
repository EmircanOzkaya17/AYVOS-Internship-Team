import cv2
import numpy as np
from ultralytics import YOLO

# 1. Fotoğrafı ve Modeli yükle
image_path = 'assets/07_pose_estimation/insan.jpg'
img = cv2.imread(image_path)
model = YOLO('yolov8n-pose.pt') 

print("Model çalışıyor...")
results = model(image_path)
result = results[0]

if len(result) == 0:
    print("Uyarı: İnsan bulunamadı!")
else:
    # 2. Görüntü boyutlarında simsiyah (0'lardan oluşan) tek bir ana ısı haritası matrisi oluştur
    ana_heatmap = np.zeros((img.shape[0], img.shape[1]), dtype=np.float32)
    
    # Çok kalabalık ve karmaşık görünmemesi için ısı yayılım yarıçapını biraz küçülttük (40'tan 25'e)
    yaricap = 25 
    x_grid, y_grid = np.meshgrid(np.arange(img.shape[1]), np.arange(img.shape[0]))

    # 3. Görüntüdeki HER İNSAN için döngüye gir
    for kisi_noktalari in result.keypoints.xy:
        
        # 4. O insandaki HER BİR UZUV (17 adet) için döngüye gir
        for nokta in kisi_noktalari:
            x, y = int(nokta[0]), int(nokta[1])
            
            # YOLO bazen uzvu bulamazsa veya uzuv kadraj dışındaysa (0,0) verir, bunları atlıyoruz
            if x == 0 and y == 0:
                continue
                
            # Bu spesifik nokta (x,y) için küçük bir bölgesel ısı/olasılık oluştur
            mesafe = (x_grid - x)**2 + (y_grid - y)**2
            bolgesel_isi = np.exp(-mesafe / (2.0 * (yaricap**2)))
            
            # Oluşan bu küçük ısıyı, ana ısı haritamızla birleştir (üst üste bindir)
            # np.maximum kullanarak ısının çakıştığı yerlerde beyazlama/patlama olmasını önlüyoruz
            ana_heatmap = np.maximum(ana_heatmap, bolgesel_isi)

    # 5. Tüm noktaların birleştiği ana matrisi Termal Kamera (Jet) renklerine çevir
    heatmap_colored = cv2.applyColorMap(np.uint8(255 * ana_heatmap), cv2.COLORMAP_JET)

    # 6. Orijinal fotoğraf ile %60 orijinal, %40 ısı haritası olacak şekilde üst üste bindir
    overlay_img = cv2.addWeighted(img, 0.6, heatmap_colored, 0.4, 0)

    # 7. Sonucu Kaydet
    kayit_yolu = 'results/07_pose_estimation/genel_heatmap_tum_vucut.jpg'
    cv2.imwrite(kayit_yolu, overlay_img)
    
    print(f"\nİşlem Başarılı! Tüm vücut genel ısı haritası klasöre kaydedildi: {kayit_yolu}")