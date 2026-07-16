from ultralytics import YOLO
import cv2

# YOLOv3 modelini yükle
print("YOLOv3 Modeli yükleniyor...")
model = YOLO('yolov3u.pt')

# Fotoğrafın yolu
image_path = 'trafik2.jpg'

# Tahmin işlemini yap
print("YOLOv3 ile fotoğraf analiz ediliyor...")
results = model(image_path)

# Sonucu al ve kaydet
for result in results:
    # Modelin çizdiği kutuları içeren görsel matrisini al
    annotated_frame = result.plot()
    
    # Görseli bilgisayara kaydet
    kayit_ismi = "trafik2_v3_sonuc.jpg"
    cv2.imwrite(kayit_ismi, annotated_frame)
    
    print(f"İşlem tamamlandı! Sonuç '{kayit_ismi}' olarak kaydedildi.")