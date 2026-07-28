from ultralytics import YOLO

# 1. Modeli yükle
model = YOLO('yolov8n-pose.pt') 

# 2. İnsan fotoğrafının yolunu ver
image_path = 'assets/07_pose_estimation/insan.jpg'
results = model(image_path)

# 3. Çıktıyı görsel olarak kaydet
for result in results:
    if len(result) == 0:
        print("Uyarı: Bu görselde modele uygun bir iskelet tespit edilemedi!")
        continue
    
    # İskeletin ve noktaların resim üzerine çizilmiş halini yeni bir dosya olarak kaydet
    kayit_yolu = 'results/07_pose_estimation/cizimli_insan.jpg'
    result.save(filename=kayit_yolu)
    
    print(f"Harika! İskelet çizildi ve klasörüne kaydedildi: {kayit_yolu}")