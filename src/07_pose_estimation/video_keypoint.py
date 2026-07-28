import cv2
from ultralytics import YOLO

# 1. Modeli yükle (YOLOv8-Pose)
model = YOLO('yolov8n-pose.pt') 

# 2. İşlenecek videoyu aç
# Not: Test etmek için klasörüne 'ornek_video.mp4' adında bir video koymalısın
video_path = 'assets/07_pose_estimation/runner.mp4'
cap = cv2.VideoCapture(video_path)

# 3. Çıktı Videosu (VideoWriter) için ayarlar
# Orijinal videonun genişlik, yükseklik ve FPS (saniyedeki kare) değerlerini alıyoruz
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps = int(cap.get(cv2.CAP_PROP_FPS))

# Mac sistemlerinde .mp4 formatı için genellikle 'mp4v' codec'i kullanılır
kayit_yolu = 'results/07_pose_estimation/cizimli_video_runner.mp4'
fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
out = cv2.VideoWriter(kayit_yolu, fourcc, fps, (width, height))

print("Video işleniyor, lütfen bekleyin...")

# 4. Kare Kare (Frame-by-Frame) İşleme Döngüsü
while cap.isOpened():
    ret, frame = cap.read() # Videodan 1 kare (fotoğraf) oku
    
    # Eğer okunacak kare kalmadıysa (video bittiyse) döngüyü kır
    if not ret:
        break 

    # Okunan o tek kareyi modele ver
    # verbose=False parametresi, terminalin sürekli yazı dolmasını engeller
    results = model(frame, verbose=False) 
    result = results[0]
    
    # result.save() yerine result.plot() kullanıyoruz. 
    # plot() fonksiyonu bize iskeletin çizilmiş halini matematiksel bir matris (görsel) olarak verir.
    cizimli_kare = result.plot() 

    # Çizimli kareyi oluşturduğumuz yeni videonun içine yaz (ekle)
    out.write(cizimli_kare)

# 5. İşlem bittiğinde arka planda çalışan kaynakları serbest bırak (Çok önemlidir!)
cap.release()
out.release()
cv2.destroyAllWindows()

print(f"Harika! Tüm video başarıyla işlendi ve kaydedildi: {kayit_yolu}")