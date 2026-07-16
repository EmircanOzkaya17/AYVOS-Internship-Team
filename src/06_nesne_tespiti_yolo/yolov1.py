import cv2
import numpy as np

# Dosya yolları
image_path = "trafik.jpg"
weights_path = "yolov1.weights" # İnternetten bulunması gerekir
config_path = "yolov1.cfg"      # İnternetten bulunması gerekir
kayit_ismi = "trafik_v1_sonuc.jpg"

print("YOLOv1 Modeli OpenCV ile yükleniyor...")
# OpenCV ile YOLOv1 ağını yükle
net = cv2.dnn.readNet(weights_path, config_path)

# Görüntüyü oku
image = cv2.imread(image_path)
height, width = image.shape[:2]

# Görüntüyü sinir ağının istediği 448x448 boyutuna ve formata getir
blob = cv2.dnn.blobFromImage(image, 1/255.0, (448, 448), swapRB=True, crop=False)
net.setInput(blob)

# Ağı çalıştır ve çıktı katmanlarını al
print("YOLOv1 ile fotoğraf analiz ediliyor...")
layer_names = net.getLayerNames()
output_layers = [layer_names[i - 1] for i in net.getUnconnectedOutLayers()]
outputs = net.forward(output_layers)

# Çıktıları işle (Kutuları ve güven skorlarını ayrıştır)
boxes = []
confidences = []

for output in outputs:
    for detection in output:
        scores = detection[5:]
        class_id = np.argmax(scores)
        confidence = scores[class_id]
        
        # Güven skoru %30'dan büyükse kutu çiz
        if confidence > 0.3:
            box = detection[0:4] * np.array([width, height, width, height])
            (centerX, centerY, w, h) = box.astype("int")
            
            # Kutu köşe koordinatlarını hesapla
            x = int(centerX - (w / 2))
            y = int(centerY - (h / 2))
            
            boxes.append([x, y, int(w), int(h)])
            confidences.append(float(confidence))

# NMS (Non-Maximum Suppression) ile üst üste binen fazla kutuları temizle
indices = cv2.dnn.NMSBoxes(boxes, confidences, 0.3, 0.4)

# Sona kalan kutuları görüntünün üzerine çiz
if len(indices) > 0:
    for i in indices.flatten():
        (x, y) = (boxes[i][0], boxes[i][1])
        (w, h) = (boxes[i][2], boxes[i][3])
        
        # YOLOv1 tahmini olarak kırmızı bir kutu çiz
        cv2.rectangle(image, (x, y), (x + w, y + h), (0, 0, 255), 2)
        text = f"{confidences[i]:.2f}"
        cv2.putText(image, text, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)

# Görseli kaydet
cv2.imwrite(kayit_ismi, image)
print(f"İşlem tamamlandı! Sonuç '{kayit_ismi}' olarak kaydedildi.")