from ultralytics import YOLO 
import cv2

model = YOLO("yolo11n.pt")

img= cv2.imread(r"C:\Users\MELSA ÖZKAYA\Desktop\AYVOS-Internship-Team\12- people detection\assets\people.jpg")

# En boy oranını koruyarak yeniden boyutlandırma
img = cv2.resize(
    img,
    None,
    fx=0.7,
    fy=0.7,
    interpolation=cv2.INTER_AREA
)
# Resmi yeniden boyutlandır



results = model(
        img, 
        classes=[0], 
        conf=0.7,
        )

# Tespit edilen kişi sayısı
kisi_sayisi = len(results[0].boxes)
print(f"Tespit edilen insan: {kisi_sayisi}")


for box in results[0].boxes:
    cls_id = int(box.cls[0])            # 0 = person
    conf   = float(box.conf[0])          # güven skoru
    x1, y1, x2, y2 = box.xyxy[0].tolist() # kutu köşeleri

    print(f"insan  conf={conf:.2f}  kutu=({x1:.0f},{y1:.0f},{x2:.0f},{y2:.0f})")

annotated = results[0].plot() # yolo isimi belirleyerek kayddetmemizz izin vermiyor o yüzden open CV ile yapıyoruz

cv2.imwrite(
    r"C:\Users\MELSA ÖZKAYA\Desktop\Staj_1\12\results\1.0.jpg",
    annotated
)


cv2.imshow("image", results[0].plot()) # results[0] --> insanları çiz anlamadına
cv2.waitKey(0)
cv2.destroyAllWindows()
