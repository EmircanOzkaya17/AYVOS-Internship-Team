import cv2
import numpy as np

# Görüntüyü oku
img1 = cv2.imread("castle.jpg")
if img1 is None:
    raise FileNotFoundError("castle.jpg bulunamadı.")

# İkinci görüntüyü üret: aynı fotoğrafın 30 derece dönmüş + %80 küçülmüş hali
# (SIFT dönmeye ve ölçeğe dayanıklıdır, yine de eşleştirebilmesi gerekir)
h, w = img1.shape[:2]
M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 0.8)
img2 = cv2.warpAffine(img1, M, (w, h))

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# 1. ADIM: iki görüntüde de keypoint + descriptor çıkar
# (descriptor = noktanın çevresinin "parmak izi", eşleştirme bununla yapılır)
sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(gray1, None)
kp2, des2 = sift.detectAndCompute(gray2, None)
print(f"1. görüntüde {len(kp1)}, 2. görüntüde {len(kp2)} keypoint bulundu")

# 2. ADIM: BFMatcher ile eşleştir
# SIFT descriptor'ı float olduğu için NORM_L2 kullanılır
# k=2 -> her nokta için en iyi 2 aday getir (oran testi için gerekli)
bf = cv2.BFMatcher(cv2.NORM_L2)
matches = bf.knnMatch(des1, des2, k=2)

# 3. ADIM: Lowe oran testi
# En iyi aday, ikinci adaydan bariz şekilde daha iyiyse eşleşme güvenilirdir
iyi = [m for m, n in matches if m.distance < 0.75 * n.distance]
print(f"{len(matches)} eşleşmeden {len(iyi)} tanesi oran testini geçti")

# 4. ADIM: en iyi 50 eşleşmeyi iki görüntü yan yana çiz
iyi = sorted(iyi, key=lambda m: m.distance)[:50]
sonuc = cv2.drawMatches(img1, kp1, img2, kp2, iyi, None,
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

cv2.imwrite("castle_sift_eslestirme.jpg", sonuc)
print("Sonuç 'castle_sift_eslestirme.jpg' olarak kaydedildi.")
