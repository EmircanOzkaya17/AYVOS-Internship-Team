import cv2
import numpy as np

# Görüntüyü oku
img1 = cv2.imread("castle.jpg")
if img1 is None:
    raise FileNotFoundError("castle.jpg bulunamadı.")

# İkinci görüntü: 30 derece dönmüş + %80 küçülmüş hali
h, w = img1.shape[:2]
M = cv2.getRotationMatrix2D((w / 2, h / 2), 30, 0.8)
img2 = cv2.warpAffine(img1, M, (w, h))

gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

# 1. ADIM: ORB ile keypoint + descriptor çıkar
orb = cv2.ORB_create(nfeatures=1000)
kp1, des1 = orb.detectAndCompute(gray1, None)
kp2, des2 = orb.detectAndCompute(gray2, None)
print(f"1. görüntüde {len(kp1)}, 2. görüntüde {len(kp2)} keypoint bulundu")

# 2. ADIM: BFMatcher ile eşleştir
# ORB descriptor'ı ikili (binary) olduğu için NORM_HAMMING kullanılır (SIFT'teki NORM_L2 değil!)
# crossCheck=True -> eşleşme iki yönde de en iyisiyse kabul et (oran testinin basit alternatifi)
bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
matches = bf.match(des1, des2)
print(f"{len(matches)} eşleşme bulundu")

# 3. ADIM: mesafeye göre sırala, en iyi 50'yi çiz
matches = sorted(matches, key=lambda m: m.distance)[:50]
sonuc = cv2.drawMatches(img1, kp1, img2, kp2, matches, None,
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

cv2.imwrite("castle_orb_eslestirme.jpg", sonuc)
print("Sonuç 'castle_orb_eslestirme.jpg' olarak kaydedildi.")
