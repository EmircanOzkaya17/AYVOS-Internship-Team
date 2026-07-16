import cv2
import numpy as np

# UYGULAMA: kucuk bir sablon goruntuyu, buyuk bir sahnenin icinde bulup kutulama
# (feature matching'in klasik kullanim alani)

img = cv2.imread("castle.jpg")
if img is None:
    raise FileNotFoundError("castle.jpg bulunamadı.")

h, w = img.shape[:2]

# Şablon: fotoğrafın ortasından kırpılmış bölge ("aradığımız nesne")
sablon = img[h // 4: 3 * h // 4, w // 4: 3 * w // 4].copy()

# Sahne: fotoğrafın 20 derece dönmüş + %90 küçülmüş hali ("nesneyi arayacağımız yer")
M = cv2.getRotationMatrix2D((w / 2, h / 2), 20, 0.9)
sahne = cv2.warpAffine(img, M, (w, h))

gray_sablon = cv2.cvtColor(sablon, cv2.COLOR_BGR2GRAY)
gray_sahne = cv2.cvtColor(sahne, cv2.COLOR_BGR2GRAY)

# 1. ADIM: SIFT ile iki görüntüden de keypoint + descriptor çıkar
sift = cv2.SIFT_create()
kp1, des1 = sift.detectAndCompute(gray_sablon, None)
kp2, des2 = sift.detectAndCompute(gray_sahne, None)
print(f"Şablonda {len(kp1)}, sahnede {len(kp2)} keypoint bulundu")

# 2. ADIM: eşleştir + oran testi
bf = cv2.BFMatcher(cv2.NORM_L2)
matches = bf.knnMatch(des1, des2, k=2)
iyi = [m for m, n in matches if m.distance < 0.75 * n.distance]
print(f"{len(iyi)} güvenilir eşleşme")

# 3. ADIM: homografi hesapla
# En az 4 eşleşme gerekir ama güvenilirlik için 10 isteyelim
if len(iyi) < 10:
    raise RuntimeError("Yeterli eşleşme yok, nesne bulunamadı.")

# Eşleşen noktaların koordinatlarını topla
src_pts = np.float32([kp1[m.queryIdx].pt for m in iyi]).reshape(-1, 1, 2)
dst_pts = np.float32([kp2[m.trainIdx].pt for m in iyi]).reshape(-1, 1, 2)

# Homografi = şablon düzlemini sahne düzlemine taşıyan dönüşüm matrisi
# RANSAC -> hatalı eşleşmeleri (outlier) otomatik eler
H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
print(f"Homografi {int(mask.sum())} eşleşme ile hesaplandı")

# 4. ADIM: şablonun 4 köşesini sahneye izdüşür ve kutu çiz
sh, sw = sablon.shape[:2]
koseler = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]]).reshape(-1, 1, 2)
sahnede_koseler = cv2.perspectiveTransform(koseler, H)

sahne_kutulu = sahne.copy()
cv2.polylines(sahne_kutulu, [np.int32(sahnede_koseler)], True, (0, 255, 0), 3)

# Şablon + kutulu sahneyi eşleşme çizgileriyle yan yana göster
sonuc = cv2.drawMatches(sablon, kp1, sahne_kutulu, kp2, iyi[:30], None,
                        flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

cv2.imwrite("castle_nesne_bulma.jpg", sonuc)
print("Sonuç 'castle_nesne_bulma.jpg' olarak kaydedildi.")
