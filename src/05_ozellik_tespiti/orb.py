import cv2

# Görüntüyü oku
image = cv2.imread("castle.jpg")

if image is None:
    raise FileNotFoundError("castle.jpg bulunamadı.")

# Gri tona çevir
gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

# ORB nesnesi oluştur
orb = cv2.ORB_create(
    nfeatures=100,
    scaleFactor=1.2,
    nlevels=8
)

# Keypoint ve descriptor çıkar
keypoints, descriptors = orb.detectAndCompute(gray, None)

print("Bulunan keypoint sayısı:", len(keypoints))

# Keypoint'leri çiz
result = cv2.drawKeypoints(
    image,
    keypoints,
    None,
    flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
)

#
cv2.imwrite("castle_orb_keypoints.jpg", result)

# Ekranda göster
cv2.imshow("ORB Keypoints", result)
cv2.waitKey(0)
cv2.destroyAllWindows()