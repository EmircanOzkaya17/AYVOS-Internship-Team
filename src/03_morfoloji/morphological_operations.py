import cv2
import numpy as np


img = cv2.imread("sunny_road.png")
if img is None:
    raise FileNotFoundError("dosya bulunamadi, adi/yolu kontrol et")

gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

#adaptive threshold 
mask = cv2.adaptiveThreshold(
    gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    cv2.THRESH_BINARY, 35, -30
)

#  serit ici bosluklari doldur  kopuk parcalari birlestir
kernel = np.ones((2, 2), np.uint8)
mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

cv2.imshow("mask", mask)
cv2.waitKey(0)
cv2.destroyAllWindows()