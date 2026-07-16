import cv2
import numpy as np

img = cv2.imread("Street.png")

gray=cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
blur = cv2.GaussianBlur(gray, (5, 5), 1.2)
 
# otomatik esik: medyandan turet
v  = np.median(blur)
lo = int(max(0,   0.66 * v))
hi = int(min(255, 1.33 * v))
canny = cv2.Canny(blur, lo, hi)

cv2.imshow("orijinal",img)
cv2.imshow("kenar", canny)

cv2.waitKey(0)