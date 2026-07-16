import cv2

img=cv2.imread("sunny_road.png")

gray=cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

adaptive=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY,45,-70)

cv2.imshow("adaptif", adaptive)

cv2.waitKey(0)