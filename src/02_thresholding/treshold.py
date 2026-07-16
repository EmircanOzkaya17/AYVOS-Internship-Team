import cv2

img=cv2.imread("road.png")

gray=cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)

T,otsu=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV+ cv2.THRESH_OTSU)

cv2.imshow("otsu", otsu)

cv2.waitKey(0)